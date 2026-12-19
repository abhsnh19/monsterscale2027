#!/usr/bin/env bash
# Turn a blank Amazon Linux 2023 / Ubuntu 22.04+ instance into a harness host. Idempotent.
#
#   ./ec2/bootstrap.sh                      # auto-detect the one spare disk, format XFS, mount /data
#   DATA_DEV=/dev/nvme1n1 ./ec2/bootstrap.sh   # pick the data disk explicitly
#   DATA_DEV=root ./ec2/bootstrap.sh        # no spare disk: keep data on the root volume (needs XFS reflink)
#   ./ec2/bootstrap.sh --check              # verify only, change nothing (exit 1 if not ready)
#
# Run as a normal user with passwordless sudo (the default ec2-user / ubuntu), not as root.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
DATA_MOUNT="${DATA_MOUNT:-/data}"
IMAGE="docker.io/pgvector/pgvector:0.8.7-pg18"
CHECK_ONLY=0
[[ "${1:-}" == "--check" ]] && CHECK_ONLY=1

log()  { echo "[bootstrap $(date +%T)] $*"; }
fail() { echo "[bootstrap] ERROR: $*" >&2; exit 1; }
SUDO=""
if [[ $EUID -ne 0 ]]; then SUDO="sudo"; sudo -n true 2>/dev/null || fail "passwordless sudo required"; fi

# ------------------------------------------------------------------ checks (also used by --check)
check() {
  local bad=0
  ok()  { printf '  [ok]   %s\n' "$1"; }
  no()  { printf '  [MISS] %s\n' "$1"; bad=1; }
  [[ "$(stat -fc %T /sys/fs/cgroup 2>/dev/null)" == "cgroup2fs" ]] && ok "cgroup v2" || no "cgroup v2 (needed for memory.max / io.max)"
  command -v podman >/dev/null && ok "podman $(podman --version | awk '{print $3}')" || no "podman"
  command -v fio >/dev/null && ok "fio" || no "fio"
  command -v tmux >/dev/null && ok "tmux" || no "tmux"
  command -v mkfs.xfs >/dev/null && ok "xfsprogs" || no "xfsprogs"
  { command -v uv >/dev/null || [[ -x "$HOME/.local/bin/uv" ]]; } && ok "uv" || no "uv"
  [[ -d "$REPO/.venv" ]] && ok "python venv" || no "python venv (uv sync)"
  [[ "$(swapon --noheadings | wc -l)" == "0" ]] && ok "swap off" || no "swap is on"
  if findmnt -n "$DATA_MOUNT" >/dev/null 2>&1 || [[ "${DATA_DEV:-}" == "root" && -d "$DATA_MOUNT" ]]; then
    local fs; fs="$(findmnt -no FSTYPE --target "$DATA_MOUNT")"
    [[ "$fs" == "xfs" ]] && ok "$DATA_MOUNT on xfs" || no "$DATA_MOUNT is $fs, need xfs (reflink snapshots)"
  else
    no "$DATA_MOUNT not mounted"
  fi
  local gr; gr="$($SUDO podman info --format '{{.Store.GraphRoot}}' 2>/dev/null || true)"
  [[ "$gr" == "$DATA_MOUNT"/* ]] && ok "container storage in $gr" || no "container storage not under $DATA_MOUNT (is: ${gr:-unknown})"
  $SUDO podman image exists "$IMAGE" 2>/dev/null && ok "image $IMAGE" || no "image $IMAGE"
  return $bad
}
if [[ $CHECK_ONLY == 1 ]]; then check; exit $?; fi

# ------------------------------------------------------------------ distro + packages
. /etc/os-release
case "${ID}" in
  amzn)   PKG=dnf ;;
  ubuntu) PKG=apt ;;
  *)      fail "unsupported distro ${ID} (Amazon Linux 2023 or Ubuntu 22.04+)" ;;
esac
log "distro ${PRETTY_NAME}, kernel $(uname -r), $(nproc) vCPU, $(free -g | awk '/Mem:/{print $2}') GiB RAM"
[[ "$(stat -fc %T /sys/fs/cgroup)" == "cgroup2fs" ]] || fail "cgroup v2 required. On Ubuntu 22.04+ and AL2023 it is the default; check kernel cmdline for systemd.unified_cgroup_hierarchy=0"

if [[ $PKG == dnf ]]; then
  # curl-minimal ships by default and is enough; do not install curl (conflicts)
  $SUDO dnf install -y -q spal-release      # podman lives in Amazon's supplementary repo
  $SUDO dnf install -y -q podman git xfsprogs fio tmux jq util-linux tar gzip procps-ng
else
  export DEBIAN_FRONTEND=noninteractive
  $SUDO apt-get update -qq
  $SUDO apt-get install -y -qq podman git xfsprogs fio tmux jq curl util-linux tar gzip procps uidmap
fi

# ------------------------------------------------------------------ swap off (misses must hit the device)
if [[ "$(swapon --noheadings | wc -l)" != "0" ]]; then
  log "disabling swap"
  $SUDO swapoff -a
fi
$SUDO sed -i -E 's@^([^#].*[[:space:]]swap[[:space:]].*)$@# \1  # disabled by pgvector harness@' /etc/fstab
$SUDO systemctl disable --now zram-generator-defaults.service 2>/dev/null || true

# ------------------------------------------------------------------ data disk
ROOT_DISK="$(lsblk -no PKNAME "$(findmnt -no SOURCE /)" | head -1)"
if [[ "${DATA_DEV:-}" == "root" ]]; then
  log "DATA_DEV=root: using the root volume for $DATA_MOUNT"
  $SUDO mkdir -p "$DATA_MOUNT"
  [[ "$(findmnt -no FSTYPE --target "$DATA_MOUNT")" == "xfs" ]] || fail "root filesystem is not xfs; attach a data volume and set DATA_DEV"
elif findmnt -n "$DATA_MOUNT" >/dev/null 2>&1; then
  log "$DATA_MOUNT already mounted ($(findmnt -no SOURCE "$DATA_MOUNT"))"
else
  DEV="${DATA_DEV:-}"
  if [[ -z "$DEV" ]]; then
    # candidates: whole disks that are not the root disk and have nothing mounted from them
    mapfile -t CANDS < <(lsblk -dnpo NAME,TYPE | awk '$2=="disk"{print $1}' | while read -r d; do
      [[ "$(basename "$d")" == "$ROOT_DISK" ]] && continue
      lsblk -nro MOUNTPOINTS "$d" | grep -q '[^[:space:]]' && continue
      echo "$d"; done)
    [[ ${#CANDS[@]} -eq 1 ]] || { lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINTS,MODEL; \
      fail "found ${#CANDS[@]} candidate data disks; re-run with DATA_DEV=/dev/<disk> (see lsblk above)"; }
    DEV="${CANDS[0]}"
  fi
  [[ -b "$DEV" ]] || fail "$DEV is not a block device"
  [[ "$(basename "$DEV")" != "$ROOT_DISK" ]] || fail "$DEV is the root disk; use DATA_DEV=root to opt in"
  FS="$(lsblk -no FSTYPE "$DEV" | head -1)"
  if [[ -z "$FS" ]]; then
    log "formatting $DEV as XFS (reflink=1)"
    $SUDO mkfs.xfs -f -m reflink=1 "$DEV"
  elif [[ "$FS" == "xfs" ]]; then
    log "$DEV already has XFS, keeping its contents"
  else
    fail "$DEV holds a $FS filesystem; refusing to reformat. Wipe it yourself if intended: sudo wipefs -a $DEV"
  fi
  $SUDO mkdir -p "$DATA_MOUNT"
  UUID="$($SUDO blkid -s UUID -o value "$DEV")"
  grep -q "$UUID" /etc/fstab || echo "UUID=$UUID $DATA_MOUNT xfs defaults,noatime,nofail 0 2" | $SUDO tee -a /etc/fstab >/dev/null
  $SUDO mount "$DATA_MOUNT"
fi
$SUDO chown "$(id -u):$(id -g)" "$DATA_MOUNT"
# reflink must really work: per-arm volume snapshots rely on it
( cd "$DATA_MOUNT" && dd if=/dev/zero of=.rl_src bs=1M count=8 status=none && cp --reflink=always .rl_src .rl_dst ) \
  || fail "reflink copy failed on $DATA_MOUNT (not XFS with reflink=1?)"
rm -f "$DATA_MOUNT"/.rl_src "$DATA_MOUNT"/.rl_dst
log "data filesystem: $(findmnt -no SOURCE,FSTYPE,OPTIONS --target "$DATA_MOUNT")"

# ------------------------------------------------------------------ cgroup accounting so io.max works on container scopes
$SUDO mkdir -p /etc/systemd/system.conf.d
printf '[Manager]\nDefaultIOAccounting=yes\nDefaultMemoryAccounting=yes\nDefaultCPUAccounting=yes\n' \
  | $SUDO tee /etc/systemd/system.conf.d/90-pgvector-harness.conf >/dev/null
$SUDO systemctl daemon-reexec

# ------------------------------------------------------------------ podman: rootful, storage on the data disk
$SUDO mkdir -p "$DATA_MOUNT/containers/storage" /etc/containers
GR="$($SUDO podman info --format '{{.Store.GraphRoot}}' 2>/dev/null || true)"
if [[ "$GR" != "$DATA_MOUNT/containers/storage" ]]; then
  log "pointing podman graphroot to $DATA_MOUNT/containers/storage (was ${GR:-unset})"
  [[ -f /etc/containers/storage.conf ]] && $SUDO cp -n /etc/containers/storage.conf /etc/containers/storage.conf.orig
  printf '[storage]\ndriver = "overlay"\nrunroot = "/run/containers/storage"\ngraphroot = "%s/containers/storage"\n' "$DATA_MOUNT" \
    | $SUDO tee /etc/containers/storage.conf >/dev/null
  $SUDO podman system migrate 2>/dev/null || true
fi
$SUDO podman pull "$IMAGE" >/dev/null && log "pulled $IMAGE"

# ------------------------------------------------------------------ python env
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  log "installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
( cd "$REPO" && uv sync --frozen )          # fetches CPython 3.12 itself if the distro python is older

# ------------------------------------------------------------------ record environment for the runner
DEVNAME="$(lsblk -no PKNAME "$(findmnt -no SOURCE --target "$DATA_MOUNT")" | head -1)"
[[ -n "$DEVNAME" ]] || DEVNAME="$(basename "$(findmnt -no SOURCE --target "$DATA_MOUNT")")"
{
  echo "export DATA_MOUNT=$DATA_MOUNT"
  echo "export DATA_DEV_NAME=$DEVNAME"
  echo "export PATH=\$HOME/.local/bin:\$PATH"
} > "$REPO/ec2/.env"
log "data disk is /dev/$DEVNAME (io.max and /proc/diskstats use it)"

echo
check && log "READY. Next: STORAGE_LABEL=<gp3-3000iops|nvme|...> tmux new -s h './ec2/run_all_ec2.sh'" \
      || fail "some checks failed, see above"
