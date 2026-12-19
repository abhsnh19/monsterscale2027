#!/usr/bin/env bash
# Bundle results + environment for download:  ./ec2/collect.sh [profile]
#   scp ec2-user@HOST:~/pgvh-collect/*.tar.gz .
set -uo pipefail
cd "$(dirname "$0")/.."
PROFILE="${1:-${PROFILE:-auto}}"
[[ -f ec2/.env ]] && . ec2/.env
TS="$(date +%Y%m%d-%H%M%S)"
LABEL="${STORAGE_LABEL:-unlabelled}"
OUTDIR="$HOME/pgvh-collect"; mkdir -p "$OUTDIR"
STAGE="$(mktemp -d)"
ENVF="results/$PROFILE/host_env.json"
mkdir -p "results/$PROFILE"
T=$(curl -s -m 2 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' || true)
imds() { curl -s -m 2 -H "X-aws-ec2-metadata-token: $T" "http://169.254.169.254/latest/meta-data/$1" || true; }
DEVNAME="${DATA_DEV_NAME:-}"
python3 - "$ENVF" <<PY
import json, subprocess, sys
def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
d = {
  "collected_at": "$TS", "profile": "$PROFILE", "storage_label": "$LABEL",
  "instance_type": "$(imds instance-type)", "az": "$(imds placement/availability-zone)", "instance_id": "$(imds instance-id)",
  "kernel": sh("uname -r"), "os": sh(". /etc/os-release; echo \$PRETTY_NAME"), "vcpus": int(sh("nproc")),
  "mem_total_mb": int(sh("awk '/MemTotal/{print int(\$2/1024)}' /proc/meminfo")), "swap": sh("swapon --noheadings | wc -l"),
  "cpu_model": sh("lscpu | sed -n 's/^Model name: *//p' | head -1"),
  "podman": sh("podman --version"), "data_dev": "$DEVNAME",
  "lsblk": sh("lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINTS,MODEL"),
  "data_mount": sh("findmnt --target ${DATA_MOUNT:-/data} -o SOURCE,FSTYPE,OPTIONS"),
  "nvme_id": sh("sudo nvme id-ctrl /dev/$DEVNAME 2>/dev/null | head -5") if "$DEVNAME" else "",
}
json.dump(d, open(sys.argv[1], "w"), indent=2)
PY
mkdir -p "$STAGE/pgvh"
cp -r "results/$PROFILE" "$STAGE/pgvh/results-$PROFILE"
for f in results/sizing.csv results/sizing_model.json; do [[ -f $f ]] && cp "$f" "$STAGE/pgvh/"; done
cp "logs/ec2-$PROFILE.log" "$STAGE/pgvh/" 2>/dev/null || true
cp ec2/config-ec2.generated.yaml "$STAGE/pgvh/" 2>/dev/null || true
OUT="$OUTDIR/pgvh-$PROFILE-$LABEL-$TS.tar.gz"
tar -czf "$OUT" -C "$STAGE" pgvh
rm -rf "$STAGE"
echo "bundle: $OUT ($(du -h "$OUT" | cut -f1))"
