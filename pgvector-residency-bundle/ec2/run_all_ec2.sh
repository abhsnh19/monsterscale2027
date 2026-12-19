#!/usr/bin/env bash
# One entry point: everything the local run produced, on this (EC2) host. Sequential and
# resumable: re-run the same command after any interruption and it continues.
#
#   STORAGE_LABEL=gp3-3000iops tmux new -s h './ec2/run_all_ec2.sh'
#   PROFILE=ec2-large STORAGE_LABEL=nvme ./ec2/run_all_ec2.sh
#
# env: PROFILE (default auto = sized to this instance's RAM; or ec2-small|ec2-large|ec2-xlarge|
#      auto-real|ec2-real-small|ec2-real-large|smoke), STORAGE_LABEL (recorded in every row),
#      FORCE_RESIZE=1 (regenerate the sized config), SKIP_IOPSCAP=1, SKIP_SIZING=1, QUICK=1 (harness check).
set -uo pipefail
cd "$(dirname "$0")/.."
REPO="$PWD"
PROFILE="${PROFILE:-${1:-auto}}"
mkdir -p logs "results/$PROFILE"
exec > >(tee -a "logs/ec2-$PROFILE.log") 2>&1
log() { echo "[$(date '+%F %T')] $*"; }
[[ -f ec2/.env ]] && . ec2/.env
export PATH="$HOME/.local/bin:$PATH"
export STORAGE_LABEL="${STORAGE_LABEL:-unlabelled-native}"
h() { uv run python -m harness.cli "$@"; }
QFLAG=""; [[ "${QUICK:-0}" == "1" ]] && QFLAG="--quick"

# 1. host ready? (bootstrap is idempotent; it only changes things that are missing)
if ! ./ec2/bootstrap.sh --check >/dev/null 2>&1; then
  log "host not ready, running bootstrap"
  ./ec2/bootstrap.sh || { log "bootstrap failed"; exit 1; }
  [[ -f ec2/.env ]] && . ec2/.env
fi

# 2. config sized to this machine
GEN=ec2/config-ec2.generated.yaml
if [[ ! -f $GEN || "${FORCE_RESIZE:-0}" == "1" ]]; then
  uv run python ec2/size.py --write "$GEN" || { log "sizing failed"; exit 1; }
fi
export HARNESS_CONFIG="$REPO/$GEN"
log "profile=$PROFILE storage=$STORAGE_LABEL config=$HARNESS_CONFIG"

# 3. preflight (includes: reflink snapshots, memory limit enforced, io.max works, free disk)
log "preflight"; h preflight || { log "preflight failed"; exit 1; }

# 4. real disk baseline (once per storage label)
BASE="results/$PROFILE/disk_baseline.json"
if [[ ! -f $BASE ]] || ! grep -q "\"storage_label\": \"$STORAGE_LABEL\"" "$BASE"; then
  log "fio baseline"; uv run python ec2/disk_baseline.py --profile "$PROFILE" || log "fio baseline failed (continuing)"
fi

# 5. data + build (skipped when build.json exists)
if [[ ! -f "results/$PROFILE/build.json" ]]; then
  log "build $PROFILE"; h build --profile "$PROFILE" || { log "build failed"; exit 1; }
fi

# 6. measurements
[[ -f "results/$PROFILE/recall.json" ]] || { log "recall"; h recall --profile "$PROFILE" || log "recall failed (continuing)"; }
log "sweep uniform (ef 40,100 x clients 1,8,32 x 10 ratios)"
h sweep --profile "$PROFILE" $QFLAG || { log "sweep failed"; exit 1; }
if [[ "$PROFILE" != *real* ]]; then      # zipf probes exist only for the synthetic corpus
  log "sweep zipf (ef 40)"
  h sweep --profile "$PROFILE" --skews zipf1.1 --ef 40 --clients 1 8 32 $QFLAG || log "zipf sweep failed (continuing)"
fi
NCOLD=$(uv run python -c "import yaml,os;print(len(yaml.safe_load(open(os.environ['HARNESS_CONFIG']))['coldstart']['ratios']))")
if [[ "$(cat "results/$PROFILE/coldstart.jsonl" 2>/dev/null | wc -l)" -lt "$NCOLD" ]]; then
  log "coldstart"; h coldstart --profile "$PROFILE" $QFLAG || log "coldstart failed (continuing)"
fi
if [[ "${SKIP_IOPSCAP:-0}" != "1" ]]; then
  log "iopscap (emulated IOPS tiers; the real EBS tier comparison is in ec2/run_ebs_tiers.md)"
  h iopscap --profile "$PROFILE" || log "iopscap failed (continuing)"
fi
if [[ "${SKIP_SIZING:-0}" != "1" && ! -f results/sizing.csv ]]; then
  log "sizing model"; h sizing || log "sizing failed (continuing)"
fi

# 7. report, charts, bundle
log "report"; h report --profile "$PROFILE"
uv run python ec2/charts_ec2.py --profile "$PROFILE" || log "charts failed (continuing)"
./ec2/collect.sh "$PROFILE" || log "collect failed"
log "done"
