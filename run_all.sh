#!/usr/bin/env bash
# Local (macOS podman-machine) run, everything in order. Resumable: re-run to continue.
#   ./run_all.sh smoke      # minutes, harness check
#   ./run_all.sh main       # the full experiment
# On a Linux/EC2 host use ./ec2/run_all_ec2.sh instead.
set -uo pipefail
cd "$(dirname "$0")"
PROFILE="${1:-smoke}"
QFLAG=""; [[ "${QUICK:-0}" == "1" ]] && QFLAG="--quick"
command -v uv >/dev/null || { echo "uv not found: https://docs.astral.sh/uv/"; exit 1; }
command -v podman >/dev/null || { echo "podman not found"; exit 1; }
mkdir -p logs "results/$PROFILE"
exec > >(tee -a "logs/local-$PROFILE.log") 2>&1
h() { uv run python -m harness.cli "$@"; }
h selftest                         || exit 1
h preflight                        || exit 1
[[ -f "results/$PROFILE/build.json" ]] || h build --profile "$PROFILE" || exit 1
[[ -f "results/$PROFILE/recall.json" ]] || h recall --profile "$PROFILE" || echo "recall failed (continuing)"
h sweep --profile "$PROFILE" $QFLAG || exit 1
h coldstart --profile "$PROFILE" $QFLAG || echo "coldstart failed (continuing)"
[[ -f results/sizing.csv ]] || h sizing || echo "sizing failed (continuing)"
h report --profile "$PROFILE"
