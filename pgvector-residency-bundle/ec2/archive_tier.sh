#!/usr/bin/env bash
# Archive the measurements of the current storage tier so the same profile can be re-measured
# on another tier without redoing the (slow) data build. build.json, recall.json, the golden
# volume and the corpus stay in place.
#   ./ec2/archive_tier.sh <profile> <old-label>      e.g. ./ec2/archive_tier.sh auto gp3-3000iops
set -euo pipefail
cd "$(dirname "$0")/.."
P="${1:?profile}"; L="${2:?label of the tier just measured}"
D="results/$P"; A="results-archive/$P-$L"
mkdir -p "$A"
for f in sweep.jsonl coldstart.jsonl iopscap.jsonl summary.csv disk_baseline.json; do
  [[ -f $D/$f ]] && mv "$D/$f" "$A/$f"
done
[[ -d $D/charts ]] && mv "$D/charts" "$A/charts"
echo "archived to $A. Now change the volume (see ec2/run_ebs_tiers.md), then:"
echo "  STORAGE_LABEL=<new-label> PROFILE=$P ./ec2/run_all_ec2.sh"
