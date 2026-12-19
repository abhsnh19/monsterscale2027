#!/usr/bin/env bash
# Build a tarball of the harness (no data, results, venv or logs) to copy to the instance.
#   ./ec2/package.sh                 -> ./pgvh-ec2.tgz
#   scp pgvh-ec2.tgz ec2-user@HOST:~
# Works with both GNU tar and macOS bsdtar.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="$(basename "$PWD")"
OUT="${1:-$PWD/pgvh-ec2.tgz}"
cd ..
tar -czf "$OUT" \
    --exclude="$NAME/data" --exclude="$NAME/results" --exclude="$NAME/results-archive" --exclude="$NAME/.venv" \
    --exclude="$NAME/logs" --exclude="$NAME/slides" --exclude="$NAME/.code-review-graph" --exclude="$NAME/pgvh-ec2.tgz" --exclude="$NAME/ec2/.env" \
    --exclude="$NAME/ec2/config-ec2.generated.yaml" --exclude='__pycache__' --exclude='*.pyc' --exclude='.DS_Store' \
    "$NAME"
echo "wrote $OUT ($(du -h "$OUT" | cut -f1)); on the instance: tar xzf $(basename "$OUT") && cd $NAME && ./ec2/bootstrap.sh"
