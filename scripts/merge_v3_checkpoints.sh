#!/usr/bin/env bash
# Merge checkpoints downloaded from Midway3 and AutoDL into local v3 output trees,
# link original 1987-2016 checkpoints into update, and print full completion status.
#
# Usage:
#   bash scripts/merge_v3_checkpoints.sh /path/to/midway_output /path/to/autodl_output

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE="${PROFILE:-appendix}"
ORIG_OUT="$REPO_DIR/_output/gkx-replication-v3"
UPD_OUT="$REPO_DIR/_output/gkx-update-appendix-v3"
mkdir -p "$ORIG_OUT/checkpoints" "$UPD_OUT/checkpoints"

for src in "$@"; do
    if [[ -d "$src/gkx-replication-v3/checkpoints" ]]; then
        echo "Merging original checkpoints from $src/gkx-replication-v3/checkpoints"
        rsync -a "$src/gkx-replication-v3/checkpoints/" "$ORIG_OUT/checkpoints/"
    fi
    if [[ -d "$src/gkx-update-appendix-v3/checkpoints" ]]; then
        echo "Merging update checkpoints from $src/gkx-update-appendix-v3/checkpoints"
        rsync -a "$src/gkx-update-appendix-v3/checkpoints/" "$UPD_OUT/checkpoints/"
    fi
done

export PYTHONPATH="$REPO_DIR/src"
echo "=== Inheriting original 1987-2016 checkpoints into update ==="
"$REPO_DIR/.venv/bin/python" "$REPO_DIR/src/gkx_training.py" \
    --prepared "$REPO_DIR/_output/gkx-update-current/prepared-v3" \
    --output "$UPD_OUT" \
    --profile "$PROFILE" \
    inherit \
    --prefix-prepared "$REPO_DIR/_output/gkx-original/prepared-v3" \
    --prefix-output "$ORIG_OUT"

echo "=== Original (1987-2016) status (target 390/390) ==="
"$REPO_DIR/.venv/bin/python" "$REPO_DIR/src/gkx_training.py" \
    --prepared "$REPO_DIR/_output/gkx-original/prepared-v3" \
    --output "$ORIG_OUT" \
    --profile "$PROFILE" \
    status

echo "=== Update (1987-2025) status (target 507/507) ==="
"$REPO_DIR/.venv/bin/python" "$REPO_DIR/src/gkx_training.py" \
    --prepared "$REPO_DIR/_output/gkx-update-current/prepared-v3" \
    --output "$UPD_OUT" \
    --profile "$PROFILE" \
    status
