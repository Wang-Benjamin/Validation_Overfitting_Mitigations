#!/usr/bin/env bash
# Put a backup made by 05_backup.sh back into the repo so 03_run.sh resumes from it.
# Usage: bash server_pipeline/06_restore.sh backups/runs_train1000_20261009_0600Z.tgz
#        FORCE=1 bash server_pipeline/06_restore.sh <file>   # overwrite an existing folder
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO"

FILE="${1:?usage: 06_restore.sh <backup.tgz>}"
TOP="$(tar tzf "$FILE" | head -1 | cut -d/ -f1)"
if [ -d "$TOP" ] && [ "${FORCE:-0}" != 1 ]; then
  echo "$TOP already exists here. Compare it with the backup, then rerun with FORCE=1 to overwrite." >&2
  exit 1
fi
tar xzf "$FILE"
echo "Restored $TOP from $FILE."
find "$TOP" -name history.jsonl -exec sh -c 'echo "$1: $(grep -c "\"record_type\": \"epoch\"" "$1") completed epochs"' _ {} \;
