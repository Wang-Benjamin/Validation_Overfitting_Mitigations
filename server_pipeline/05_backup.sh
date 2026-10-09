#!/usr/bin/env bash
# Pack the experiment output folder into backups/<name>_<UTC time>.tgz for download.
# Usage: bash server_pipeline/05_backup.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO"
load_conda
conda activate base

OUT="$(output_dir)"
if [ ! -d "$OUT" ]; then
  echo "No $OUT folder yet; nothing to back up." >&2
  exit 1
fi
mkdir -p backups
FILE="backups/${OUT}_$(date -u +%Y%m%d_%H%MZ).tgz"
tar czf "$FILE" "$OUT"
ls -lh "$FILE"
echo "Download it: in the VS Code file list, right-click $FILE -> Download."
