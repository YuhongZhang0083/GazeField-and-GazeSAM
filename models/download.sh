#!/bin/bash
# Fetch a SAM 2.1 checkpoint into this directory.
#
# 'small' is the default the pupil tracker uses: 'tiny' degrades badly at
# reduced resolution, and 'large' costs 5x the size for no measurable gain on
# an eye crop.
set -euo pipefail
MODEL="${1:-small}"
BASE="https://dl.fbaipublicfiles.com/segment_anything_2/092824"
case "$MODEL" in
  tiny|small|base_plus|large) ;;
  *) echo "usage: $0 [tiny|small|base_plus|large]" >&2; exit 1 ;;
esac
FILE="sam2.1_hiera_${MODEL}.pt"
cd "$(dirname "$0")"
echo "downloading $FILE ..."
curl -L -f --progress-bar -o "$FILE" "$BASE/$FILE"
ls -lh "$FILE"
