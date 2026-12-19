#!/bin/sh
# Build (if needed) and start the Muse-Glimmer-1.5-30B server on http://127.0.0.1:8080
# The model's drafter (faster generation) and image encoder are picked up when their files sit next to this folder
# or in ./models; set MUSE_DRAFT / MUSE_MMPROJ (or pass --draft-model / --mmproj) to choose others.
cd "$(dirname "$0")" || exit 1
make muse-server >/dev/null || exit 1
for d in models ..; do
    [ -z "$MUSE_DRAFT" ] && [ -f "$d/Muse-Glimmer-1.5-30B-dflash-Q8_0.gguf" ] && export MUSE_DRAFT="$d/Muse-Glimmer-1.5-30B-dflash-Q8_0.gguf"
    [ -z "$MUSE_MMPROJ" ] && [ -f "$d/Muse-Glimmer-1.5-30B-mmproj-BF16.gguf" ] && export MUSE_MMPROJ="$d/Muse-Glimmer-1.5-30B-mmproj-BF16.gguf"
done
exec ./muse-server "$@"
