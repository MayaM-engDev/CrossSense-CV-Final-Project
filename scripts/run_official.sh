#!/usr/bin/env bash
# Our code: runs the official Tip-Adapter code unchanged and saves the ten logs.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/results/official"

cd "$ROOT/third_party/Tip-Adapter"

for d in caltech101 oxford_flowers; do
  for s in 1 2 4 8 16; do
    tmp="/tmp/${d}_${s}shot.yaml"
    sed -e "s|^root_path:.*|root_path: '$ROOT/DATA'|" \
        -e "s|^shots:.*|shots: $s|" \
        "$ROOT/configs/$d.yaml" > "$tmp"
    python main.py --config "$tmp" 2>&1 | tee "$ROOT/results/official/${d}_${s}shot.log"
  done
done