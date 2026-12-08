#!/usr/bin/env bash
# The whole MNIST experiment of the paper, on one GPU, stage after stage (about 4 hours on an
# RTX 3080). LENTICULUM: the Lenticulum.jl checkout; PROJECT: a Julia environment with this
# folder's Project.toml whose [sources] point at that checkout (default: this folder, whose
# [sources] expect Lenticulum.jl four levels up; elsewhere, copy Project.toml and Manifest.toml
# to a scratch folder, rewrite the three paths, and pass it as PROJECT).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export LENTICULUM="${LENTICULUM:-$HERE/../../../../Lenticulum.jl}"
PROJECT="${PROJECT:-$HERE}"
R="$HERE/results"; mkdir -p "$R"
EX="$LENTICULUM/lib/VariationalDiffusion.jl/examples/mnist"

# the trained weights and the Gaussian reference they were trained with are in model/; the
# example code reads both from ~/.cache/lenticulum/mnist. TRAIN=1 retrains instead.
CACHE="$HOME/.cache/lenticulum/mnist"; mkdir -p "$CACHE"
if [ "${TRAIN:-0}" != 1 ]; then
  cp -n "$HERE/model/paper_convref.jld2" "$HERE/model/reference.jld2" "$CACHE/"
fi
if [ ! -f "$CACHE/paper_convref.jld2" ]; then
  (cd "$EX" && MODEL=paper_convref KIND=conv BLOCKS=1 REF=1 LABEL_WEIGHT=100 CLEAN=0.5 HELD_LOSS=0 \
     julia --project="$PROJECT" train.jl 100) > "$R/train.log" 2>&1
fi
for stage in "$@"; do
  julia --project="$PROJECT" "$HERE/paper.jl" "$stage" > "$R/$stage.log" 2>&1
done
