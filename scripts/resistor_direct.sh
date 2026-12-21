#!/usr/bin/env bash
# Run from the repository root, one worker per role.
set -euo pipefail
mountpoint -q /data || exit 1
run=/data/picoformer/resistors/direct-5-qlora
mkdir -p "$run"/{logs,tmp,cache}
export TMPDIR="$run/tmp" XDG_CACHE_HOME="$run/cache" UV_CACHE_DIR="$run/cache/uv"
export HF_HOME="$run/cache/huggingface" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_CACHE_PATH="$run/cache/cuda" TRITON_CACHE_DIR="$run/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$run/cache/inductor" MPLCONFIGDIR="$run/cache/matplotlib"
export TORCH_HOME="$run/cache/torch" WANDB_MODE=disabled
ulimit -c 0
py=("$HOME/.local/bin/uv" run --no-sync python -B -u -m)
case "$1" in
    prepare)
        "${py[@]}" picoformer.resistor_direct prepare > "$run/logs/prepare.log" 2>&1
        ;;
    train)
        export CUDA_VISIBLE_DEVICES=1
        "${py[@]}" picoformer.resistor_direct train >> "$run/logs/train.log" 2>&1
        ;;
    eval)
        export CUDA_VISIBLE_DEVICES=0
        "${py[@]}" picoformer.resistor_direct eval --batch 16 >> "$run/logs/eval.log" 2>&1 ||
            "${py[@]}" picoformer.resistor_direct eval --batch 8 >> "$run/logs/eval.log" 2>&1
        ;;
    report)
        "${py[@]}" picoformer.resistor_direct_report --watch >> "$run/logs/report.log" 2>&1
        ;;
    *) echo "Use prepare, train, eval or report"; exit 1 ;;
esac
