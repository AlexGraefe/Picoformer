#!/usr/bin/env bash
# Wait for the teacher to release both GPUs. Train on GPU 0 and evaluate on GPU 1.
set -euo pipefail
mountpoint -q /data || { echo "Missing /data volume" >&2; exit 1; }
run=/data/picoformer/resistors/distill-4096
case "${1:-original}" in
    original) export PICOFORMER_SFT_EXPANDED=0; output="$run/sft"; logs="$run/logs" ;;
    expanded) export PICOFORMER_SFT_EXPANDED=1; output="$run/sft-expanded"; logs="$output/logs" ;;
    *) echo "Use original or expanded" >&2; exit 1 ;;
esac
mkdir -p "$run"/{tmp,cache} "$logs"
ulimit -c 0
exec >> "$logs/sft.log" 2>&1
exec 8>"$run/sft.lock"
flock -n 8 || { echo "SFT already running"; exit 1; }
if [[ -e "$output/history.jsonl" ]]; then
    echo "Training history already exists in $output"
    exit 1
fi
if [[ "$PICOFORMER_SFT_EXPANDED" == 1 ]]; then
    echo "$(date -Is) Waiting for 3000 extra replies and teacher shutdown"
    # A teacher restart also releases its lock. Leave it free during retries.
    while [[ ! -f "$run/teacher-extra.jsonl" ]] || (( $(wc -l < "$run/teacher-extra.jsonl") < 3000 )); do
        sleep 30
    done
fi
exec 9>"$run/teacher.lock"
flock 9
export TMPDIR="$run/tmp" XDG_CACHE_HOME="$run/cache" UV_CACHE_DIR="$run/cache/uv"
export HF_HOME="$run/cache/huggingface" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_CACHE_PATH="$run/cache/cuda" TRITON_CACHE_DIR="$run/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$run/cache/inductor" MPLCONFIGDIR="$run/cache/matplotlib"
export TORCH_HOME="$run/cache/torch" WANDB_MODE=disabled
py=("$HOME/.local/bin/uv" run --no-sync python -B -u -m)
date -Is
"${py[@]}" picoformer.resistor_student prepare
"${py[@]}" picoformer.resistor_curves --watch > "$logs/report.log" 2>&1 &
report=$!
trap 'kill "$report" 2>/dev/null || true' EXIT
CUDA_VISIBLE_DEVICES=0 "${py[@]}" picoformer.resistor_student train > "$logs/train.log" 2>&1 &
trainer=$!
for epoch in 1 2 3 4 5; do
    while [[ ! -e "$output/epoch-$epoch/ready" ]]; do
        if ! kill -0 "$trainer" 2>/dev/null; then
            test -e "$output/epoch-$epoch/ready" || { echo "Missing checkpoint $epoch"; exit 1; }
        fi
        sleep 10
    done
    for batch in 32 16 8; do
        log="$logs/eval-$epoch.log"
        if CUDA_VISIBLE_DEVICES=1 "${py[@]}" picoformer.resistor_student eval \
                --epoch "$epoch" --batch "$batch" >> "$log" 2>&1; then
            break
        fi
        echo "Evaluation failed at epoch $epoch with batch $batch"
    done
done
wait "$trainer"
if [[ $(wc -l "$output"/eval-*.jsonl | tail -1 | awk '{print $1}') != 640 ]]; then
    echo "Missing held-out predictions"
    exit 1
fi
wait "$report"
trap - EXIT
date -Is
