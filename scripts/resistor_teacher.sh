#!/usr/bin/env bash
# Run from the repository root. Stop the local model server when the client exits.
set -euo pipefail
mountpoint -q /data || { echo "Missing /data volume" >&2; exit 1; }
run=/data/picoformer/resistors/distill-4096
stage=${1:-teacher}
case "$stage" in
    teacher) suffix="" ;;
    extra) suffix="-extra" ;;
    *) echo "Use teacher or extra" >&2; exit 1 ;;
esac
mkdir -p "$run"/{tmp,cache,logs}
export TMPDIR="$run/tmp" XDG_CACHE_HOME="$run/cache" UV_CACHE_DIR="$run/cache/uv"
export HF_HOME="$run/cache/huggingface" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_CACHE_PATH="$run/cache/cuda" CUDA_VISIBLE_DEVICES=0,1
ulimit -c 0
exec >> "$run/logs/teacher$suffix.log" 2>&1
exec 9>"$run/teacher.lock"
flock -n 9 || { echo "Teacher already running"; exit 1; }
date -Is
"$HOME/llama.cpp/build/bin/llama-server" \
    -m /data/models/Qwen3.6-27B-UD-Q4_K_XL.gguf -ngl all -sm tensor -ts 43,57 \
    -fa on -np 16 -c 73728 -b 512 -ub 256 -cram 0 --host 127.0.0.1 --port 18127 \
    --no-webui --reasoning-budget 4096 >> "$run/logs/server$suffix.log" 2>&1 &
server=$!
trap 'kill -TERM "$server" 2>/dev/null || true; wait "$server" || true' EXIT
for attempt in {1..120}; do
    kill -0 "$server"
    if curl --noproxy '*' -fs http://127.0.0.1:18127/health > /dev/null; then
        "$HOME/.local/bin/uv" run --no-sync python -B -u -m picoformer.resistor_distill "$stage"
        date -Is
        exit 0
    fi
    sleep 1
done
echo "Teacher failed to become ready" >&2
exit 1
