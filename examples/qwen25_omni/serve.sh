#!/bin/sh
set -eu

MODEL=Qwen/Qwen2.5-Omni-3B
REVISION=f75b40e3da2003cdd6e1829b1f420ca70797c34e
case ${1:-} in
  3b) shift ;;
  7b)
    MODEL=Qwen/Qwen2.5-Omni-7B
    REVISION=ae9e1690543ffd5c0221dc27f79834d0294cba00
    shift
    ;;
esac

set -- vllm serve "$MODEL" --host 127.0.0.1 \
  --revision "$REVISION" --tokenizer-revision "$REVISION" \
  --dtype bfloat16 --max-model-len 32768 --max-num-seqs 1 \
  --mm-processor-cache-gb 1 \
  --limit-mm-per-prompt '{"audio":3,"image":0,"video":0}' "$@"

if [ -c /dev/kfd ]; then
  VLLM_PLUGINS='' exec uv run --no-project --python 3.12.12 \
    --index https://wheels.vllm.ai/rocm/0.20.0/rocm721 \
    --with 'vllm[audio]==0.20.0+rocm721' --with 'transformers==4.57.6' "$@"
fi

exec uv run --locked --project "$(dirname "$0")" --extra cuda "$@"
