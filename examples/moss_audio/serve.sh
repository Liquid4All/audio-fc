#!/bin/sh
set -eu

MODEL=OpenMOSS-Team/MOSS-Audio-8B-Instruct
REVISION=d4dc5a6d8cd79b43dcd82884c75e303b1ecd016d
example=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
set -- vllm serve "$MODEL" --host 127.0.0.1 --revision "$REVISION" \
  --tokenizer-revision "$REVISION" --served-model-name "$MODEL" --dtype bfloat16 \
  --tokenizer-mode slow --chat-template-content-format string \
  --enable-auto-tool-choice --tool-call-parser hermes --tensor-parallel-size 1 \
  --max-model-len 40960 --max-num-seqs 8 --enforce-eager --limit-mm-per-prompt '{"audio":8}' "$@"
if [ -e /dev/kfd ]; then
  export PYTHONPATH="$example/rocm${PYTHONPATH:+:$PYTHONPATH}"
  export VLLM_USE_AOT_COMPILE=0
  set -- --index https://wheels.vllm.ai/rocm/0.27.1/rocm723 --with 'vllm[audio]==0.27.1+rocm723' "$@"
else
  set -- --with 'vllm[audio]==0.27.1' "$@"
fi

exec uv run --no-project --python 3.12.13 --with 'transformers==5.14.1' --with "$example/vllm_plugin" "$@"
