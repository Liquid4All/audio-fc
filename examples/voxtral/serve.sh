#!/bin/sh
set -eu

MODEL=mistralai/Voxtral-Mini-3B-2507
REVISION=3060fe34b35ba5d44202ce9ff3c097642914f8f3
example=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
set -- python "$example/vllm_server.py" serve "$MODEL" \
  --host 127.0.0.1 --revision "$REVISION" --served-model-name "$MODEL" \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --enable-auto-tool-choice --tool-call-parser mistral --api-server-count 1 \
  --max-model-len 32768 --max-num-seqs 1 --limit-mm-per-prompt '{"audio":3}' "$@"
if [ -e /dev/kfd ]; then
  export PYTHONPATH="$example/rocm${PYTHONPATH:+:$PYTHONPATH}"
  export VLLM_USE_AOT_COMPILE=0
  set -- --index https://wheels.vllm.ai/rocm/0.27.1/rocm723 --with 'vllm[audio]==0.27.1+rocm723' "$@"
else
  set -- --with 'vllm[audio]==0.27.1' "$@"
fi

exec uv run --no-project --python 3.12.12 --with 'transformers==5.9.0' \
  --with 'mistral-common[audio]==1.11.7' --with 'soundfile==0.14.0' --with 'soxr==1.1.0' "$@"
