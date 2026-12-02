#!/bin/sh
set -eu

case "${1:-e4b}" in
  e2b) MODEL=google/gemma-4-E2B-it REVISION=3e22461f65e89153144f8adb70e3b8c2cc9845a7 ;;
  e4b) MODEL=google/gemma-4-E4B-it REVISION=ee0ef6023621cff504d758262d4e04895a5af4a2 ;;
  *) echo "Usage: $0 [e2b|e4b] [vLLM arguments]" >&2; exit 2 ;;
esac
if [ "$#" -gt 0 ]; then shift; fi

repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
set -- vllm serve "$MODEL" --revision "$REVISION" --tokenizer-revision "$REVISION" \
  --host 127.0.0.1 --dtype bfloat16 --max-model-len 32768 --max-num-seqs 1 \
  --limit-mm-per-prompt '{"image":16,"audio":3}' --enable-auto-tool-choice \
  --tool-call-parser gemma4 --worker-cls examples.gemma4.vllm_worker.Gemma4Worker "$@"
if [ -e /dev/kfd ]; then
  export PYTHONPATH="$repo/examples/gemma4/rocm:$PYTHONPATH"
  set -- --index https://wheels.vllm.ai/rocm/0.27.1/rocm723 --with 'vllm[audio]==0.27.1+rocm723' "$@"
else
  set -- --with 'vllm[audio]==0.27.1' "$@"
fi

exec uv run --no-project --python 3.12.12 --with 'transformers==5.14.1' "$@"
