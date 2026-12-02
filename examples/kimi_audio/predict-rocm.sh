#!/bin/sh
set -eu

CDPATH= cd -- "$(dirname -- "$0")/../.."
project=examples/kimi_audio
export VIRTUAL_ENV="$PWD/$project/.venv"
export UV_PROJECT_ENVIRONMENT="$VIRTUAL_ENV"
export PATH="$VIRTUAL_ENV/bin:$PATH"
python="$VIRTUAL_ENV/bin/python"

attention_ready() {
  "$python" -c '
from importlib.metadata import version
from triton import __version__

raise SystemExit(not (
    __version__ == "3.5.1"
    and version("flash-attn") == "2.8.4"
    and version("amd-aiter") == "0.1.11.post2.dev15+g428e8e761"
))'
}

uv sync --locked --inexact --project "$project" --python 3.12.12 --extra rocm --no-install-package flash-attn
if ! attention_ready 2>/dev/null; then
  uv pip install --python "$python" pip==26.3 setuptools-scm==10.3.4 vcs-versioning==2.6.0 pybind11==3.1.0
  uv pip install --python "$python" --no-deps --reinstall-package triton triton==3.5.1
  # A fresh source build installs the matching AITER submodule into this environment.
  BUILD_TARGET=rocm FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE FLASH_ATTENTION_FORCE_BUILD=TRUE PREBUILD_KERNELS=0 \
    "$python" -m pip install --no-cache-dir --force-reinstall --no-build-isolation --no-deps \
    'flash-attn @ git+https://github.com/Dao-AILab/flash-attention.git@0f82fead0b2d59f6390c62a1d74e927159bc5a7b'
fi
attention_ready

FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE exec "$python" -m examples.kimi_audio.predict "$@"
