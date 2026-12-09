#!/usr/bin/env bash
# Source from Bash after creating .venv and the project-local CUDA toolkit.
VLLM_RE_PROJECT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$VLLM_RE_PROJECT/.venv/bin/activate"

export CUDA_HOME="${VLLM_RE_CUDA_HOME:-$VLLM_RE_PROJECT/.install/build-deps/nvidia/cu13}"
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export CC="${VLLM_RE_CC:-gcc-13}" CXX="${VLLM_RE_CXX:-g++-13}"
export CUDAHOSTCXX="$CXX"
# Keep the compiler and CUDA headers from the same toolkit release.
export CPATH="$CUDA_HOME/include"
export CPLUS_INCLUDE_PATH="$CUDA_HOME/include"
export C_INCLUDE_PATH="$CUDA_HOME/include"
export LIBRARY_PATH="$CUDA_HOME/lib"

export TMPDIR="$VLLM_RE_PROJECT/.install/tmp"
export UV_CACHE_DIR="$VLLM_RE_PROJECT/.install/uv-cache"
export XDG_CACHE_HOME="$VLLM_RE_PROJECT/.install/xdg-cache"
export XDG_CONFIG_HOME="$VLLM_RE_PROJECT/.install/xdg-config"
export XDG_DATA_HOME="$VLLM_RE_PROJECT/.install/xdg-data"
export HF_HOME="$VLLM_RE_PROJECT/.install/huggingface"
export TORCH_HOME="$VLLM_RE_PROJECT/.install/torch"
export VLLM_CACHE_ROOT="$VLLM_RE_PROJECT/.install/vllm"
export FLASHINFER_WORKSPACE_BASE="$VLLM_RE_PROJECT/.install"
export TILELANG_CACHE_DIR="$VLLM_RE_PROJECT/.install/tilelang"
export TRITON_CACHE_DIR="$VLLM_RE_PROJECT/.install/triton"
export TORCHINDUCTOR_CACHE_DIR="$VLLM_RE_PROJECT/.install/torchinductor"
export CUDA_CACHE_PATH="$VLLM_RE_PROJECT/.install/cuda-cache"
export PYTHONNOUSERSITE=1
mkdir -p "$TMPDIR" "$UV_CACHE_DIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$CUDA_CACHE_PATH"
