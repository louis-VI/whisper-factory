#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/root/miniconda3/bin/python}"
TORCH_VERSION="${TORCH_VERSION:-2.7.1+cu128}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.22.1+cu128}"
NUMPY_VERSION="${NUMPY_VERSION:-2.1.3}"
FSSPEC_VERSION="${FSSPEC_VERSION:-2024.9.0}"
PILLOW_VERSION="${PILLOW_VERSION:-11.3.0}"
INDEX_URL="${PYTORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
EXTRA_INDEX_URL="${PYTORCH_EXTRA_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
GPU_PACKAGE_DIR="${GPU_PACKAGE_DIR:-/root/asr-runtime/gpu-py312-cu128}"
PIP_TMPDIR="${PIP_TMPDIR:-/dev/shm/whisper-gpu-pip-tmp}"
PIP_CACHE_DIR="${PIP_CACHE_DIR:-/dev/shm/whisper-gpu-pip-cache}"

mkdir -p "$PIP_TMPDIR" "$PIP_CACHE_DIR"
PIP_ARGS=(
  -m pip install --upgrade --cache-dir "$PIP_CACHE_DIR" --retries 10 --timeout 300
  --index-url "$INDEX_URL" --extra-index-url "$EXTRA_INDEX_URL"
)
if [[ -n "$GPU_PACKAGE_DIR" ]]; then
  mkdir -p "$GPU_PACKAGE_DIR"
  PIP_ARGS+=(--target "$GPU_PACKAGE_DIR")
fi
PIP_ARGS+=(
  "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" "numpy==$NUMPY_VERSION"
  "fsspec==$FSSPEC_VERSION" "pillow==$PILLOW_VERSION"
)
for ATTEMPT in 1 2 3; do
  if TMPDIR="$PIP_TMPDIR" "$PYTHON" "${PIP_ARGS[@]}"; then
    break
  fi
  if [[ "$ATTEMPT" == "3" ]]; then
    echo "PyTorch 安装连续 3 次失败，请检查网络后重试；已完成下载仍保留在 $PIP_CACHE_DIR" >&2
    exit 1
  fi
  echo "PyTorch 下载/安装失败，5 秒后进行第 $((ATTEMPT + 1)) 次尝试（复用缓存）..." >&2
  sleep 5
done

if [[ -n "$GPU_PACKAGE_DIR" ]]; then
  SITE_PACKAGES="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
  PTH_FILE="${GPU_PTH_FILE:-$SITE_PACKAGES/99-whisper-factory-gpu.pth}"
  printf '%s\n' "$GPU_PACKAGE_DIR" > "$PTH_FILE"
  echo "GPU 包目录已通过 $PTH_FILE 接入 Python：$GPU_PACKAGE_DIR"
fi
cd "$ROOT"
PYTHONPATH="${GPU_PACKAGE_DIR:+$GPU_PACKAGE_DIR:}$ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" scripts/check_gpu.py
