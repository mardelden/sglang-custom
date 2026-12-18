# Shared by both build scripts: the guest's writable dirs and a venv carrying
# the image's exact torch (torch 2.13.0+cu130). Both the radix-tree extension
# (tch) and sglang-kernel link libtorch, so they must build against the torch
# the serving venv runs.
TORCH_SPEC="torch==2.13.0+cu130"
TORCH_INDEX="https://download.pytorch.org/whl/cu130"

writable() { [ -n "${1:-}" ] && mkdir -p "$1" 2>/dev/null && [ -w "$1" ]; }
writable "${XDG_CACHE_HOME:-}" || export XDG_CACHE_HOME="$PWD/.cache"
writable "${TMPDIR:-}" || export TMPDIR="$PWD/.tmp"
writable "${CARGO_HOME:-}" || export CARGO_HOME="$XDG_CACHE_HOME/cargo"
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"

echo "== guest"
nproc; free -g 2>/dev/null | head -2 || true; df -h . 2>/dev/null | tail -1 || true
echo "== toolchain"
python3.12 --version; nvcc --version | tail -1; cmake --version | head -1

VENV="$TMPDIR/build-venv"
python3.12 -m venv "$VENV"
"$VENV/bin/pip" install --quiet --upgrade pip
"$VENV/bin/pip" install --quiet "$TORCH_SPEC" --index-url "$TORCH_INDEX" \
  --extra-index-url https://pypi.org/simple
"$VENV/bin/python" -c 'import torch; print("== build torch", torch.__version__, "cuda", torch.version.cuda)'
