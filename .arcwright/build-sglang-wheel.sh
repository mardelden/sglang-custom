#!/usr/bin/env bash
# Build the SGLang wheel (python/ plus its rust/ pyo3 extensions) on Arcwright's
# cuda-amd64 builder. Output: dist/sglang-*.whl, returned as the file bundle.
#
# The wheel carries no fleet patches: deploy applies them to the installed
# site-packages, exactly as for the stock release wheel.
set -euo pipefail

# The upstream commit this build branch sits on. The source arrives as a
# `git archive` with no .git, so setuptools-scm cannot read it. The local label
# names the upstream commit and the build-branch commit Arcwright archived.
UPSTREAM_COMMIT=1ca94a0c10
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG="0.0.0.dev1+g${UPSTREAM_COMMIT:0:9}.aw${ARCWRIGHT_SOURCE_COMMIT:0:9}"

# Build with the profile's pinned compiler. rust/rust-toolchain.toml says 1.92,
# which rustup would honor (and download) whenever cargo runs inside rust/; the
# crates set no MSRV and no deny(warnings), so 1.95 is safe.
export RUSTUP_TOOLCHAIN=1.95.0

echo "== guest"
nproc; free -g 2>/dev/null | head -2 || true; df -h . 2>/dev/null | tail -1 || true
echo "== toolchain"
python3.12 --version; rustc --version; cargo --version
command -v rustup >/dev/null && rustup show active-toolchain || echo "rustup: none (cargo $(cargo --version | cut -d' ' -f2) used as-is)"
command -v uv >/dev/null && uv --version || echo "uv: none"

# The guest runs as an unprivileged user whose ~/.cache is root-owned. Newer
# coordinators set XDG_CACHE_HOME and TMPDIR under /build; until then (or if
# either is unwritable) keep both inside the build tree.
writable() { [ -n "${1:-}" ] && mkdir -p "$1" 2>/dev/null && [ -w "$1" ]; }
writable "${XDG_CACHE_HOME:-}" || export XDG_CACHE_HOME="$PWD/.cache"
writable "${TMPDIR:-}" || export TMPDIR="$PWD/.tmp"
writable "${CARGO_HOME:-}" || export CARGO_HOME="$XDG_CACHE_HOME/cargo"
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
echo "XDG_CACHE_HOME=$XDG_CACHE_HOME TMPDIR=$TMPDIR CARGO_HOME=${CARGO_HOME:-} RUSTUP_HOME=${RUSTUP_HOME:-}"

export CARGO_BUILD_JOBS="$(nproc)"
VENV="$TMPDIR/wheel-venv"
python3.12 -m venv "$VENV"
"$VENV/bin/pip" install --quiet --upgrade pip build

cd python
"$VENV/bin/python" -m build --wheel --outdir ../dist .

echo "== result"
ls -la ../dist
"$VENV/bin/python" - <<'EOF'
import zipfile, glob
whl = glob.glob("../dist/sglang-*.whl")[0]
names = zipfile.ZipFile(whl).namelist()
exts = [n for n in names if "rust_extensions" in n and n.endswith(".so")]
print(f"{whl}: {len(names)} files; rust extensions: {exts}")
assert len(exts) == 3, "expected the three pyo3 extensions (_server, _grpc, _multimodal)"
EOF
