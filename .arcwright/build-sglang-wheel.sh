#!/usr/bin/env bash
# Build the SGLang wheel (python/ plus its rust/ pyo3 extensions) on Arcwright's
# cuda-amd64 builder. Output: dist/sglang-*.whl, returned as the file bundle.
#
# The wheel carries no fleet patches: deploy applies them to the installed
# site-packages, exactly as for the stock release wheel.
set -euo pipefail

# The upstream commit this build branch sits on (.arcwright/UPSTREAM). The source
# arrives as a `git archive` with no .git, so setuptools-scm cannot read it. The
# local label names the upstream commit and the build-branch commit Arcwright
# archived.
UPSTREAM_COMMIT="$(tr -d '[:space:]' < .arcwright/UPSTREAM)"
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG="0.0.0.dev1+g${UPSTREAM_COMMIT:0:9}.aw${ARCWRIGHT_SOURCE_COMMIT:0:9}"

# The radix-tree extension links libtorch through the tch crate, so the wheel is
# bound to the torch it is built against. Build against exactly the torch the
# serving venv runs (the image's pin), not whatever torch==2.15.0 PyPI serves.
TORCH_SPEC="torch==2.15.0+cu134"
TORCH_INDEX="https://download.pytorch.org/whl/cu134"

# Build with the profile's pinned compiler. rust/rust-toolchain.toml pins an
# older channel, which rustup would honor (and download) whenever cargo runs
# inside rust/; the crates set no MSRV and no deny(warnings).
export RUSTUP_TOOLCHAIN=1.95.0

echo "== guest"
nproc; free -g 2>/dev/null | head -2 || true; df -h . 2>/dev/null | tail -1 || true
echo "== toolchain"
python3.12 --version; rustc --version; cargo --version
command -v rustup >/dev/null && rustup show active-toolchain || echo "rustup: none"

# The guest runs as an unprivileged user whose ~/.cache is root-owned. The
# coordinator sets XDG_CACHE_HOME and TMPDIR under /build; if either is missing
# or unwritable, keep it inside the build tree.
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
"$VENV/bin/pip" install --quiet --upgrade pip
"$VENV/bin/pip" install --quiet "$TORCH_SPEC" --index-url "$TORCH_INDEX" \
  --extra-index-url https://pypi.org/simple
"$VENV/bin/pip" install --quiet build wheel "setuptools>=61.0" "setuptools-rust>=1.11" "setuptools-scm>=8.0"
"$VENV/bin/python" -c 'import torch; print("== build torch", torch.__version__, "cuda", torch.version.cuda)'

# --no-isolation: build against the torch installed above (pyproject's build
# requirements would otherwise pull PyPI's torch into an isolated env).
cd python
"$VENV/bin/python" -m build --wheel --no-isolation --outdir ../dist .

echo "== result"
ls -la ../dist
# Every crate that declares a python-module must ship a compiled extension.
"$VENV/bin/python" - <<'EOF'
import glob, re, zipfile
whl = glob.glob("../dist/sglang-*.whl")[0]
so = [n for n in zipfile.ZipFile(whl).namelist() if n.endswith(".so")]
want = []
for toml in sorted(glob.glob("../rust/*/Cargo.toml")):
    m = re.search(r'^\s*python-module\s*=\s*"([^"]+)"', open(toml).read(), re.M)
    if m:
        want.append(m.group(1))
missing = [mod for mod in want if not any(n.startswith(mod.replace(".", "/") + ".") for n in so)]
print(f"{whl}: declared extensions {want}; shipped .so {so}")
assert want and not missing, f"missing compiled extensions: {missing}"
EOF
# Show what the torch-linked extension needs at runtime (libtorch, no absolute rpath).
SO_DIR="$(mktemp -d)"
"$VENV/bin/python" -c "import glob, zipfile; z = zipfile.ZipFile(glob.glob('../dist/sglang-*.whl')[0]); [z.extract(n, '$SO_DIR') for n in z.namelist() if 'rust_tree_core' in n and n.endswith('.so')]"
readelf -d "$(find "$SO_DIR" -name '*.so' | head -1)" | grep -E 'NEEDED|RPATH|RUNPATH' || true
