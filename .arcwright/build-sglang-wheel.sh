#!/usr/bin/env bash
# Build the SGLang wheel (python/ plus its rust/ pyo3 extensions) on Arcwright's
# cuda-amd64 builder. Output: dist/sglang-*.whl, returned as the file bundle.
#
# The wheel carries no fleet patches: deploy applies them to the installed
# site-packages, exactly as for the stock release wheel.
set -euo pipefail

# The upstream commit this build branch sits on. The source arrives as a
# `git archive` with no .git, so setuptools-scm cannot read it; the local label
# marks the wheel as Arcwright-built.
UPSTREAM_COMMIT=1ca94a0c10
export SETUPTOOLS_SCM_PRETEND_VERSION="0.0.0.dev1+g${UPSTREAM_COMMIT:0:9}.arcwright"

echo "== guest"
nproc; free -g 2>/dev/null | head -2 || true; df -h . 2>/dev/null | tail -1 || true
echo "== toolchain"
python3.12 --version; rustc --version; cargo --version
command -v rustup >/dev/null && rustup show active-toolchain || echo "rustup: none (cargo $(cargo --version | cut -d' ' -f2) used as-is)"
command -v uv >/dev/null && uv --version || echo "uv: none"

export CARGO_BUILD_JOBS="$(nproc)"
python3.12 -m venv /tmp/wheel-venv
/tmp/wheel-venv/bin/pip install --quiet --upgrade pip build

cd python
/tmp/wheel-venv/bin/python -m build --wheel --outdir ../dist .

echo "== result"
ls -la ../dist
/tmp/wheel-venv/bin/python - <<'EOF'
import zipfile, glob
whl = glob.glob("../dist/sglang-*.whl")[0]
names = zipfile.ZipFile(whl).namelist()
exts = [n for n in names if "rust_extensions" in n and n.endswith(".so")]
print(f"{whl}: {len(names)} files; rust extensions: {exts}")
assert len(exts) == 3, "expected the three pyo3 extensions (_server, _grpc, _multimodal)"
EOF
