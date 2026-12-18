#!/usr/bin/env bash
# The SGLang wheel of the patched GLM-5.3 tree (python/ + its rust/ pyo3
# extensions). Output: dist/sglang-*.whl. Unpatched by fleet patches.
set -euo pipefail
UPSTREAM_COMMIT="$(tr -d '[:space:]' < .arcwright/UPSTREAM)"
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG="0.0.0.dev1+g${UPSTREAM_COMMIT:0:9}.aw${ARCWRIGHT_SOURCE_COMMIT:0:9}"
# The vendor built with rust 1.92 (rust/rust-toolchain.toml); the crates set no
# MSRV and no deny(warnings), so build with the profile's pinned 1.95.
export RUSTUP_TOOLCHAIN=1.95.0
source .arcwright/torch-env.sh
rustc --version
export CARGO_BUILD_JOBS="$(nproc)"
"$VENV/bin/pip" install --quiet build wheel "setuptools>=80" "setuptools-rust" "setuptools-scm>=8,<10"
# --no-isolation: link the radix-tree extension against the torch installed above.
cd python
"$VENV/bin/python" -m build --wheel --no-isolation --outdir ../dist .
echo "== result"
ls -la ../dist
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
