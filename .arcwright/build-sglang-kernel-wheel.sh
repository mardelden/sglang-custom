#!/usr/bin/env bash
# sglang-kernel 0.4.7 from the SAME patched tree (python/sglang/kernels/aot),
# with the vendor's CMake switches (scripts/build-stack.sh): no pre-SM90
# targets, no FA3, one nvcc thread per job. Output: dist-kernel/*.whl.
set -euo pipefail
source .arcwright/torch-env.sh
"$VENV/bin/pip" install --quiet build wheel "scikit-build-core>=0.10"
TORCH_CMAKE="$("$VENV/bin/python" -c 'import torch; print(torch.utils.cmake_prefix_path)')"
# 16 GiB guest: the vendor used 8 parallel jobs on a larger host; 6 keeps the
# CUTLASS-heavy nvcc jobs inside memory. Raise if Arcwright grants a bigger guest.
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-6}"
OUT="$PWD/dist-kernel"
cd python/sglang/kernels/aot
"$VENV/bin/python" -m build --wheel --no-isolation --outdir "$OUT" . \
  -Ccmake.define.ENABLE_BELOW_SM90=OFF \
  -Ccmake.define.SGL_KERNEL_ENABLE_FA3=OFF \
  -Ccmake.define.SGL_KERNEL_COMPILE_THREADS=1 \
  -Ccmake.define.CMAKE_PREFIX_PATH="$TORCH_CMAKE"
echo "== result"
ls -la "$OUT"
X="$(mktemp -d)"
"$VENV/bin/python" -c "import glob, zipfile; zipfile.ZipFile(glob.glob('$OUT/sglang_kernel-*.whl')[0]).extractall('$X')"
for so in $(find "$X" -name '*.so'); do
  echo "-- $(basename "$so"): $(du -h "$so" | cut -f1)"
  readelf -d "$so" | grep -E 'NEEDED.*(torch|c10)|RUNPATH|RPATH' || true
  cuobjdump --list-elf "$so" 2>/dev/null | grep -oE 'sm_[0-9]+[af]?' | sort | uniq -c || true
done
