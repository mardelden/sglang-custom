#!/usr/bin/env bash
# sglang-kernel 0.4.7 from the SAME patched tree (python/sglang/kernels/aot),
# with the vendor's CMake switches (scripts/build-stack.sh): no pre-SM90
# targets, no FA3 (the vendor ran 1 nvcc thread; we size threads to the guest). Output: dist-kernel/*.whl.
set -euo pipefail
source .arcwright/torch-env.sh
"$VENV/bin/pip" install --quiet build wheel "scikit-build-core>=0.10"
TORCH_CMAKE="$("$VENV/bin/python" -c 'import torch; print(torch.utils.cmake_prefix_path)')"
# Size the build from the guest, read at build time (Arcwright's guidance for
# memory-bound nvcc): parallel jobs = (GiB - 2) / ~4 GiB per CUTLASS-heavy job,
# and nvcc --threads compiles each job's gencode targets (sm_90, sm_100f,
# sm_120a: 3) in parallel to fill the remaining cores. --threads changes only
# how nvcc schedules its per-arch passes, not the code it emits.
MEM_GIB=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1048576 ))
JOBS=$(( (MEM_GIB - 2) / 4 )); [ "$JOBS" -ge 1 ] || JOBS=1
THREADS=$(( $(nproc) / JOBS )); [ "$THREADS" -le 3 ] || THREADS=3; [ "$THREADS" -ge 1 ] || THREADS=1
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$JOBS}"
NVCC_THREADS="${NVCC_THREADS:-$THREADS}"
echo "== sizing: ${MEM_GIB} GiB, $(nproc) vCPU -> ${CMAKE_BUILD_PARALLEL_LEVEL} jobs x ${NVCC_THREADS} nvcc threads"
OUT="$PWD/dist-kernel"
cd python/sglang/kernels/aot
"$VENV/bin/python" -m build --wheel --no-isolation --outdir "$OUT" . \
  -Ccmake.define.ENABLE_BELOW_SM90=OFF \
  -Ccmake.define.SGL_KERNEL_ENABLE_FA3=OFF \
  -Ccmake.define.SGL_KERNEL_COMPILE_THREADS="$NVCC_THREADS" \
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
