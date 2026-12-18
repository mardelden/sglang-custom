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
# Job 6f926c14 (4 jobs on 15 GiB) had cicc OOM-killed on the CUTLASS FP8 units
# (es_fp8_blockwise.cu, fp8_gemm_kernel.cu): those need ~7 GiB each in cicc.
JOBS=$(( (MEM_GIB - 2) / 7 )); [ "$JOBS" -ge 1 ] || JOBS=1
# One gencode per compile (SM120-only, below), so nvcc --threads has nothing to split.
THREADS=1
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$JOBS}"
NVCC_THREADS="${NVCC_THREADS:-$THREADS}"
echo "== sizing: ${MEM_GIB} GiB, $(nproc) vCPU -> ${CMAKE_BUILD_PARALLEL_LEVEL} jobs x ${NVCC_THREADS} nvcc threads"
OUT="$PWD/dist-kernel"

# SM120-only. The fleet runs only sm_120 (RTX PRO 6000), and sgl_kernel's
# load_utils.py loads its sm100/ library on every GPU except capability 90, so
# the vendor wheel's sm_90 and sm_100f device code never runs here. Drop those
# two gencodes at build time (the overlay source stays the vendor's); every
# target keeps sm_120a, which compiles the same code as in the vendor's wheel.
python3 - <<'PY'
import re
p = "python/sglang/kernels/aot/CMakeLists.txt"
s = open(p).read()
for g in ('"-gencode=arch=compute_90,code=sm_90"', '"-gencode=arch=compute_100f,code=sm_100f"'):
    n = s.count(g)
    assert n >= 1, f"{g} not found"
    s = s.replace(g, "")
    print(f"dropped {g} x{n}")
assert s.count('"-gencode=arch=compute_120a,code=sm_120a"') >= 2, "sm_120a must remain for common_ops and infllm_ops"
open(p, "w").write(s)
PY
# Nothing records a build's memory (Arcwright: Plinth emits no metrics), so sample
# it here every 15 s and report the peak, to tune jobs x threads from real numbers.
MEM_LOG="$TMPDIR/mem.log"
( while :; do free -m | awk 'NR==2{print $3}'; sleep 15; done ) > "$MEM_LOG" 2>/dev/null &
MEM_SAMPLER=$!
trap 'kill "$MEM_SAMPLER" 2>/dev/null || true' EXIT
cd python/sglang/kernels/aot
"$VENV/bin/python" -m build --wheel --no-isolation --outdir "$OUT" . \
  -Ccmake.define.ENABLE_BELOW_SM90=OFF \
  -Ccmake.define.SGL_KERNEL_ENABLE_FA3=OFF \
  -Ccmake.define.SGL_KERNEL_COMPILE_THREADS="$NVCC_THREADS" \
  -Ccmake.define.CMAKE_PREFIX_PATH="$TORCH_CMAKE"
kill "$MEM_SAMPLER" 2>/dev/null || true
echo "== memory: peak $(sort -n "$MEM_LOG" | tail -1) MiB used of $(free -m | awk 'NR==2{print $2}') MiB ($(wc -l < "$MEM_LOG") samples, ${CMAKE_BUILD_PARALLEL_LEVEL} jobs x ${NVCC_THREADS} threads)"
echo "== result"
ls -la "$OUT"
X="$(mktemp -d)"
"$VENV/bin/python" -c "import glob, zipfile; zipfile.ZipFile(glob.glob('$OUT/sglang_kernel-*.whl')[0]).extractall('$X')"
for so in $(find "$X" -name '*.so'); do
  echo "-- $(basename "$so"): $(du -h "$so" | cut -f1)"
  readelf -d "$so" | grep -E 'NEEDED.*(torch|c10)|RUNPATH|RPATH' || true
  cuobjdump --list-elf "$so" 2>/dev/null | grep -oE 'sm_[0-9]+[af]?' | sort | uniq -c || true
done
