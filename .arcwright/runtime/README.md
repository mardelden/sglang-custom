# Runtime `ormandj-glm53-v050` (proxmox plan 200, R4)

Native replacement for `ghcr.io/ormandj/sglang-glm53-flash-sm120:v0.5.0`
(`sha256:b4c2f4fe…`), which serves `glm5.3-flash-w4a16-mtp-512k-tp2`. The image
is the vendor's locked stack (`stack.lock.json`, plans/200-data/S3-ormandj-sources):
six source trees, two of them patched. Here each tree is rebuilt on Arcwright from
the same commit + the same patch, and everything else comes from the image's
resolved pins.

1. **Arcwright wheels** (install after the pins, in this order). Each is content-checked
   against the vendor's tree.

   | Package | Source | Built from |
   |---|---|---|
   | sglang | c7be3e93 + `sglang-glm53-integration.patch` (tree d6ba0d49) + the vendor's packaging pins | this branch, `sglang-wheel` |
   | sglang-kernel 0.4.7 | same tree, `python/sglang/kernels/aot`, **sm_120a only** | this branch, `sglang-kernel-wheel` |
   | flashinfer-python 0.7.0 | 90a709ca + `flashinfer-glm53-integration.patch` (tree ece95b67), no NIXL | mardelden/flashinfer-custom `build/glm53-ormandj` |
   | nvidia-modelopt 0.47.0.dev0+gitc2aaa44f | c2aaa44f, unpatched | mardelden/Model-Optimizer-custom |
   | transformers 5.18.0.dev0 | 1e718279, unpatched | mardelden/transformers-custom |
   | sgl-deep-gemm 0.2.0+gitc518ae0a | c518ae0a + the vendor's VERSION edit | mardelden/sgl-deepgemm-custom |

   The sglang radix-tree extension, sglang-kernel and DeepGEMM's `_C.so` link
   libtorch: they are built against `torch==2.13.0+cu130`, so torch must stay pinned.

2. **Everything else**: `ormandj-glm53-v050.pins.txt`, the image's resolved pins with
   hashes (360). Install `--no-deps --require-hashes`; never re-resolve.

## The image's three local-build extras: not installed

Checked against the vendor-patched tree (c7be3e93 + patch) and the profile's flags
(TP2, `--disable-custom-all-reduce`, FlashInfer PCIe-IPC all-reduce via env,
`--moe-runner-backend flashinfer_cutlass`, `--attention-backend dsa`):

| Extra | What uses it | Why not here |
|---|---|---|
| mscclpp | `--enable-mscclpp` only (`pymscclpp.py` imports `mscclpp` lazily, `use_mscclpp` is that flag) | not set |
| hpc-ops | `--moe-runner-backend hpc_ops`, the `hpc` attention backend, `SGLANG_OPT_BF16_FP32_GEMM_ALGO=hpc`, Hunyuan-V4 | none set; the runner refuses anything but SM90 ("HPC-Ops kernels ship sm90a only"); our cards are sm_120 |
| sglang-router | the separate router/gateway process; in this tree only test fixtures import it | the fleet serves the engine directly |

Not read from this image: the three packages' own entry points (the image's layers
are not on disk in a readable form). In R1's image the hpc-ops and mscclpp builds
registered no `sglang.srt.plugins` entry point; the parity serve is the check here,
since SGLang loads every installed plugin at startup. nixl and
sgl-deep-ep stay (PyPI wheels, image parity), though the profile uses neither
(no PD disaggregation, EP 1).

## From the image's environment

The image (`docker image inspect`) sets, besides the CUDA base variables:
`FLASHINFER_CUDA_ARCH_LIST=12.0f`, `TVM_FFI_CUDA_ARCH_LIST=12.0`,
`FLASHINFER_NO_DOWNLOAD=1`, `MAX_JOBS=12`, `SGLANG_RUST_BUILD_MODE=never`,
`CUDA_HOME=/usr/local/cuda` (13.0.3), `LIBRARY_PATH=/usr/local/cuda/lib64/stubs`,
`LD_LIBRARY_PATH=…:/usr/local/cuda/lib64`, and the four GLM variables the profile
already carries (`CUBLAS_WORKSPACE_CONFIG`, `SGLANG_ENABLE_PCIE_IPC_ALLREDUCE`,
`SGLANG_PCIE_IPC_MAX_NUMEL`, `SGLANG_EXPERIMENTAL_DSA_KPOOL_METADATA_FUSION`).
The FlashInfer and TVM-FFI arch lists decide what the JIT compiles (and key its
cache), so keep them. The image's CUDA is 13.0, which driver 580 runs natively: no
cuda-compat needed.
