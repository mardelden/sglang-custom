# Runtime `sglang-1215` (proxmox plan 200, R1)

Native replacement for `lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d` and the
day-0 `lmsysorg/sglang:qwen4` image. Two parts, both content-checked:

1. **SGLang**: the Arcwright wheel built from this branch (upstream `2e64d25d`,
   unpatched). Its radix-tree extension links libtorch, so it is built against the
   venv's exact torch (`2.15.0+cu134`).
2. **Everything else**: `sglang-1215.pins.txt`, the image's 374 resolved pins with
   hashes. Install with `--no-deps --require-hashes`; the image's own set does not
   resolve (it was assembled with `--no-deps` steps), so re-resolving is wrong.
   Every pin was checked downloadable for linux x86_64 / Python 3.12 (2026-12-17).

## The image's five extras: not installed

The profiles moving here (nemotron3.5-decision-8b-nvfp4-32k, qwen4-35b-nvfp4-mtp,
qwen4-35b-nvfp4-dflash2, qwen4-35b-fp8-mtp, qwen4-35b-bf16-mtp) are all TP1 on one
RTX PRO 6000 (sm_120) and set none of the flags that use them. Checked against
SGLang `2e64d25d`:

| Extra | What uses it | Why not here |
|---|---|---|
| mscclpp | `--enable-mscclpp` all-reduce, `world_size > 1` only | TP1 everywhere |
| halops | opt-in `--fp8-gemm-backend halops`; DSA indexer top-k | that top-k registration is `min_sm=(10,0), max_sm=(10,9)`; sm_120 never selects it |
| hpc-ops (`hpc`) | `hpc` attention / MoE-runner backends, `SGLANG_OPT_BF16_FP32_GEMM_ALGO=hpc`, Hunyuan-V4 | none set; the GEMM default is `cublas` |
| sgl-nvidia-mega | `--enable-nvidia-megakernel` (default off) | not set; its specs cover DeepSeek-V4, Qwen3.5-MoE, Kimi-K3, GLM-5.3 only |
| MiniMax MSA (2 pkgs) | MiniMax models (megakernel / monokernel specs) | no MiniMax profile |

Caveat checked: SGLang loads every installed `sglang.srt.plugins` entry point at
startup. Both plugins here only register specs, and sgl-nvidia-mega's one
argument-resolution hook returns at once unless `--enable-nvidia-megakernel` is set,
so removing them changes nothing for these profiles.

Add an extra back (as its own Arcwright wheel) only for a profile that sets its flag.
