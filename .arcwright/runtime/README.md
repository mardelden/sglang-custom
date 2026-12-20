# Runtime `glimmer15` (Muse Glimmer 1.5 on sm_120)

SGLang for `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (+ its DFlash-2 `-assistant`).

## Source

- Upstream branch `muse-glimmer-1.5` @ `3fc24ddae2`: main `349256ab63` (2026-12-19 02:44 PST)
  + `[Feat] Muse Glimmer 1.5` + #59492 (Meta's reference changes, merged into that
  branch, **not** main) + #59538 (mlx). Integration PR to main: #59635 (draft).
- Plus open PR **#59636** (head `5407ee311d`), applied unchanged: makes
  `--kv-cache-dtype nvfp4` work on SM120/SM121 (NVFP4 global KV, BF16 window and
  draft KV). BF16 KV stays the default. Overlay branch:
  `overlay/muse-glimmer-1.5-3fc24dda`.
- Not included: #59602 (tool parameter names containing `& < > " '` come back
  XML-escaped). Pure Python; carry it as a patch if a tool schema needs it.

## Everything else: `sglang-1215`'s pins, unchanged

Compared with `2e64d25d` (the `sglang-1215` runtime), this tree changes no runtime
dependency: `python/pyproject.toml` differs only in the optional `foundry` extra
(`foundry-core>=0.1.0`, CUDA-graph persistence, not used); torch is still
`2.15.0` (+cu134); sglang-kernel is still `0.4.12` and its CUDA sources are
unchanged (only CPU/MUSA/SAIL kernels moved). So install
`.arcwright/runtime/sglang-1215.pins.txt` (on `build/sglang-wheel-sglang-1215`)
exactly as for `sglang-1215`, then this branch's wheel. Its radix-tree extension
links that venv's torch `2.15.0+cu134`.
