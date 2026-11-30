# WIP: INT8 prefill experts (feat/ik2-prefill-int8)

## Done
- Worktree ~/ml/maya-ik2-int8, branch feat/ik2-prefill-int8; first commit 91a132c3 "gsq: production state" (= prod local/main).
- build/ configured in docker maya-ik2-env:cuda12.8 (Release, sm_86, Ninja); CMakeCache options identical to prod.
  Baseline build of maya-ik2 done (switch off = prod).
- Expert formats (heretic-attn-UD-Q4_K_XL): layers 0-19 NVFP4, gate_up [2F=2304 rows][C=2304] + down [C][F=1152];
  layers 20-23 Q8_0. 48 visits: 44 NVFP4, 4 Q8_0. Slot layout: [gate F rows][up F rows][down C rows], raw GGUF blocks
  (NVFP4 36 B per 64 values, Q8_0 34 B per 32).
- src/ik2/ik2_prefill_i8.cu (NOT in CMake yet, NOT compiled or tested): quant_rows_i8, experts_i8_gu (SwiGLU and h int8
  quantization fused), experts_i8_down. mma m16n8k32 s8; tiles of 128 rows x 128 tokens x k128; cp.async plus a register
  prefetch; NVFP4 requantized per KG group (KG 64 by default, IK2_PREFILL_I8_KG=32); Q8_0 exact at KG 32.

## Next
1. Add the file to add_library(ik2_kernels ...) in CMakeLists.txt; declare experts_i8_available/_group, quant_rows_i8,
   experts_i8_gu and experts_i8_down in ik2_kernels.cuh.
2. Hook it into run_prefill_moe (ik2_main.cu, beside the IK2_BATCH_PREFILL block) behind IK2_PREFILL_I8=1, when d<0,
   !g_off, n_miss==0 and T>=64. Scratch: xq/xs/hq/hs in X.lg, y32 in X.gu32. Tiles are int4 {e,row0,n<=128,0}, with eptr
   in small device buffers and pinned host copies by layer parity. Wait on the pf events as the batch path does, then
   k::moe_rows_combine(y32, X.inv, X.wtr, T, K, C, X.tmp).
3. tests/ik2_prefill_i8_test.cu: an exact case (equal sub-block scales) and random blocks against an fp64 reference.
4. End to end: add an env that writes the prompt's logprobs (like --dump's logprobs.f32, without the per-layer dumps).
   Run tok8k with the switch off and on; compare top-1 and KL.
5. Bench through gpu-window.sh: tok8k/64k/160k, --chunk 4096 --max-context 245760 --draft, IK2_KV=fp8
   IK2_DRAFT_CTX=65536; then nsys.
6. Move the FP32 sgemm (ampere_sgemm, 4.9%) onto tensor cores (not located yet).

## Notes
- Production moved to ~/ml/maya-ik2 (container maya-ik2). Models: ~/ml/maya-ik2/models. Prod binary:
  ~/ml/maya-ik2/build/maya-ik2. ~/ml/maya-ik2-gsq is going away. Never edit any of these.
- Docker GPU runs: pin --gpus device=GPU-92807059-a94b-5ed5-ad34-ad2eed0b9b46 (the 3090), and only inside
  ~/ml/gpu-window.sh.
- Bench mount: -v ~/ml/maya-ik2/models:/w/models:ro over the empty models/ dir. The ik2/ dir is empty (the CLI does not
  need the tokenizer).
- Baseline numbers (from the parent): 3,500 tok/s at 8K, 3,190 at 64K, 2,480 at 160K. I have opened no GPU windows yet.
