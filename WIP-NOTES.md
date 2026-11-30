# WIP: INT8 prefill experts (feat/ik2-prefill-int8)

## State (17:40)
- src/ik2/ik2_prefill_i8.cu: quant_rows_i8, experts_i8_gu (SwiGLU and int8 h fused), experts_i8_down; mma m16n8k32
  s8; 512 threads (16 warps of 32x32), tiles of 128 weight rows x 128 tokens x k128; cp.async for the tokens, a register
  prefetch plus in-kernel decode for the weights. Group sums are biased by M in the MMA accumulator (two FMA an
  element). NVFP4 is requantized per KG group (64 by default; IK2_PREFILL_I8_KG=32); Q8_0 is exact at KG 32.
- ik2_main.cu run_prefill_moe: IK2_PREFILL_I8=1 (resident, d<0, !g_off, n_miss==0, T >= IK2_PREFILL_I8_MIN=64).
  Scratch lives in X.lg and X.gu32; I8Moe holds the tiles and expert pointers.
- IK2_LOOP_TF32=1: the message gates' four SGEMMs on TF32 tensor cores.
- IK2_PROMPT_LP=FILE: every prompt position's log-probabilities (F32 [T][V]).
- tests/ik2_prefill_i8_test.cu: exact cases and random/real cases; I8_NO_BENCH=1 on the 3060 Ti (gpu-test.sh);
  I8_BENCH_ONLY=1 for ncu. The real expert blobs are in ~/ml/i8-work/expert_{nvfp4,q8}.bin.

## Measured
- Switch off == production binary: logprobs bit-identical over 8192 positions.
- Natural 8K prompt (nat8k.txt, repo docs), off vs on KG64: ppl 3.9360 -> 3.9377; KL mean 6.9e-3, median 1.7e-3,
  p99 6.0e-2; top-1 97.1%. KG32 is about the same.
- 8K tok/s: off 3545, on 4291 (512-thread version, before the bias trick).
- Kernels (3090, ncu): gate/up 77 TOPS, down 85 TOPS. Latency- and issue-bound (math pipe / MIO / barrier).

## Next
- Windows 4/5 queued (~/ml/i8-work/w4.sh, w5.sh): 8K/64K/160K speeds, TF32, decode, nsys, ncu.
- Then the report.
