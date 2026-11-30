# INT8 prefill experts (feat/ik2-prefill-int8) - state and results

## What is here
- src/ik2/ik2_prefill_i8.cu: quant_rows_i8, experts_i8_gu (SwiGLU and the int8 of h fused in), experts_i8_down.
  mma.sync m16n8k32 s8; 512 threads (16 warps of 32x32); tiles of 128 weight rows x 128 tokens x k128; cp.async for the
  tokens; a register prefetch and in-kernel decode for the weights (no FP16 staging). Group sums are biased by M in the
  MMA accumulator, so there are two FMA an element. NVFP4 is requantized per KG group (64 by default,
  IK2_PREFILL_I8_KG=32); Q8_0 is exact at KG 32.
- ik2_main.cu run_prefill_moe: IK2_PREFILL_I8=1, used when resident, one GPU, no misses, and
  T >= IK2_PREFILL_I8_MIN (64). Off by default; off is bit-identical to production (logprobs over 8192 positions).
- IK2_LOOP_TF32=1: the message gates' SGEMMs on TF32 (not recommended: KL 1.2e-3 for < 1% speed).
- IK2_PROMPT_LP=FILE: the prompt positions' log-probabilities (F32 [T][V]).
- tests/ik2_prefill_i8_test.cu: exact cases plus random and real blocks (I8_NO_BENCH=1 on the 3060 Ti, I8_BENCH_ONLY=1).
  The real expert blobs are in ~/ml/i8-work/expert_{nvfp4,q8}.bin.

## Results (3090, --chunk 4096 --max-context 245760 --draft, IK2_KV=fp8 IK2_DRAFT_CTX=65536, drafter in, 0 misses)
| prompt | production | off   | IK2_PREFILL_I8=1 | + IK2_LOOP_TF32 |
|--------|-----------:|------:|-----------------:|----------------:|
| 8K     | 3558       | 3555  | 4456 (+25%)      | 4479            |
| 64K    | 3155       | 3138  | 3716 (+18%)      | 3745            |
| 160K   | 2462       | 2459  | 2794 (+14%)      | 2809            |
Decode after an 8K prompt: 137 tok/s off, 145 on (decode does not take the new path).
nsys 64K GPU kernel time 20.48 s -> 17.39 s: FP16 GEMM + decode 8.77 -> 1.77 s (dense only), INT8 experts 5.28 s,
route/pack/combine 2.88 -> 1.34 s, attention 5.2-5.4 s unchanged.
Accuracy, natural 8K prompt (repo docs): final kernel KL mean 7.3e-3 (median 1.8e-3, p99 6.4e-2), top-1 97.1%,
ppl 3.9360 -> 3.9506; before the bias change, KL 6.9e-3 and ppl 3.9377; KG32 about the same.
Kernels: gate/up ~80 TOPS, down ~85 TOPS (int8 peak 284): latency- and issue-bound (ALU decode, MIO, barriers).
