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

## Kernel optimization (35f8ed56): warp specialization

- 4 producer warps (cp.async token rows, NVFP4/Q8_0 decode to an int8 smem ring, 4 stages of K=64) + 8 consumer warps
  (ldmatrix + mma + scaling), named FULL/EMPTY barriers. 384 threads, 168 regs, no spills anywhere.
- Kernel bench (layer visit, chunk 4096): NVFP4 KG64 gate/up 4.17 -> 3.46 ms (83 -> 100 TOPS), down 2.04 -> 1.68 ms
  (85 -> 103 TOPS). KG32: 76/78 -> 78/80 TOPS.
- ncu: still about 36% tensor pipe. Producer-bound: about 580 instructions per producer warp per stage, and one producer
  warp per scheduler runs that as a serial chain (about 2.8k clk per stage vs about 1k of MMA).
- Tried and dropped:
  - Loads two stages ahead: gate/up 3.9 ms, slower.
  - 8 producer warps (2 threads a row, 512 threads, 128-reg cap): 80/87 TOPS, worse.
- e2e I8 tok/s, before (prod 91bcc71a) -> after:
  - 8K: 4428 -> 4639
  - 64K: 3734 -> 3841
  - 160K: 2813 -> 2877
  - KG32 after: 4345 / 3615 / 2752
- nat8k vs off:
  - after: KL 6.91e-3, top-1 97.11%, ppl 3.9377
  - before: KL 7.32e-3, top-1 97.12%, ppl 3.9506
  - after KG32: KL 7.02e-3, top-1 97.17%, ppl 3.9418
- Next lever, not done: cut decode instructions per value, or amortize decode over more tokens a block (BT 256 needs
  more accumulator registers than sm_86 gives at this tile).

## Prefill attention (feat/ik2-prefill-attn, 924e8a25): GQA-shared FP8 flash kernel

- Where the time went (IK2_PROF phases, 3090, heretic Q4 config, I8 on):
  - 64K: global layers' attention core 4.37 s vs sliding 1.65 s.
  - 160K: global 25.7 s vs sliding 4.1 s.
  - The global layers (8 visits) dominate. The FP8 flash kernel ran at about 54 TFLOPS useful, with 1 block (4 warps) per
    SM: 88 KB of shared memory, and each of a group's 3 heads loaded and converted the same K/V tile.
- IK2_ATTN_GQA:
  - What it does: one block per K/V head handles its 3 query heads x 64 queries (12 warps, 90 KB). The FP8 tile is
    converted to FP16 once per group, and the next tile's bytes wait in registers.
  - It keeps attn_flash's blocks, splits and order of sums, so the output is bit-identical (nat8k logprobs = production).
  - Global layers at 32K: 3.89 -> 3.00 ms (54 -> 69 TFLOPS).
  - Modes: 2 = all layers, 1 = global layers only.
- e2e tok/s, production -> IK2_ATTN_GQA=2:
  - 8K: 4616 -> 4664
  - 64K: 3910 -> 4100
  - 160K: 2895 -> 3186
  - Decode 230 -> 232.
- Attention core after: 64K global 3.47 s / sliding 1.63 s; 160K global 20.1 s / sliding 4.0 s.
- Tried and left off:
  - IK2_ATTN_PVH (P V with FP16 accumulation): +15% on the 3060 Ti, -5..10% on the 3090.
  - A 48-query, 9-warp GQA variant: not bit-identical. Any non-identical change gives about 3e-3 KL on nat8k even with
    I8 off, since tiny differences flip near-tie expert routing.
- Next lever, not done: the relative-bias table, a cuBLAS GEMM plus a 50 MB table per 512 queries (about 0.07 ms per
  launch on the 3090), and the split combine. Together about 0.9 s at 64K. Removing them needs the bias computed in the
  kernel, which changes the numbers.
