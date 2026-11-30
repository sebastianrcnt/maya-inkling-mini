# LoRA SFT on maya-ik2: the backward pass of Inkling 2 Mini

The goal is a TMEM-style online SFT on one RTX 3090: a few gradient steps over a few thousand tokens of
question/answer pairs. The base weights stay frozen in the 4-bit and 8-bit blocks the engine already holds
(NVFP4 / Q8_0). Only the LoRA adapters train. The trained adapters then run on the inference path (see
docs/SETTINGS.md, "LoRA adapters").

Code:
- `src/ik2/train/`: the training path, built only with `-DIK2_TRAIN=ON`.
  - `ik2_train.cuh` and `ik2_train_kernels.cu`: the ops.
  - `ik2_train_model.cuh` and `ik2_train_model.cu`: the Trainer.
  - `ik2_train_bridge.inc`: the engine's loaded model as training views, plus the `--train-steps` CLI of
    `maya-ik2-train`.
- `src/ik2/ik2_lora.inc`: adapters at inference time.
- `tests/ik2_train/`: the tests.
  - `test_ops.py` and `test_e2e.py`: per-op and end-to-end gradient checks, on small shapes.
  - `test_lora_infer.py`: the real model.

## Build and runtime switch

`-DIK2_TRAIN=ON` adds three targets:
- `ik2_train`: a static library.
- `ik2_train_capi`: a shared library holding the C ABI the Python tests load. It is linked against the static CUDA
  runtime and cuBLAS, so it loads outside the build image.
- `maya-ik2-train`: `ik2_main.cu` compiled with `IK2_TRAIN` defined.

`maya-ik2` itself does not link the training code and compiles to the same code with the option on or off. The
inference adapters (`ik2_lora.inc`) are in every build. They do nothing unless a request selects an adapter, as
described under "Adapters at inference".

## Architecture covered (Inkling 2 Mini as the engine runs it)

The model has:
- 24 layers in blocks of 6.
- Full (global) attention at layers 5, 11, 17 and 23, and sliding-window attention (window 1024) elsewhere.
- GQA with 24 query heads and 8 KV heads of 128.
- A looped core of layers 6..17, run 3 times, for 48 visits in all. Its loop message gates have rank 64.
- Attention residuals: a softmax over the RMS-normed block states, with 3 queries (q, k, v) on full layers.
- MoE with 128 experts, top-8. The router is a sigmoid with a selection bias, the weights are renormalized ×8, and
  the SwiGLU is softcapped (gate cap 4, up cap 25).
- Folded short convs, with dynamic taps on full layers.
- L2 clips on q, k and r, RMS on v, and log-scaled τ on full layers.
- A relative position bias (d_rel 16, extent 1024), sinks, and a sigmoid output gate.
- The head: an attention residual, out_norm, 201K rows (200058 used), and a softcap of 30.

Every one of these is on the gradient path. The training forward follows `ref/inkling2.py` (the fp64 spec) op for
op, in F32. It intentionally does not reproduce the engine's FP16 GEMM inputs: gradients are held to fp64.

## The gradient path

All the trainable parameters are LoRA. No base weight gets a gradient, but dX flows through every op:

| op | backward |
| --- | --- |
| RMSNorm (with and without weight) | `dx = (w·dy − y·mean(y·w·dy)) / rms` |
| L2 clip (q with scale and τ, k, r) | `dx` through the norm where clipped; identity scale where not |
| short conv (static, dynamic taps) | `dx` (transposed taps); `ddyn` for the dynamic taps → into `dX` via `wkdyn` / `wvdyn` |
| attention residual (n states, 1 or 3 queries) | softmax backward over states; gradients **accumulated** into each state |
| loop message gate `(1−tanh gF)x + tanh(gG)m`, `g = D[rms x; rms m]` | `dx`, `dm` (through both RMS) |
| attention (rel. bias, sink, window, GQA) | `dq`, `dk`, `dv`, `dr` (relative bias), `dsink`; recomputed per query chunk |
| sigmoid output gate | `do`, `dgate` |
| projections q/k/v/r/gate/sink/o, router, dyn taps | `dX = dY · W` through the **quantized** weights (below) |
| router | frozen picks; `dlogits` through the normalized sigmoid weights (×8) |
| experts gate_up / down | grouped dequant-on-the-fly GEMMs; `dw = <dh_u, h>` for the combine weights |
| combine | `dslot = w · dout`; `dw` per slot to the router |
| residual adds, block boundaries | sums / copies on the stream nodes |
| head + CE | chunked logsumexp over rows × vocabulary; `dx` only for rows that have targets |

### Routing

The router's top-8 picks are a discrete function, so they are frozen: no gradient through the selection. The
gradient does flow through the eight normalized weights, `w_i = 8·s_i / Σ_j s_j` with `s = σ(logit)`, to the logits
and so to x (via the FP16 router weight). The selection bias `probs_b` only shifts the picks.

The backward recomputes each visit's forward. Recomputed picks can differ from the first forward's only when two
candidates are within floating-point noise of a tie. The Trainer counts such differences (`picks recomputed
differently`, which is 0 in every test) and recomputes the routing within the visit, so forward and backward use the
same picks.

### Dequant-on-the-fly GEMMs (frozen 4-bit and 8-bit weights)

`qgemm(W, trans, A)` computes `C = A·Wᵀ` (forward) or `C = A·W` (dX). It reads the engine's blocks as they are:
- NVFP4: 64 values in 36 bytes, with 4 ue4m3 scales and 2 nibbles a byte.
- GGUF Q8_0 blocks.
- The engine's planar Q8_0: int8 values with FP16 scales.
- FP16, BF16 and F32.

Each tile decodes its 64×32 weight panel into shared memory, as F32, and accumulates in F32. The transposed product
uses the same tile with the roles of N and K swapped, so no transposed copy of a weight is ever made.

`qgemm_grouped` runs the experts over slots sorted by expert: a counting sort on the host, tiles of up to 64 slots
from one expert, and chunks of `slot_chunk` slots. The per-expert scales (NVFP4's `sg`/`su`/`sd`) apply per slot.

## Where LoRA goes, and why

The sites are q, k and v (on the normed inputs, before the short convs), o (on the gated attention output), and ffn: a
rank-r branch beside the MoE on the FFN's normed input, added to the MoE output before its conv. Each adds
`y += (α/r) · B (A x)`. A looped layer has one adapter, used on all three passes, as the weights are shared.

Rationale:
- **Attention q, k, v, o** is where LoRA is standard. These are the cheapest sites (dense, 2304 wide) and carry
  most of the gain in SFT ablations.
- **No LoRA on the 128 experts**: 128×3 adapters a layer would be mostly untrained in a few steps (each expert sees
  1/16 of the tokens), and routed adapters would have to follow the frozen routing.
  - The dense **FFN-parallel branch** gives the FFN capacity that every token uses, at the cost of one adapter.
  - It is not routed, so a recomputed pick never changes it.
- **TMEM (arXiv 2606.04536)**: A is fixed and only B trains. This halves the optimizer state. With B initialized to
  0, the adapter starts as the identity and the first steps are a linear problem in B.
  - TMEM takes A from the base weight's top singular vectors. The Trainer's default A is N(0, 1/in), held fixed,
    with B = 0.
  - Any A can be written into `Trainer::params()` before the first step (the SVD of a dequantized weight is a
    host-side job, listed under remaining work).
  - `LoraCfg::train_A` trains A too. It is tested as well.

The optimizer is AdamW over one flat parameter buffer, with a mask that freezes A. The gradient is clipped to a
global norm before the step.

## Saved versus recomputed (checkpointing a layer visit)

A sequence runs visit by visit (48 visits). Activations are checkpointed only at the stream nodes:
- node 0 is the normed embedding;
- node v+1 is visit v's output.

The loop needs care:
- The attention residuals read the block states of earlier blocks.
- A looped pass resets the stream and the blocks to the loop's entry. Its message bank is the previous pass's block
  states plus its last h.

So the Trainer builds the dependency graph of nodes once (which nodes each visit reads, as blocks, bank or last),
mirroring the engine's loop.

- **Forward:** each visit runs and stores its output node. Nothing inside a visit is kept.
- **Backward:** visits run in reverse.
  1. Each visit fetches its input nodes and recomputes its own forward, keeping that visit's intermediates in
     the per-visit work buffers.
  2. It backpropagates into the visit's LoRA gradients and into the gradient accumulators of every node it read.
  3. An accumulator is allocated when first touched and freed after its producer's backward.
  - The recompute skips the expert GEMMs. The backward needs only their inputs and the saved slot weights: the
    MoE's conv backward does not need its input.

Checkpoints sit either in VRAM, or in pinned host memory with a VRAM pool (`ckpt_host`, `ckpt_pool` = 12 by default).
In host mode, fetches are LRU with no eviction of a node in use.

## Memory budget (T = 4096, Inkling 2 Mini, F32)

One TC is T·C floats, 37.7 MB at T = 4096.

| item | size |
| --- | --- |
| per-visit work (activations of one visit, their gradients, head chunk) | ~66 TC ≈ 2.5 GB |
| node gradient accumulators (live at once, a few) | ~4 TC ≈ 0.15 GB |
| MoE slot chunk (`slot_chunk` 8192: gate_up, h, y and their grads) | ~0.3 GB |
| attention scratch (query chunk 256 × 24 heads × 4096 keys, probs + dlogits) | ~0.3 GB |
| checkpoints: 49 nodes in VRAM / host + pool of 12 | 1.85 GB / 0.45 GB |
| head chunk (512 rows × 8192 vocabulary) | 16 MB |
| LoRA rank 16 on all sites, 24 layers: params + grads + 2 Adam moments | 4 × 8.5M × 4 B ≈ 0.14 GB |
| **total** | **≈ 3.4 GB (host checkpoints) / 4.8 GB (VRAM)** |

Everything scales linearly with T, so T = 2048 needs about 1.7 GB.

The model's resident weights take about 17.6 GB. Serving at 262K context adds the FP8 global KV (about 4.3 GB) and
the sliding windows. A 3090 cannot hold both at once. Hence lending:

- **KV lending during training (as VLEND does for the vision encoder):** while a training job runs, the engine
  serves nothing, so its KV region is free. The Trainer's work buffers can be carved from it (the 4.3 GB of global
  KV pages covers the 3.4 GB budget at T = 4096) and handed back when the steps end. The engine's prefix state is
  dropped, as on a VLEND.
  - Today `maya-ik2-train` is a separate process started with a small `--ctx`, so the KV is never allocated. That is
    lending at process granularity.
  - Lending inside the serving process (a TRAIN line between requests that borrows the KV pages, like
    VLEND/VRECLAIM) is designed but not implemented.

## Time

The quantized GEMMs are SIMT FP32: correct for every format, but not tensor-core fast. Estimated at T = 4096 on a
3090, one step costs about 15 s. That is roughly 3× the forward FLOPs: a forward, a recomputed forward, and a
backward with two GEMMs a weight. The 48 visits × (dense + 8 of 128 experts a token) dominate.

`IK2_TRAIN_TF32=1` lets cuBLAS use TF32 for the attention products (off by default: the tests hold gradients to fp64).
The measured real-model numbers are in the run report: the `train step N: ... fwd / head / bwd s` lines.

## Adapters at inference

`ik2_lora.inc`. See docs/SETTINGS.md, "LoRA adapters", for the API.

- **Hooks:** q, k and v before the convs, o after its projection, and the FFN branch (its down product right after
  the FFN norm, its up product onto the MoE output). All are behind the host-side `g_lora_on`.
- **Request path:** a request with adapters takes the plain forward. There are no token CUDA graphs, no speculative
  or suffix decoding, and no big prefill passes. A request without adapters launches exactly what it did before.
- **Stacking:** several adapters with scales are stacked into one low-rank pair per site (A rows stacked, B columns
  scaled), which is their sum exactly.
- **Prefix keying:** the set's signature (adapter file hashes and scales) is mixed into every position's signature.
  The held state, its snapshots and the RAM session cache (`IK2_SESSION_CACHE_GB`) are therefore keyed by adapter set.

## Tests

- `tests/ik2_train/test_ops.py`: every op's forward and backward on small shapes against fp64 torch (81 checks).
- `tests/ik2_train/test_e2e.py`: a 6-layer looped Inkling-shaped model with all formats against fp64 autograd
  (28 checks).
  - The loss, final hidden, dB and dA all match.
  - With host checkpoints too.
  - 8 AdamW steps follow fp64 and the loss falls at every step.
- `serve/test_lora_adapters.py`: the server's adapter API, offline.
- `tests/ik2_train/test_lora_infer.py`: the real model (needs the GPU to itself).
  - The no-adapter path is bit for bit equal to the production build (local/main), with its settings too.
  - B = 0 is bit for bit equal to base.
  - A trained adapter matches the Trainer's loss.
  - Stacked adapters equal their sum.
  - The prefix cache is keyed by adapter set.
  - PEFT safetensors match the native format.

## Open points

- SVD initialization of A (TMEM's): not implemented. A is random and fixed, and can be overwritten through `params()`.
- KV lending inside the serving process (a TRAIN line): designed above, not implemented.
- Tensor-core quantized GEMMs for the training path (the SIMT kernels are the correctness baseline).
- Adapters at inference: one GPU and `--parallel 1` only. They are slower than the base path (no graphs and no
  drafter).
- PEFT: q, k, v and o only. It assumes the GGUF's q/k row order equals HF's (Inkling has no RoPE permutation).
