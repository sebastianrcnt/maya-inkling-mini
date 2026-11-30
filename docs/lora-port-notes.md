# LoRA port onto local/main (feat/ik2-lora)

The six commits of `feat/ik2-lora-backward` (training path, e2e test, maya-ik2-train, inference adapters, docs, tests)
were cherry-picked onto local/main 91a132c3. The plain `maya-ik2` build (no `-DIK2_TRAIN=ON`) is the production
binary plus the adapter hooks, which are inactive with no adapter selected.

## Conflicts

- CMakeLists.txt: local/main's `MAYA_BUILD_TESTS` kept; the `IK2_TRAIN` block (off by default) added under
  `MAYA_ENABLE_CUDA`; maya-ik2-train copies maya-ik2's sources, definitions, libraries and include directories.
- ik2_main.cu, maya-ik2-train: local/main's includes kept; the old multi-slot server block dropped (local/main serves
  through the RAM session cache), only the train hook kept.
- ik2_main.cu, adapters (13 hunks): `g_parallel` is `g_par` here, and `g_par` / `g_two` are declared after the
  include, so `lora_unsupported()` is defined before it. DONE has 10 fields here; the adapter error reply follows that.
  The adapter set's signature goes into the session cache's prefix keys (no IK2_SLOT_DIR on local/main).
- With an adapter selected, a request takes the plain path: no CUDA graphs (fast_token), no big prefill passes, no
  speculative decoding (DSpark or lookup). Requests without adapters are unchanged.
- Bridge: `tier_active` does not exist here; training needs every expert resident (`g_fast && !g_off`).

## Verification (3090 by UUID, production stopped)

- test_lora_infer.py against `~/ml/maya-ik2/build/maya-ik2`: 24/24. Without an adapter, greedy tokens, the logits of
  every decoded token, prompt logprobs and --serve output are bitwise identical, including with production settings
  (fp8 KV, --chunk 4096, the DSpark drafter). B = 0 matches the base, the trained adapter's NLL matches the Trainer,
  stacking is exact, prefix keys separate adapter sets, and PEFT import is exact.
- HTTP (test port 8199): load, select, scale, stack, unload: 16/16.
- test_ops 121/121 and test_e2e 28/28 (both kernels), test_pack 3/3; serve tests: only test_responses_schema fails,
  and it fails the same way on local/main.
- T=4096 step (CLI, rank 16): 21.7 s (fwd 6.9, head 0.85, bwd 14.1), 3.56 GiB VRAM.

## After the port (same branch)

- Packed sequences (`Trainer::set_segments`).
- Training primitives in the serving engine (Tinker-style): `/v1/train/create`, `/v1/train/<name>/{forward_backward,
  forward, optim_step, sampler, save_for_inference, save_state, load_state, delete}`;
  `tools/ik2_train_client.py`, `tools/ik2_train_sft_toy.py`.
- Tensor-core quantized GEMM for training (`IK2_TRAIN_GEMM=tc` by default; `simt` is the reference, `bf16` the
  fastest).
