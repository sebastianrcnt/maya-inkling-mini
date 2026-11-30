# Inkling 2 Mini on one RTX 3090: the guide

`maya-ik2` runs [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) with every weight in the VRAM of one 24 GB card, on top of **Project Maya v1.1.84**. This page covers how to build and run it (both [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) quants with runtime refusal ablation and Unsloth's `UD-Q4_K_XL`), what speed to expect, and how the kernels work. The engine's full design notes are in [INKLING2.md](INKLING2.md) (section 8 is Mini).

## Quick start

You need Linux or Windows (MSVC), an NVIDIA GPU (`sm_80` or newer; 24 GB for all experts in VRAM, or 8–16 GB with offload) with CUDA 12.8+ / 13.x and `nvcc` on the `PATH`, or an AMD GPU with ROCm/HIP, CMake 3.24 or newer, Ninja, and Python 3.10 or newer. GSQ-RCO models take 9.0–11.4 GB on disk (16–17 GB VRAM at 262K context with DSpark); `UD-Q4_K_XL` takes 17.6 GB on disk (23.6 GiB VRAM at 344K context).

### 1. Build the engine

```bash
git clone https://github.com/alesha-pro/maya-inkling-mini && cd maya-inkling-mini
pip install numpy jinja2 regex pyyaml tqdm requests pillow psutil "jsonschema>=4.18,<5" huggingface_hub
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DMAYA_BUILD_TESTS=OFF
cmake --build build -j 24 --target maya-ik2
```

CMake downloads the pinned llama.cpp commit into `third_party/llama.cpp` on its own. Set `-DCMAKE_CUDA_ARCHITECTURES` to your GPU (`86` for RTX 3090, `89` for RTX 4090, `120` for RTX 5090 / 5070). If the system has more than one CUDA, point CMake at the right one: `-DCUDAToolkit_ROOT=/usr/local/cuda-12.8 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc`.

On **Windows (MSVC + CUDA 13.x)**, run the same CMake command from a Developer Command Prompt (pass `-DMAYA_NATIVE_EXPERTS=OFF -DMAYA_BUILD_TESTS=OFF` if you only want `maya-ik2`).

On **AMD GPUs (ROCm / HIP)**, configure with `-DMAYA_ENABLE_HIP=ON -DMAYA_PREFILL_MMQ=ON` and your target (e.g. `gfx1201` on RX 9070 XT):

```bash
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMAYA_ENABLE_HIP=ON -DMAYA_PREFILL_MMQ=ON \
  -DAMDGPU_TARGETS=gfx1201 -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake --build build-hip -j 24 --target maya-ik2
```

### 2. Build the image encoder (optional)

Images go through `maya-vision`, a small program built on llama.cpp's `mtmd` library using the `third_party/llama.cpp` checkout fetched by CMake (or `llama.cpp` `b12590`+).

```bash
cmake -S tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=third_party/llama.cpp
cmake --build build-vision -j 24 --target maya-vision
```

This build runs the encoder on the CPU. For the GPU add `-DMAYA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86` and use `"gpu": true` (like `ik2-mini-gpu-vision.json`): the encoder then holds ~1.3 GiB of VRAM.

**A second GPU for pictures.** With `"resident_device": "<GPU UUID>"` in the config's `"vision"` entry (for example `deploy/ik2-mini-heretic-q4-vision3060.json`), the encoder runs for good on that other card, loaded and warmed once, and the server reads the pictures there outside its request queue: the model's card lends nothing (no VLEND / VRECLAIM) and keeps its memory as it is. The config's on-demand encoder (`kv_lend`) stays as the fallback: it reads the pictures while the resident one is starting, down, or failing during a request (the request is read again through it), and a keeper thread restarts the resident one (15 s back-off, doubling up to 10 min). The card must be visible to the server (in Docker: `count: all` with `CUDA_VISIBLE_DEVICES` set to the model card's UUID, see `deploy/compose.vision3060.yaml`). A card that is not listed is not tried (it is looked for again every 5 min), and a worker that took no memory on its card is refused, because without a GPU it would run on the CPU. `resident_timeout_s` (30) bounds an encode, and `resident_health_s` (30) is how often an idle worker reads a 64 x 64 probe picture. `/health` and `/status` show `vision_resident` (state, error, counts); `MAYA_VISION_RESIDENT=0` turns it off.

Measured with an RTX 3060 Ti on a PCIe Gen2 x1 riser beside the RTX 3090: encoding a picture takes 10-920 ms (25-2,028 image tokens) against ~960-1,380 ms through VLEND, and time to first token is 0.16-1.48 s against 1.07-1.94 s. The 3090's memory does not change during pictures (VLEND frees and refills 1.5 GB). The embeddings are not bit-identical to the 3090's: ggml's flash attention splits its work by the card's SM count (38 vs 82), so the sums are taken in another order. The relative L2 difference is 0.01-2.4% (cosine >= 0.9997), smaller than flash attention's own difference from full-precision attention on one card (0.6-4%). Greedy answers on the synthetic test pictures are the same (`tools/vision/synth_images.py`, `tools/vision/resident_bench.py`).

### 3. Get the weights and the tokenizer

**GSQ-RCO Uncensored pack (recommended: 9.0–11.4 GB, runtime `--ablate`, `dspark-Inkling-2-Mini-Q8_0.gguf`):**

```bash
hf download alesha-pro/Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF \
  Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  refusal-directions/Inkling-2-Mini-GSQ-RCO-IQ3_S-refusal-direction.gguf \
  dspark-Inkling-2-Mini-Q8_0.gguf \
  mmproj-Inkling-2-Mini-BF16.gguf \
  --local-dir models
python tools/strata_tokenizer.py --gguf models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf --out ik2 \
  --chat-template tools/ik2/chat_template.jinja --check
```

Replace `IQ3_S` with `IQ3_XXS`, `Q2_K_XL`, or `IQ2_S` for the smaller quants. Both `dspark-Inkling-2-Mini-Q8_0.gguf` (0.4 GB, Q8_0 GGUF) and `mtp.safetensors` (0.6 GB, BF16) are supported as drafters.

**Unsloth `UD-Q4_K_XL` (17.6 GB):**

```bash
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf mmproj-BF16.gguf --local-dir models
hf download thinkingmachines/Inkling-2-Mini mtp.safetensors --local-dir models
python tools/strata_tokenizer.py --gguf models/Inkling-2-Mini-UD-Q4_K_XL.gguf --out ik2 \
  --chat-template tools/ik2/chat_template.jinja --check
```

`UD-Q8_K_XL` keeps the experts of the last 4 layers in BF16, which the engine doesn't load.

### 4. Run

```bash
python serve/server.py --engine maya --config docs/inkling2-mini/ik2-mini-gsq-iq3s-uncensored.json --host 127.0.0.1 --port 18000
```

(Or `--config docs/inkling2-mini/ik2-mini.json` for `UD-Q4_K_XL`.) The paths in the config are relative to the checkout, so start the server from there.

```bash
curl -s http://127.0.0.1:18000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "inkling-2-mini", "max_tokens": 300, "reasoning_effort": "none",
  "messages": [{"role": "user", "content": "Write a haiku about a lighthouse."}]}'
```

The server speaks the OpenAI chat and responses APIs and the Anthropic messages API, with streaming, tool calls and images (`image_url` with a URL or base64 data). `"reasoning_effort": "none"` makes the answer start at once; without it the model thinks first (default `high`, 0.9), and the thinking counts against `max_tokens`. To pick the card, set `CUDA_VISIBLE_DEVICES`.

## Configs

All 9 configs are in [`docs/inkling2-mini/`](inkling2-mini/). For details on the 8 GB card setup, see [An 8 GB card](#an-8-gb-card).

| Config | Weights | Context | Drafter | Ablation | Vision | VRAM / Headroom (24 GB) |
|---|---|---:|---|---|---|---|
| `ik2-mini-gsq-iq3s-uncensored.json` | GSQ-RCO `IQ3_S` | 262,144 | DSpark Q8_0 | on (`--ablate`) | CPU | ~17.3 GiB (~6.7 GiB free) |
| `ik2-mini-gsq-iq3xxs-uncensored.json` | GSQ-RCO `IQ3_XXS` | 262,144 | DSpark Q8_0 | on (`--ablate`) | CPU | ~16.5 GiB (~7.5 GiB free) |
| `ik2-mini-gsq-q2kxl-uncensored.json` | GSQ-RCO `Q2_K_XL` | 262,144 | DSpark Q8_0 | on (`--ablate`) | CPU | ~15.9 GiB (~8.1 GiB free) |
| `ik2-mini-gsq-iq2s-uncensored.json` | GSQ-RCO `IQ2_S` | 262,144 | DSpark Q8_0 | on (`--ablate`) | CPU | ~15.1 GiB (~8.9 GiB free) |
| `ik2-mini.json` | `UD-Q4_K_XL` | 262,144 | `mtp.safetensors` | off | CPU | 23.8 GiB |
| `ik2-mini-long.json` | `UD-Q4_K_XL` | 344,064 | no | off | CPU | 23.3 GiB at start, 23.6 at 340K |
| `ik2-mini-text.json` | `UD-Q4_K_XL` | 344,064 | no | off | none | 23.3–23.6 GiB |
| `ik2-mini-gpu-vision.json` | `UD-Q4_K_XL` | 262,144 | no | off | GPU (1.3 GiB) | 23.7 GiB |
| `ik2-mini-8gb.json` | `UD-Q4_K_XL` | 16,384 | no | off | none | ~7 GiB (experts in host RAM) |

**Check that every expert stays in VRAM.** A start with every expert in VRAM prints `resident: every expert in VRAM` in the engine's log and `INFO ... resident=1`. If another program holds VRAM and `UD-Q4_K_XL` doesn't fit, the server prints a `NOTE` with the largest `--max-context` that keeps every expert resident (otherwise experts stay in host RAM and decode runs slower). On GSQ-RCO at 262K + DSpark, FP8 KV uses 4.23 GiB and the drafter uses 1.68 GiB, leaving 6.7–8.9 GiB free beside all 3,072 experts.

Key settings in `env` and `args`:

| Setting | What it does |
|---|---|
| `IK2_KV=fp8` | The KV cache in FP8 (E4M3): 16 KB/token across the 8 full-attention visits instead of 32 KB. |
| `IK2_REPACK_DENSE` | Default auto-on when VRAM fits: repacks non-Q8 dense projections (`attn q/k/v/r/gate/o`, BF16 `attn_rel`, Q5_K/IQ4_XS `output`) into planar `Q8_0` at load and fuses `wqkvrg`/`wqrg`. `0` keeps raw GGUF blocks (`0.000000` KLD vs scalar reference). |
| `IK2_EXPERT_MMA` | Default `1`: tensor-core `mma16816` expert kernels for NVFP4 and all 7 GSQ-RCO IQ `gate_up` + `IQ4_NL`/`Q2_0` `down` types. `0` falls back to scalar kernels. |
| `IK2_BATCH_PREFILL=1` | Batches routed expert rows per prompt chunk (`>=64` tokens) with one SwiGLU and `moe_rows_combine`. |
| `IK2_DRAFT_CTX=65536` | Caps the drafter's global layer cache to the last 65,536 positions (default: full context). |
| `--ablate FILE`, `--ablate-default on\|off`, `--ablate-scale F`, `--ablate-layer N` | Loads a refusal-direction GGUF (`controlvector` or per-visit multi-direction bank in `ik2_ablate.hpp`). `--ablate-default off` with `"ablate": {"file": ..., "default": true}` in the config enables ablation by default for server requests while letting `"ablate": false` turn it off per request; `--ablate-default on` also keeps ablation on for standalone `maya-ik2` / `--bench` runs. |

**Concurrent requests (`--parallel N`).** Passing `--parallel N` (`2` to `8`, single GPU, non-managed KV) in `args` serves up to `N` requests at once over a shared paged global KV pool (256-token pages). When 1 slot is decoding, `--draft` still speculates on that slot; when 2+ decode together, they share a batched CUDA graph per batch size.

**Keeping conversations in host RAM (`IK2_SESSION_CACHE_GB`).** On `--parallel 1`, `IK2_SESSION_CACHE_GB=N` (replacing the older `IK2_SLOT_KEEP` alias) parks displaced conversations (at least `IK2_SESSION_CACHE_MIN`, default `1024` tokens) in host RAM so interleaved agent calls restore without re-prefilling.

Every setting is listed in [SETTINGS.md](SETTINGS.md).

## Numbers

Measured on one NVIDIA RTX 3090 (sm_86, 300 W power limit), driver 610.43, Ubuntu 22.04, `IK2_KV=fp8`.

### GSQ-RCO & `UD-Q4_K_XL` (`maya.py --bench`, 128K context, greedy)

| Model | Plain decode (tok/s) | DSpark decode (tok/s) | DSpark acceptance | Prefill 2K / 8K (tok/s) |
|---|---:|---:|---:|---:|
| **GSQ-RCO `IQ3_S`** | **125.4** (125.2–125.9) | **183.8** (125.6–218.4) | 65% | 2,511 / 2,556 |
| **GSQ-RCO `IQ3_S --ablate on`** | **124.9** (124.2–124.9) | **190.3** (123.8–232.9) | 62% | 2,520 / 2,570 |
| **GSQ-RCO `IQ3_XXS`** | **126.5** (126.4–126.9) | **198.6** (141.4–217.0) | 68% | 2,515 / 2,561 |
| **GSQ-RCO `Q2_K_XL`** | **128.6** (128.5–128.9) | **208.6** (130.8–222.8) | 54% | 2,519 / 2,566 |
| **GSQ-RCO `IQ2_S`** | **131.2** (131.2–131.2) | **231.3** (123.1–231.6) | 57% | 2,528 / 2,572 |
| **Unsloth `UD-Q4_K_XL`** | **124.0** (122.0–124.0) | **179.3** (134.6–208.9) | 61% | 2,481 / 2,530 |

### Kernel microbenchmarks (RTX 3090, `C=2304, F=1152, S=8`)

| Kernel | Old scalar (µs) | New MMA (µs) | Speedup | Effective BW / Throughput |
|---|---:|---:|---:|---:|
| `gate_up IQ1_S` | 78.0 | **27.4** | 2.85x | 303 GB/s (1.55 TW/s) |
| `gate_up IQ1_M` | 83.9 | **27.5–28.7** | 2.9–3.0x | 324–337 GB/s (1.54 TW/s) |
| `gate_up IQ2_XXS` | 78.7 | **30.5** | 2.58x | 359 GB/s (1.39 TW/s) |
| `gate_up IQ2_XS` | 88.8 | **32.3** | 2.75x | 380 GB/s (1.31 TW/s) |
| `gate_up IQ2_S` | 91.7 | **36.2** | 2.53x | 376 GB/s (1.17 TW/s) |
| `gate_up IQ3_XXS` | 58.5 | **38.1** | 1.54x | 427 GB/s (1.11 TW/s) |
| `gate_up IQ3_S` | 89.7 | **41.0** | 2.19x | 445 GB/s (1.04 TW/s) |
| `down IQ4_NL` | 58.2 | **19.6** | 2.97x | **610 GB/s** |
| `down Q2_0` | 42.0 | **12.9** | 3.25x | 462 GB/s |

### `UD-Q4_K_XL` across depths and workloads (344K context, greedy)

| Prompt, tokens | Prefill, tok/s | Decode after it, tok/s |
|---:|---:|---:|
| 47 | 187 | 128.7 |
| 4,096 | 2,742 | 124.2 |
| 63,981 (a real document) | 2,361 | 105.6 |
| 127,910 (a real document) | 2,079 | 90.6 |
| 340,000 | 1,473 | 62.3 |

With the drafter (`262K` context, `IK2_DRAFT_CTX=65536`, `UD-Q4_K_XL`): prose 131.1 tok/s (2.63 tok/window), new code 148.7 CLI / 182–207 HTTP server, editing a document 211.6 (4.36 tok/window), copying code 188.1 (3.71 tok/window), 64K document 124.8 (3.27 tok/window). With `--parallel 4` (262K, FP8 KV, no drafter), 4 concurrent 300-token prompts decode at ~205 tok/s aggregate, and 96 GSM8K prompts finish in 239.6 s (127.7 tok/s) vs 393.1 s (78.2 tok/s) solo. `llama.cpp b12590` on the same card: 57.0 tok/s decode / 1,052 prefill at 4K, 42.7 / 630 at 65K.

## An 8 GB card

[`ik2-mini-8gb.json`](inkling2-mini/ik2-mini-8gb.json) and v1.1.84's offload/CPU-lane path (`IK2_OFF`, `IK2_LANE`) run `UD-Q4_K_XL` (and GSQ-RCO quants, which fit an even larger expert tier in 8 GB VRAM) on cards that cannot hold all experts. Measured on an RTX 5070 Laptop GPU (8 GB, PCIe 4.0 x8) with Ryzen 9 270 (AVX-512, 58 GB/s DDR5): 40–43 tok/s at 16K context vs 12.5 tok/s in llama.cpp.

## How it works

Inkling 2 Mini is a 26B MoE: 24 physical layers of weights, 128 experts each (8 active per token), with layers 6 to 17 looped 3 times for 48 layer visits per token (40 visits use a 1,024-token sliding window, 8 are global).

* **Everything in VRAM & CUDA-graphed.** All 3,072 experts and dense weights stay resident in VRAM; router picks resolve on-device via pointer tables, and a token replays as one CUDA graph with zero host syncs between embedding and logits.
* **Dense repacking (`IK2_REPACK_DENSE`) & fused `wqkvrg`/`wqrg`.** GSQ-RCO ships mixed-quant unfused dense projections (`attn q/k/v/r/gate/o`, BF16 `attn_rel`, Q5_K/IQ4_XS `output`). At load, when VRAM fits, `maya-ik2` repacks non-Q8 dense matrices into planar `Q8_0` (`decode_q8p_f16_vec4`) and fuses `wqkvrg` / `wqrg`, cutting per-token launches and eliminating the 926 MiB FP16 drafter head copy.
* **NVFP4 & GSQ-RCO IQ/Q2_0 tensor-core expert MMA.** `experts_gate_up_iq_mma` uses whole-superblock-per-warp (`SPLIT=9`) `mma16816` across all 7 GSQ-RCO `gate_up` formats (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`) with exact FP16 decode, IMAD+LOP3 sign extraction, warp-quad cooperative loads, and single per-superblock outer FP32 scaling. `experts_down_iq_mma` handles `IQ4_NL` (`SPLIT=8`, 610 GB/s) and `Q2_0` (`SPLIT=4`, single-`PRMT` pair decode).
* **Bit-exact DSpark grouped IQ block MMA & vectorized prefill decode.** Verify windows (`T=2..8`) group expert picks on the GPU and run `experts_block_gu_iq` / `experts_block_down_iq` with the exact same superblock MMA arithmetic and split order as `T=1` (`max |dlogit| = 0`). Prefill uses coalesced `uint4` (`STG.E.128`) FP16 decode kernels (`decode_f16_iq256`, `decode_f16_iq4nl`, `decode_f16_q2_0`). Both `dspark-Inkling-2-Mini-Q8_0.gguf` (llama.cpp master's `dflash` GGUF) and `mtp.safetensors` are supported.
* **Runtime refusal ablation (`--ablate`, `src/ik2/ik2_ablate.hpp`).** Loads single directions or per-visit multi-direction orthonormal banks (`tools/ik2_ablate.py`), projecting them out of residual writes (`writes` / `writes_moe`) or post-add streams (`stream_both` / `stream_moe`) via `project_res_k`. Visits without active directions run unchanged with zero overhead.

## Quality

* **`ik2_kernels_test`**: all tests pass (`test_repack_q8p`, all 16 `test_decode` formats, `test_experts_iq_mma`, `project_res_k`, and bit-exact `experts_block_iq == T=1` for all 7 `gate_up` + 2 `down` formats at `T=2,5,8`).
* **GSQ-RCO KLD vs untouched scalar reference (`IK2_KV=f16`)**:
  * `IQ3_S`: prose median KL `0.001107` (5/162 top-1 flips), code `1.56e-7` (3/393 flips); with `IK2_REPACK_DENSE=0`: `0.000000` (`0` flips) on prose and `0` flips on code.
  * `IQ3_XXS`: prose `0.001430` (6/162 flips), code `2.68e-7` (2/393 flips); `0.000000` (`0` flips) with `IK2_REPACK_DENSE=0`.
  * `Q2_K_XL`: prose `0.001056` (8/162 flips), code `1.85e-7` (3/393 flips); `0.000000` (`0` flips) with `IK2_REPACK_DENSE=0`.
  * `IQ2_S`: prose `0.000671` (4/162 flips), code `4.05e-7` (2/393 flips); `0.000000` (`0` flips) with `IK2_REPACK_DENSE=0`.
* **DSpark vs plain decode parity (`IK2_WINDOW_CHECK=1`)**: 100% bit-exact (`max |dlogit| = 0`, 5/5 checked rows) across all 4 GSQ-RCO quants and `IQ3_S --ablate`.
* **Refusal ablation (`tools/ik2_ablate.py`)**: per-quant `none+high` banks (`visits 21..39`, `18..39` on `IQ3_XXS`, scale `1.2` on `Q2_K_XL`) cut refusals from ~90–98% down to ~4–13% on AdvBench/JailbreakBench while keeping 62–64/64 Alpaca harmless prompts (full tables in the [HF pack README](https://huggingface.co/alesha-pro/Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF)).
* **Base `UD-Q4_K_XL`**: 74/96 GSM8K greedy plain, 77/96 with DSpark; 45–46/47 top-1 agreement vs `ref/inkling2.py`; batched `--parallel 4` matches solo `forward()` (`KL ~3e-8`, 0 argmax flips across 125 rows).

## Credits

[Project Maya](https://github.com/mw00/project-maya) (v1.1.84) by Peasant Smith and the Maya contributors is the base, and `maya-ik2` began as the Inkling 2 Small engine of Maya's pull requests #981 and #1079. [Strata](https://github.com/Niko1221/Strata) by Niko1221 is where Maya came from. The model is by [Thinking Machines](https://huggingface.co/thinkingmachines/Inkling-2-Mini), the NVFP4/Q8_0 GGUF by [Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), the GSQ-RCO quants by [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF), ggml and `mtmd` by the llama.cpp authors. The Windows / CUDA 13 build and two-GPU expert parallel are by [@cobra91](https://github.com/cobra91), Windows MSVC hardening by [@PrasoonPratham](https://github.com/PrasoonPratham) (#3), the 8 GB card path by [@ImagineNotChetng](https://github.com/ImagineNotChetng) (#4), `--parallel` continuous batching by [@joeldeteves](https://github.com/joeldeteves) (#5), the AMD HIP build by [@DeseretSaint](https://github.com/DeseretSaint) (#7), and Windows `serve_multi` plus `IK2_SLOT_KEEP` conversation caching by [@mkultraware](https://github.com/mkultraware) (#10, #11).
