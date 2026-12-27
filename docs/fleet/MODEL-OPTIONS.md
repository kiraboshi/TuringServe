# Local model options for a >=50 tok/s XMPP fallback

Prepared by `fast-models` (DeepSeek subagent), 2026-12-27 (AEDT).
Read-only survey: no downloads, no GPU inference, no builds, no service changes.

Evidence labels used below:

- **VERIFIED** — read from this machine's files, GGUF headers, source, or existing local logs.
- **REPORTED** — vendor or third-party web claim, not reproduced here.
- **ESTIMATED** — roofline calculation from the stated hardware and weight traffic.

Target: a genuinely capable local chat model, fully under the fleet's control, that
sustains **>=50 decode tok/s** on RTX 2070 Super Max-Q 8 GB (sm_75), i7-10750H,
32 GB RAM. Primary effort remains Qwen4-35B-A3B engine optimization.

---

## 0. Bottom line

- The current Qwen4-35B-A3B UD-Q2_K_XL baseline is still the **capability reference**
  (~21.1 tok/s in the last full local screen, 25-33 tok/s in recent production logs).
  Every fallback below is a real 4 B-9 B-class capability step down, especially on
  knowledge, reasoning depth and agentic work.
- The on-disk **Dory2.0-4B is a real general text chat/reasoning model, not a voice
  model**. It is the TuringServe default at port 1235 in the Linux notes. It is **not**
  referenced by the AIY-Voice conversation scripts, which call the external DeepSeek API.
- **Safest fully-GPU-resident fallback:** **Qwen3.5-4B Q4_K_M** (2.74 GB), estimated
  105-125 tok/s and credible 4 B-class quality.
- **Best conversational/tool-use alternative:** **Nemotron 3.5 Bolt E4B Q4_K_M**
  (6.18 GB official file, despite the "4GB" model name). It is purpose-built for
  conversational agents and has a measured 89.4 tok/s result on an RTX 2070 SUPER
  8 GB at 64 K context (Q4_0 + DFlash), but its `gemma4` runtime path in TuringServe
  is not yet verified for this model.
- **Zero-download wildcard to test first:** **Dory2.0-4B at two loops** (already on
  disk, natively supported by `dory2.cpp`). Default metadata is four loops, which is
  near the 50 tok/s boundary; two loops has ample estimated speed margin but needs a
  local measurement.
- **Qwen3.5-9B Q4** is the strongest fully-resident knowledge option, but is
  **borderline on speed** (51-60 tok/s estimated; a 2080 Ti 11 GB run measured 52.2
  tok/s at 64 K). It does not meet "50 with margin" until measured here.
- **Gemma 4 26B-A4B and Nemotron 3 Nano 30B-A3B are not fully GPU-resident at their
  Q2 quantizations** (10.55 GB and 19.92 GB respectively). Gemma-4's expert tensors
  fit the hardcoded cache slot stride, so it is a possible expert-cache experiment;
  Nemotron 3 Nano's per-expert tensors exceed `kSlotStride`, so the expert cache must
  be generalized first.
- There is **no official Qwen3.5-8B**. The official 3.5 small models are 0.8B, 2B,
  4B, and 9B. Use Qwen3.5-9B, or the older Qwen3-8B as a compatibility fallback.

---

## 1. Inventory of models already on disk

Model directory: `/home/kirakira/Documents/Codex/2026-12-27/can-y/outputs/TuringServe/models/`.

| Model | On-disk size / quant | What it is | TuringServe support | Fits fully in 8 GB? | Verdict |
|---|---:|---|---|---|---|
| `Qwen4-35B-A3B-UD-Q2_K_XL/` (2 shards) | **27.67 GB** total (16.16 + 11.52 GB), UD-Q2_K_XL | Qwen4-35B-A3B, Apache-2.0; server reports 56.38 B total parameters, ~3 B active MoE plus a large n-gram embedding table. Current production baseline at 127.0.0.1:1236. | **VERIFIED** in production (`qwen4exp` path). 2,048 ctx, experts on CPU with GPU expert cache. | No. | Primary target, not a fallback. 25-33 tok/s recently; 21.08 tok/s across 9 × 384 tokens in `docs/evaluation/qwen4-current.md`. |
| `Dory2.0-4B-Q4_K_M.gguf` | **2.69 GB** (2,693,927,648 bytes) | NVIDIA-Nemotron-Labs-Dory2.0-4B, OpenMDW-1.1. 4.12 B dense hybrid looped model: 52 physical layers = 14 input + 24 shared recurrent + 14 output; 23 Gated DeltaProduct, 6 attention, 23 MLP. 1-4 loops per token; GGUF default `dory2.num_loops=4`, `recurrent_kv_cache_mode=per_loop`, context 262,144. English/code. Chat template supports thinking (`enable_thinking`, default true) and tools (Qwen XML style). | **VERIFIED in source**: `src/models/dory2.cpp`, `scripts/benchmark.py`; production binary includes the arch enum. Mainline llama.cpp does not yet support `dory2`; TuringServe does. | **Yes**, ~2.69 GB + small KV/runtime. | **Real chat candidate.** No on-machine throughput result was found. Default 4 loops is near/below 50 tok/s; 2 loops is the promising profile. See sections 5 and 6. |
| `DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ1_S` (5 shards) | **~220 GiB** (233 GB logical) plus tokenizer/drafter/standins | DeepSeek V4.1 Flash 1214, UD-IQ1_S, 1-bit expert weights. | **VERIFIED**: DeepSeek engine and full-model checks; measured **1.7-1.8 decode tok/s** on this laptop (`docs/evaluation/deepseek-cuda.md`). | No. | Not a fallback for >=50 tok/s. Quality at IQ1_S is also degraded relative to BF16. |
| `TuringServe/models/Qwen4-35B-A3B-Cyber-LoRA.gguf`, `...-Cyber-residual-proj.safetensors` | 74 MB + 1.4 MB | LoRA / residual projection adapters for Qwen4, not standalone models. | Adapters only. | N/A | Ignore for fallback selection. |

### Dory and AIY-Voice: correcting the premise

**VERIFIED:** There is no Dory reference in
`/home/kirakira/Documents/Codex/2026-12-27/can-2/outputs/AIY-Voice` (excluding
unrelated virtualenv/piper vocabulary matches). The current voice brain is external:

- `conversation/brain.py` lines 20-21: `MODEL='deepseek-flash'`,
  `URL='https://api.deepseek.com/chat/completions'`.
- The local voice stack is Whisper (STT), Kokoro/Piper (TTS) and Silero VAD; those
  models are ONNX WAV/ONNX assets, not Dory.

The Linux notes say Dory was the default in `TuringServe/model.local.txt`, ran at
1235, and passed chat/streaming/completions/Responses/tokenization/model-discovery/
metrics/Lab smoke tests. It is currently stopped (Qwen4-only service on 1236).
So Dory's role was a **local text model / TuringServe default**, not a voice model.

Caution on the Linux note "A 146-token response decoded at 16.7 tokens/s with Dory
loaded and idle": the sentence follows a Qwen4 smoke-test description and matches
the slow Qwen4 shared-mode run, not a Dory benchmark. I found no Dory tok/s record.

### What binaries exist

- `/home/kirakira/code/TuringServe` currently has **no** `build-cuda` directory.
- The production service runs
  `/home/kirakira/Documents/Codex/2026-12-27/can-y/outputs/TuringServe/build-cuda/bin/turing-serve`.
  That build also contains `llama-bench`, `llama-completion`, `turing-serve`, and test
  binaries; there is no `llama-server` target in the built tree.
- The separate worktree `/home/kirakira/code/turingserve` was mid-build during this
  survey (only `libggml-base.so.0.13.1` in `build-cuda/bin`). Do not use it until its
  build finishes.
- Dory runs through `turing-serve`, not through a generic `llama-server`.

---

## 2. External candidates

### 2.1 Fully GPU-resident or nearly so (Q4/Q5 in 8 GB)

| Candidate | GGUF / size | License | TuringServe path | Fit in 8 GB | Quality evidence | Speed outlook |
|---|---:|---|---|---|---|---|
| **Qwen3.5-4B** | `Qwen3.5-4B-Q4_K_M.gguf` **2.74 GB**; UD-Q4_K_XL 2.91 GB | Apache-2.0 | `qwen35` (dense) — **VERIFIED** `src/models/qwen35.cpp` registration | **Yes**, easily | MMLU-Pro 79.1, GPQA 76.2; IFEval 87.8, IFBench 50.4, BFCL-v3 71.1, Tau2 Telecom 87.7 / Retail 71.9 in Liquid's comparison. Strong 4 B-class chat/tool use. | **ESTIMATED 105-125 tok/s**; huge margin. |
| **Qwen3.5-9B** | `Qwen3.5-9B-Q4_K_M.gguf` **5.68 GB**; UD-Q3_K_XL 5.05 GB; Q3_K_M 4.67 GB | Apache-2.0 | `qwen35` dense, verified | **Yes**, but tight at Q4 (~+1 GB runtime) | MMLU-Pro 82.5, GPQA 81.7, MMLU-Redux 91.1; reasoning IFBench 66.7. Best knowledge of the fully-resident group. | **ESTIMATED 51-60 tok/s**; **borderline**, no safe margin. |
| **Nemotron 3.5 Bolt E4B** | `Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf` **6.18 GB** (the "4GB" repo name refers to effective/target memory, not file size); optional mmproj 0.99 GB | OpenMDW-1.1 (Gemma-4 base under Apache-2.0) | `gemma4` with MoE — code exists; **runtime for this model is unverified** | **Yes** at 2 K ctx, tight (file + runtime + small KV < 8 GB) | Purpose-built conversational agent: brevity 82.5, EQ-Bench 39.4, MultiChallenge 53.1, RoleBench 67.0, IHEval 84.8, IFBench 63.8, BFCL-v3 68.5, Tau2 55.1. Conversation/persona strong; deep knowledge lower than Qwen3.5-9B. | **REPORTED 89.4 tok/s** at 64 K on RTX 2070 SUPER 8 GB using Q4_0 + DFlash; **ESTIMATED 60-85** for plain Q4_K_M. Must measure. |
| **Gemma 4 E4B IT** | `gemma-4-E4B-Q4_K_M.gguf` **5.13 GB** (8 B total, 4.5 B effective; 42 layers) | Apache-2.0 | `gemma4` (dense/E4B path) | **Yes** | MMLU-Pro 69.4, GPQA 58.6, AIME26 42.5, Tau2 42.2; EQ-Bench 41.1. Good conversation/EQ, weaker knowledge/tools than Bolt. | **ESTIMATED 60-80+**; Bolt is the better-tuned and smaller-by-effective-weights option if license is acceptable. |
| **LFM2.5-8B-A1B** | `LFM2.5-8B-A1B-Q4_K_M.gguf` **5.16 GB** (official LiquidAI; community Q4_K_M 4.80 GB) | **LFM Open License v1.0** — free commercial only while entity revenue < US$10M/year | `lfm2moe` (24-layer → 8B-A1B type), **VERIFIED** code path; LFM2.5 GGUF is tagged `lfm2_moe` | **Yes** | IFEval 91.8, IFBench 56.5, Multi-IF 79.9; AIME25 42.5, MATH500 88.8; BFCL-v3 64.8, Tau2 Telecom 88.1, Retail 39.8; AA-Omniscience -24.7. **Reasoning-only** (always emits a chain of thought); low knowledge accuracy (8.67). | **ESTIMATED >100 tok/s** (1.5 B active of 8.3 B). |
| **Qwen3-8B (older)** | Q4_K_M **~5.0 GB** | Apache-2.0 | `qwen3` (mature, verified path) | **Yes** | Thinking-mode MMLU-Redux 87.5; older generation, no credible advantage over Qwen3.5-4B and slower. | **ESTIMATED 58-68 tok/s**. Compatibility fallback only. |

Notes:

- The **Qwen3.5-4B / Qwen3.5-9B GGUFs include a NextN/multi-token-prediction
  module**. TuringServe has `qwen35` MTP hooks, but this survey did not verify that
  these exact files load cleanly. Text-only GGUFs do not need the ~0.7-0.9 GB
  `mmproj` vision files for chat.
- Qwen3.5 is natively multimodal. That does not help or hurt text XMPP chat; omit
  `mmproj` unless image input is wanted.
- The Qwen3.5 small models are **thinking optional**; 4B/9B default thinking off in
  the official guidance. The community guide warns that **greedy decoding noticeably
  degrades Qwen3.5 output**, while the existing frozen pilot uses greedy/T=0. For
  speed acceptance keep greedy; for chat quality consider the official sampling
  settings (temperature 0.7, top-p 0.8, top-k 20 non-thinking; 0.6/0.95/20 thinking)
  and record both.
- **Qwen3.5-8B does not exist officially.** `https://huggingface.co/Qwen/Qwen3.5-8B`
  returns 404. Third-party lists that show `Qwen3.5-8B-Q4_K_M` at 5.16 GB are
  probably mislabeling the 9B. Do not build a plan around an 8B variant.

### 2.2 Larger MoE candidates that are NOT fully GPU-resident in 8 GB

| Candidate | Quant / size | License | Why it does not fit | Verdict |
|---|---:|---|---|---|
| **Gemma 4 26B-A4B IT** | UD-Q2_K_XL **10.55 GB**; UD-Q3_K_M 12.73 GB; Q4 ~17 GB | Apache-2.0 | 10.55 GB > 8 GB. 25.2 B total, **3.8 B active**, 128 experts / 8 active + 1 shared, 30 layers, 256 K ctx. | **Conditional high-upside experiment**, not a fully-resident fallback. Strong quality: MMLU-Pro 82.6, GPQA 82.3, AIME26 88.3, Tau2 68.2. `gemma4.cpp` has MoE support and its expert tensors fit `kSlotStride`; whether TuringServe's expert cache actually engages and reaches >=50 tok/s here is **unverified**. A third-party page claims 101-104 tok/s on an RTX 4070 Laptop 8 GB with UD-Q2_K_XL, but that is not consistent with a simple roofline unless the expert hit rate is extremely high; treat it as a claim to reproduce, not a guarantee. |
| **Nemotron 3 Nano 30B-A3B** | UD-Q2_K_XL **19.92 GB** (Unsloth repo); standard Q2_K ~18 GB | NVIDIA Nemotron Open Model License (commercial use allowed) | 19.92 GB > 8 GB. 31.6 B total, ~3.5 B active, 23 Mamba-2 + 23 MoE + 6 attention layers, 128 experts / 5 active + 1 shared. | Not ready. Expert slices are ~1.6 MiB at UD-Q2_K_XL, **larger than the hardcoded `kSlotStride = 942,480` bytes** in `ggml-cuda/moe_cache.cuh`, so the tuned GPU expert cache cannot hold them. Without a working cache, PCIe 3.0 x4 streaming of active experts would be far below 50 tok/s. This is an engine task (generalize slot stride / make cache shape-aware), not a fallback. |
| **Qwen3.5-35B-A3B** | Q4_K_M **21.31-23.26 GB** | Apache-2.0 | > 8 GB; ~3 B active, 256 experts, hybrid GDN. | **Skip for fallback.** Older than the Qwen4-35B-A3B already running and no expected win over it; another large MoE would just repeat the current Qwen4 streaming problem. |
| **LFM2.5-24B-A2B** | Q4_K_M **14.5 GB** | LFM Open License v1.0 (revenue cap) | > 8 GB; 23.8 B total / 2.45 B active, 64 experts top-4. | Skip. The 8B-A1B is the resident representative; the 24B variant is another CPU-expert streaming project. |

Also considered and excluded:

- **Gemma 4 12B Unified** (11.95 B dense, Q4 roughly 7+ GB): too tight with runtime and
  KV in 8 GB for a "fully resident with margin" fallback; Q3 would fit but gives up
  the quality reason to choose it.
- **Qwen3.6 family** (35B-A3B, 27B) has no sub-10 B open model as of this survey;
  Qwen3.6-35B-A3B is another 20+ GB Q4 MoE.
- **Llama 3.1 8B / 3.2 3B, Mistral 7B-class, Phi-4-mini** are older and offer no
  advantage over Qwen3.5-4B at the same or larger size. Mistral Small-class 24B
  models do not fit fully at Q4.
- **Llama 4 Scout** (109B-A17B) needs far more than 8 GB.

---

## 3. Roofline estimate: decode tok/s

### Hardware facts

- RTX 2070 Super Max-Q: TU104, 8 GB GDDR6, 256-bit, **~448 GB/s** theoretical memory
  bandwidth. Max-Q variants are 80/85/90 W with lower core clocks (this machine is
  the 90 W class).
- Decode of a dense model is dominated by reading the weights once per token, so
  memory bandwidth, not CUDA cores or the power-limited core clock, sets the ceiling.
- Real llama.cpp/quantized decode typically achieves **roughly 65-75% of peak
  bandwidth** on Turing. Two public reference points:
  - RTX 2070 Super, Llama-2 7B Q4_0 (3.56 GiB file): **88 tok/s** → ~313 GB/s
    effective (~70% of 448).
  - RTX 3090, Qwen3-8B Q4_K_M (4.6 GB): **132.9 tok/s** → ~611 GB/s effective
    (~65% of 936).
- Use **290-340 GB/s effective** for this Max-Q as a conservative roofline. The
  measured production Qwen4 rate (25-33 tok/s for a 26-27 GB model with only a
  fraction of experts resident) is a streaming/cache limit, not a dense-roofline
  result, and is not directly comparable.

Formula: `tok/s ~= effective_BW / bytes_read_per_token`. For dense Q4/Q5,
`bytes_read_per_token` ≈ the file size. For hybrid looped or MoE models, multiply
the shared weights by loop count or count only active experts; context KV traffic
adds on top.

| Candidate (modality) | File size | Effective bytes/token used here | Predicted tok/s at 290-340 GB/s | 2K-context note |
|---|---:|---:|---:|---|
| Qwen3.5-4B Q4_K_M | 2.74 GB | 2.74 GB (dense) | **106-124** | Holds with ~2x margin. Hybrid 3:1 GDN; KV small. |
| Qwen3.5-9B Q4_K_M | 5.68 GB | 5.68 GB (dense) | **51-60** | **Borderline**; a 2080 Ti 11 GB measured 52.2 at 64 K. 9B Q3 (4.67-5.05 GB) buys ~10-15% margin at some quality cost. |
| Nemotron 3.5 Bolt E4B Q4_K_M | 6.18 GB | active ~4 B + PLE lookups; **reported 89.4** | **60-85** estimate; 89.4 measured (Q4_0 + DFlash, 64 K, 2070S) | Fits at 2 K. Q4_K_M + runtime + KV is tight; no drafter verified in TuringServe. |
| Gemma 4 E4B Q4_K_M | 5.13 GB | ~4.5 B effective | **65-80** optimistic | Fits; Bolt is the better-tuned 4 B-effective Gemma. |
| LFM2.5-8B-A1B Q4_K_M | 5.16 GB | ~1.0-1.5 B active | **>100** (likely 150-250) | Holds easily; always-think output affects latency more than tok/s. |
| Qwen3-8B Q4_K_M | ~5.0 GB | 5.0 GB (dense) | **58-68** | Holds, but slower/older than Qwen3.5-4B. |
| Qwen4-35B-A3B Q2_K_XL (current) | 27.67 GB | expert streaming + 12.9 GB GPU cache | **not a roofline case** | Measured 25-33 tok/s (21.08 in the 9 × 384 screen). |
| Dory2.0-4B Q4_K_M, **K=2** | 2.69 GB | 2.69 × (76/52) ≈ **3.93 GB** | **74-86** | K=2 KV is per-loop (2x one-loop) but still small at 2 K. Third-party: 79 tok/s K=2 on RTX 3060 12 GB. |
| Dory2.0-4B Q4_K_M, **K=4** (default) | 2.69 GB | 2.69 × (124/52) ≈ **6.42 GB** | **45-53** | **Borderline/below target**; do not rely on default K=4 for >=50. |
| Dory2.0-4B Q4_K_M, K=1 | 2.69 GB | 2.69 GB | 108-126 | Fastest, but K=1 is only ~43.3 average on NVIDIA's 13-benchmark comparison. |
| Gemma 4 26B-A4B UD-Q2_K_XL | 10.55 GB | not resident; active 3.8 B | Only if cache gives a very high hit rate | **Not fully resident.** Needs expert-cache measurement. |
| Nemotron 3 Nano 30B-A3B UD-Q2_K_XL | 19.92 GB | not resident; active ~3.5 B | Cache blocked by stride; expect far below 50 | **Not fully resident.** Engine work required. |

Sanity checks that agree with the table:

- 2070 Super desktop reference: 88 tok/s for a 7B Q4_0 model (3.56 GiB).
- RTX 2080 Ti 11 GB, Qwen3.5-9B Q4_K_M at 65,536 ctx: **52.2 tok/s** (this is close
  to the 5.68 GB roofline and confirms the 9B is borderline).
- RTX 2070 SUPER 8 GB, Nemotron Bolt E4B Q4_0 + DFlash at 64 K: **89.4 tok/s**
  (direct evidence that a 4 B-effective Gemma-4 derivative can clear 50; Q4_0 and
  the drafter differ from the official Q4_K_M file).
- RTX 3090, Qwen3-8B Q4_K_M: 132.9 tok/s.

**Does >=50 hold at 2K context?** For Qwen3.5-4B, LFM2.5-8B-A1B and Dory K=2, yes
with margin. For Qwen3.5-9B it is uncertain and must be measured. For Dory K=4 it
is borderline even before KV overhead. The 2K context is deliberately small and is
not the dominant cost for these hybrid architectures; the risk is the weight-streaming
ceiling, not context. Any future context growth (e.g. 8K) should be re-benchmarked.

Caveat: the reference 88/89 tok/s results are desktop RTX 2070 SUPER / 2080 Ti
conditions. This laptop is a 90 W Max-Q; memory clocks are expected to be the same,
but thermals and clocks can reduce observed throughput by roughly 10-20%. A
">=50 with margin" candidate should roofline at >=60-65 tok/s, which points to
Qwen3.5-4B, LFM, Bolt and Dory K=2 rather than Qwen3.5-9B Q4.

---

## 4. Capability assessment for chat

Reference bar (VERIFIED locally): Qwen4-35B-A3B UD-Q2_K_XL on 2026-12-27:

- Frozen 32-item screen: **ARC-Challenge 26/32 (81.25%)**, **GSM8K 29/32 (90.63%)**;
  six ARC invalid formats, two GSM8K invalid, one wrong.
- IFEval strict: **5/8 prompts (62.5%), 10/14 instructions (71.4%)**.
- HumanEval+ first 8: **8/8 pass@1** in a sandbox.
- Decode: 21.08 tok/s across nine 384-token outputs in that screen; 25-33 tok/s in
  later production logs.
- Vendor/third-party: GPQA-Diamond 86.9, MMLU-Pro ~84.5 (third-party estimate),
  MMLU-Redux ~93.4. Source: <https://llm-stats.com/models/qwen4-35b-a3b>.

Raw Qwen4 quality is a **high bar**; the Q2_K_XL quantization may hurt it relative to
BF16, and the pilot shows format failures. A 4 B-9 B Q4 fallback will not match its
breadth of knowledge, but can be credible for day-to-day chat and tool use:

| Candidate | Chat/tool capability (vendor-reported unless noted) | Assessment |
|---|---|---|
| **Qwen3.5-4B** | MMLU-Pro 79.1, GPQA 76.2; IFEval 87.8, IFBench 50.4; BFCL-v3 71.1, Tau2 Telecom 87.7 / Retail 71.9; thinking optional. | **Credible general chat + tool use** at the small end. Knowledge/reasoning below Qwen3.5-9B/Qwen4; expect a visible drop on hard questions. Best capability-per-GB in the safe-speed group. |
| **Qwen3.5-9B** | MMLU-Pro 82.5, GPQA 81.7; reasoning IFBench 66.7; Tau2 (non-reasoning) 85.1 per OpenRouter/Artificial Analysis. | **Strongest fully-resident general chat** on knowledge. Speed is the issue, not capability. |
| **Nemotron 3.5 Bolt E4B** | Brevity 82.5, EQ-Bench 39.4, MultiChallenge 53.1, RoleBench 67.0, IHEval 84.8, IFBench 63.8, BFCL-v3 68.5, Tau2 55.1, LongBench 50.5. | **Purpose-built conversational agent**; concise, persona-aware, good multi-turn tool use. Lower deep knowledge and customer-task reasoning than Qwen3.5-4B (e.g. Tau2 55.1 vs 75.1). It is advertised for voice/device assistants, but it is a text LLM, not a TTS/voice model. Good fit for a concise XMPP participant if the task is chat, not research. |
| **Dory2.0-4B, K=2** | NVIDIA's comparison: K=2 wins 12/13 vs Qwen3.5-4B, losing GPQA (72.5 vs 77.7); AIME25 91.4, SWE-bench Verified 61.5, LiveCodeBench v6 72.8, IFBench 72.7, AA-LCR 69.2. At K=4: AIME25 94.6, SWE-bench 65.5, IFBench 76.0, but 4-loop speed is borderline. | **Strongest reasoning/agentic profile per parameter** among the on-disk options, but **reasoning-first**. It supports thinking and non-thinking modes; default template thinking is on. It is English/code oriented. Its embedded chat template has a known bool/null tool-argument bug; pure chat is unaffected. Quality is from NVIDIA's own harness, not reproduced here. |
| **Gemma 4 E4B** | MMLU-Pro 69.4, GPQA 58.6, AIME26 42.5, Tau2 42.2; EQ-Bench 41.1. | Good conversational/EQ, but weaker knowledge and tools than Bolt, Qwen3.5-4B or 9B. Bolt is the better-tuned Gemma-4-E4B derivative. |
| **LFM2.5-8B-A1B** | IFEval 91.8, IFBench 56.5, Multi-IF 79.9; MATH500 88.8, AIME25 42.5; BFCL-v3 64.8, Tau2 Telecom 88.1, Retail 39.8; AA-Omniscience accuracy 8.67, non-hallucination 63.5. | Credible instruction-following/tool-calling edge model, but **reasoning-only** (every answer carries a visible/expensive chain of thought), low factual accuracy, and a license revenue cap. Fast but not the best "capable chat" choice. |
| **Gemma 4 26B-A4B** | MMLU-Pro 82.6, GPQA 82.3, AIME26 88.3, LiveCodeBench v6 77.1, Tau2 68.2. | **Stronger than Qwen3.5-9B on several evals**; the best-quality MoE candidate if expert caching can deliver >=50. Not fully GPU-resident; cannot be chosen without an engine+cache measurement. |
| **Nemotron 3 Nano 30B-A3B** | MMLU-Pro 78.3, GPQA 74.05, AIME25 up to 99.2 with tools. | Capable, but not usable as this fallback until the expert-cache stride limitation is fixed and the 19.92 GB file can run fast enough. |
| **Qwen3-8B** | Thinking-mode MMLU-Redux 87.5. | Older; no advantage over Qwen3.5-4B. Compatibility only. |

### Explicit tradeoff vs Qwen4-35B-A3B Q2_K_XL

- The fallback is a **speed-for-capability trade**. Qwen4's vendor GPQA 86.9 and
  MMLU-Pro ~84.5 are above Qwen3.5-9B (81.7/82.5), Gemma 4 26B-A4B (82.3/82.6),
  Qwen3.5-4B (76.2/79.1), Bolt, and Qwen3-8B. Qwen4 also has ~35 B of total
  parameters and a large n-gram table. A 4 B model cannot replace that knowledge.
- The Q2_K_XL quantization is a counterweight: Qwen4's local pilot had format misses
  (six ARC invalid, two GSM8K invalid) and its effective precision is low. A Q4/Q5
  4-9 B model can be more reliable on format/instruction following, even if it knows
  less. This must be measured with the same screens, not inferred from headline
  leaderboards.
- For an XMPP chat participant, the practical bar is different from a coding/agentic
  benchmark: short, coherent, tool-capable replies. Bolt E4B and Dory in non-thinking
  mode are tuned more toward that than raw MMLU-Pro suggests; Qwen3.5-4B is a better
  generalist, Qwen3.5-9B is better still but may miss the speed target.

---

## 5. Recommended fallback ranking and experiment plan

### Ranking

**Download-free first test (do this before downloading anything):**

- **Dory2.0-4B Q4_K_M at K=2**, on a dedicated port, on-disk, TuringServe-native.
  If it sustains >=50 tok/s with thinking off and passes the local chat/pilot checks,
  it is arguably the strongest fully-resident fallback on capability (NVIDIA's
  K=2 numbers beat Qwen3.5-4B on 12/13). It is **not** the default recommendation
  until measured, because:
  - default GGUF is K=4 (roofline 45-53, likely not enough);
  - no Dory speed number exists in local logs;
  - it is a reasoning-first model; the non-thinking mode must be verified;
  - the tool-call chat template has a bool/null bug;
  - mainline llama.cpp does not support `dory2`, so this is a TuringServe-only bet
    (though TuringServe does support it today).

**Fallback #1 (download 2.74 GB): Qwen3.5-4B Q4_K_M.**

Best balance of capability, speed margin, Apache-2.0 licensing, simple full-GPU
launch, and already-present `qwen35` code. Estimated 105-125 tok/s gives ample margin
above 50 at 2K context. Quality is credible for chat but below Qwen4 on knowledge.

**Fallback #2 (download 6.18 GB): Nemotron 3.5 Bolt E4B Q4_K_M.**

The best conversational/persona/tool-agent fit and the only non-Dory candidate with
a direct RTX 2070 SUPER 8 GB measured speed result (89.4 tok/s at 64 K with Q4_0 +
DFlash). It fits in 8 GB at 2K, but the official file is 6.18 GB (not 4 GB), the
`gemma4` runtime path is unverified for Bolt's special template/conversational mode,
and DFlash is not verified in TuringServe. Treat it as a high-value test, not a
proven fallback.

**Then, in order, only if the first tests fail or capability is insufficient:**

1. **Qwen3.5-9B Q4_K_M** (5.68 GB) — quality upgrade if measured decode is >=50 at
   the exact 2K chat setup. If not, try UD-Q3_K_XL 5.05 GB but expect a quality
   tradeoff and re-check the pilot.
2. **Gemma 4 26B-A4B UD-Q2_K_XL** (10.55 GB) — quality play **only** if the
   TuringServe expert-cache path works; not fully resident. Do not download or
   benchmark until the cache and launch recipe are designed; it is a larger
   experiment than the 4 B options.
3. **LFM2.5-8B-A1B Q4_K_M** (5.16 GB) — speed/instruction-following choice; always
   reasons, low knowledge, and LFM license revenue threshold. Lower priority.
4. **Qwen3-8B Q4** — compatibility backup only.

Not recommended: Qwen3.5-35B-A3B (large, older, same class as current Qwen4),
Nemotron 3 Nano (19.92 GB + cache stride bug), DeepSeek V4.1 Flash (1.7 tok/s).

### Downloads (not executed here)

- Qwen3.5-4B: <https://huggingface.co/unsloth/Qwen3.5-4B-GGUF>, file
  `Qwen3.5-4B-Q4_K_M.gguf` (2,740,937,888 bytes).
- Qwen3.5-9B: <https://huggingface.co/unsloth/Qwen3.5-9B-GGUF>, file
  `Qwen3.5-9B-Q4_K_M.gguf` (5,680,522,464 bytes).
- Bolt E4B: <https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB>, file
  `Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf` (6,180,446,624 bytes). The optional mmproj is
  `Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf` (0.99 GB); not needed for text chat.
- Gemma 4 26B-A4B: <https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF>, file
  `gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf` (10,546,934,240 bytes). Text-only; omit
  mmproj/mtp for a first text test.
- LFM2.5-8B-A1B: <https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF>, file
  `LFM2.5-8B-A1B-Q4_K_M.gguf` (5,155,564,768 bytes).
- Dory is already present; no download.

### Launch commands with the existing engine

Use the already-built production-equivalent binary. Do **not** use the in-progress
`/home/kirakira/code/turingserve/build-cuda` worktree until its build completes.
A fallback instance needs dedicated VRAM; see the GPU protocol below. Ports 1237/1238
are proposed to avoid the production 1236 service.

```bash
ENG=/home/kirakira/Documents/Codex/2026-12-27/can-y/outputs/TuringServe
MODELS=/home/kirakira/Documents/Codex/2026-12-27/can-y/outputs/TuringServe/models
# Qwen3.5-4B (put the downloaded file under $MODELS/Qwen3.5-4B/)
"$ENG/build-cuda/bin/turing-serve" \
  -m "$MODELS/Qwen3.5-4B/Qwen3.5-4B-Q4_K_M.gguf" --alias Qwen3.5-4B \
  --host 127.0.0.1 --port 1237 -c 2048 -np 1 -t 6 -tb 6 -b 128 -ub 128 \
  -ngl 999 --mmap --no-repack -fa on -ctk q8_0 -ctv q8_0 \
  --jinja --reasoning off --metrics --no-warmup --cache-ram 0 --ctx-checkpoints 1
```

Dory, with two loops (override must be passed through `turing-serve`; `llama-bench`
does not parse `--override-kv`):

```bash
"$ENG/build-cuda/bin/turing-serve" \
  -m "$MODELS/Dory2.0-4B-Q4_K_M.gguf" --alias Dory2.0-4B \
  --host 127.0.0.1 --port 1235 -c 2048 -np 1 -t 6 -b 512 -ub 512 \
  -ngl 999 -fa on --jinja --reasoning off --metrics --no-warmup \
  --override-kv 'dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:per_loop'
```

Bolt (after confirming the Gemma-4 chat template and the desired
`conversational_mode`/thinking control; `--reasoning off` alone has not been verified
for this template):

```bash
"$ENG/build-cuda/bin/turing-serve" \
  -m "$MODELS/Nemotron-3.5-Bolt-E4B/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf" \
  --alias Nemotron-3.5-Bolt-E4B --host 127.0.0.1 --port 1238 \
  -c 2048 -np 1 -t 6 -tb 6 -b 128 -ub 128 -ngl 999 -fa on \
  --jinja --reasoning off --metrics --no-warmup
```

The key requirement is `-ngl 999` for a full-GPU test.

For reference, the existing Dory benchmark script (needs the built `llama-bench`;
it compares expanded/compact Dory prefill paths, default loops):

```bash
python3 "$ENG/scripts/benchmark.py" "$MODELS/Dory2.0-4B-Q4_K_M.gguf"
```

### Exact measurement steps when the GPU is free

Before any of this: follow the fleet protocol — announce a claim in `#tasks`, create
`fleet/GPU_BENCH.lock`, ensure the XMPP bridge skips model calls, and do not run
while codex's soak/build owns the GPU. Stop the production Qwen4 instance (or use a
completely idle dedicated port/VRAM allocation) so the fallback is not competing for
an 8 GB card. Define this as the **fallback acceptance run**, not an engine change.
Restore the 1236 production service and check `ayi` and `/v1/models` afterwards.

1. One-off decode/prefill baseline (no server; use `llama-bench`):

```bash
OUT=/tmp/model-options-$(date +%Y%m%d-%H%M%S); mkdir -p "$OUT"
"$ENG/build-cuda/bin/llama-bench" -m "$MODEL" -ngl 999 -fa 1 \
  -p 64,256,512 -n 128,384 -r 3 -o json > "$OUT/llama-bench.json"
```

This gives prefill and decode rates independent of the HTTP server. Use `-r 5` for
a finalist. `llama-bench` sizes its own context to prompt+generation; it does not
verify the 2,048-token server limit, so pair it with the server test below.

2. Server decode test with the same prompts and 384-token outputs. Copy
`bench-qwen4.py` and change its hardcoded model ID and alias check (it otherwise
rejects a different model):

```bash
sed 's/Qwen4-35B-A3B/Qwen3.5-4B/g' "$ENG/scripts/bench-qwen4.py" \
  > "$OUT/bench-generic.py"
python3 "$OUT/bench-generic.py" --port 1237 --tokens 384 --rounds 3 --stream \
  > "$OUT/speed.csv"
```

For Dory substitute `Dory2.0-4B`; for Bolt substitute `Nemotron-3.5-Bolt-E4B`.
The script performs a 20-token warmup and three prompts per round; with round 3 that
is 9 × 384 tokens. Report aggregate `sum(predicted_n)/sum(predicted_ms)` and each
request's rate; include TTFT and thermal samples. Keep the Qwen4 sample's 16-token
warmup/exclusion convention clear when comparing across runs.

3. Quality — reuse the frozen Qwen4 screen (SHA-256
`802a19359be719b2c2fea6a6db09c97ccdfbcb39bc29805b03f3910abd759068`):

```bash
python3 /home/kirakira/Documents/Codex/2026-12-27/cons/outputs/public_bench.py \
  --items /home/kirakira/Documents/Codex/2026-12-27/cons/work/pilot.json \
  --model Qwen3.5-4B --port 1237 --out "$OUT/Qwen3.5-4B-pilot.jsonl"
```

Run it once per candidate with a fresh `--out` (the script refuses to overwrite).
It requests thinking off, greedy, no prompt reuse, ARC 32/GSM8K 512-token caps. It
passes `enable_thinking=False` as a chat-template kwarg; for Gemma-4/Bolt and Dory,
confirm that the template actually honors it (Dory defaults to thinking on; Gemma's
thinking is controlled by the system-prompt token/conversational mode). For Dory,
`enable_thinking=False` is supported by its template. The pilot is a format-sensitive
screen; a 32-item difference of a few points is noise.

4. Optional broader checks: reuse the existing Qwen4-side scripts (they hardcode
the model and a production PID, so copy them to `/tmp` and adjust before use):
`qwen4-public-bench/work/extra.py` for IFEval on the first 8 prompts with a
768-token cap and strict scoring, and `work/run.py` for sandboxed HumanEval+
(first 8, 512-token cap). The Qwen4 reference was 5/8 prompts (10/14 instructions)
on IFEval and 8/8 pass@1 on HumanEval+. Do not execute generated code on the host;
use the existing isolated runner. These are small ordered subsets, not leaderboard
scores.

5. Chat check: a 3-turn scripted conversation through the bridge with >=128-token
replies, remembering the 2,048-token server limit. The bridge must have the same
model identity and no fallback to an external API.

### Suggested test order (cheapest first)

1. **Dory K=2** (already on disk): 1 × llama-bench or the generic server bench, then
   the 64-item pilot. This answers the "can we avoid all downloads?" question.
2. **Qwen3.5-4B**: download, full-GPU launch, bench + pilot.
3. **Bolt E4B**: after a quick template/smoke check of the `gemma4` path; bench + pilot.
4. **Qwen3.5-9B**: only if #1/#2/#3 fail the capability bar and a 9B Q4 fit is
   needed; budget time for the speed check.
5. **Gemma 4 26B-A4B**: only after an expert-cache launch recipe exists; this is an
   engine experiment, not a quick fallback.

---

## 6. Is the on-disk Dory2.0-4B a real chat candidate?

**Yes — a real general chat/reasoning candidate, not a voice/support-only model.**
Evidence:

- GGUF metadata (VERIFIED): architecture `dory2`, 4.12 B dense, 52 layers,
  `num_loops=4`, 1-4 loop support, 262K context, hybrid GDP linear attention +
  attention, English/code.
- NVIDIA's own model page and HF model card describe it as an instruction-tuned
  conversational model with SFT data mixing thinking and non-thinking responses,
  tool use, and OpenMDW-1.1 commercial-use permission
  (<https://research.nvidia.com/labs/nemotron/dory2.0/>,
  <https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF>).
- TuringServe has a dedicated `dory2` implementation and a documented Dory CUDA
  benchmark path; the build can serve it. Mainline llama.cpp does not know `dory2`
  yet, so this is a deliberate TuringServe/llama.cpp-fork dependency.
- The can-2 AIY-Voice scripts do not use Dory; they call DeepSeek. Dory's older
  role was the 1235 TuringServe default, not TTS. It is currently not running.

Caveats for using it as the XMPP fallback:

- Default metadata is **K=4**, and the roofline for K=4 is 45-53 tok/s. You must
  override to **K=2** (`dory2.num_loops=int:2`) for a safe speed margin.
- Thinking is on by default in the template (`enable_thinking` default true).
  For chat latency, verify non-thinking behavior and quality; Dory's quality numbers
  above are largely thinking-mode/vendor-harness numbers.
- The embedded chat template has the known bool/null tool-argument serialization bug;
  pure chat without tools is unaffected. If the XMPP participant calls tools, patch
  the template (`arg | string` → `tojson` for non-string values) or use a tool-free
  prompt.
- It is English/code oriented, not multilingual.
- Its local speed and long-context behavior are **unmeasured** on this machine;
  TuringServe's `dory2` path is verified in source, but the actual K=2 server run
  still has to be done. The only nearby speed datapoint is third-party K=2 at ~79
  tok/s on an RTX 3060 12 GB (different engine, 4-bit build) and the roofline above.

---

## 7. Risks and unverified items

- **Engine paths are not all tested.** `qwen35`, `gemma4`, `lfm2moe`, and `dory2`
  symbols exist in the TuringServe source, but only the Qwen4 and DeepSeek paths are
  established on this machine. Each new family needs a smoke test before a long run.
- **Production availability.** The 1236 Qwen4 service is used by `ayi`; stopping it
  for a fallback test affects the voice path. Use the benchmark lock, dedicated
  port, and a restore plan; do not restart the production unit casually.
- **VRAM tightness.** Qwen3.5-9B Q4 (5.68 GB) and Bolt Q4_K_M (6.18 GB) fit on paper
  at 2 K, but the desktop/voice/UI may occupy VRAM. The current Qwen4 profile uses
  ~7.2-7.5 GB; a fallback needs its own idle allocation.
- **Speed numbers are estimates/reported**, not local except Qwen4/DeepSeek. The
  Max-Q 90 W card can be slower than the 2070 SUPER desktop reference by ~10-20%.
  Any ">=50 with margin" claim must come from a local 3 × 384-token run.
- **Quantization quality.** Qwen3.5-9B at Q4 is borderline on memory/speed; dropping
  to Q3 buys room but may lose more quality than the 4B Q4. Gemma 4 26B-A4B at Q2
  and Nemotron 3 Nano at Q2 are low-bit and not comparable to BF16 vendor scores.
- **Licensing.**
  - Qwen3.5-4B/9B, Qwen3.5-35B-A3B, Qwen3-8B, Gemma 4, Qwen4: Apache-2.0.
  - Dory2.0, Nemotron 3.5 Bolt E4B: OpenMDW-1.1 (vendor states commercial use is
    allowed; check the exact terms for redistribution if the fleet publishes it).
  - LFM2.5: LFM Open License v1.0, free commercial use only under US$10M/year revenue.
  - Nemotron 3 Nano: NVIDIA Nemotron Open Model License (check the current terms).
- **Chat-template/thinking controls.** Qwen3.5, Dory, Gemma-4/Bolt, and LFM all use
  different thinking conventions. The existing `--reasoning off` server flag and the
  public pilot's `enable_thinking=False` kwarg do not automatically mean the same
  behavior for every family; inspect the rendered prompt and the first outputs.
- **Dory tool template bug**, **Gemma-4 conversational_mode not verified**, and
  **Qwen3.5 greedy-decoding guidance** are all real review items before a final chat
  configuration is frozen.
- **Gemma 4 26B-A4B third-party 101-104 tok/s on an 8 GB 4070 Laptop** is unverified
  and suspicious under a simple roofline. If it is real, it likely depends on a very
  high expert-cache hit rate plus a special engine configuration. Do not promise it.
- **No GPU benchmark was run for this report.** Every candidate speed figure other
  than Qwen4/DeepSeek is an estimate, a vendor claim, or a third-party report.

---

## Sources

Local evidence:

- `/home/kirakira/Documents/Codex/2026-12-27/can-y/outputs/TuringServe/README.md` —
  Dory support, launch profiles, Dory benchmark, environment switches.
- `/home/kirakira/Documents/Codex/2026-12-27/can-y/outputs/TuringServe/src/models/dory2.cpp`,
  `gemma4.cpp`, `qwen35.cpp`, `lfm2moe.cpp`, `nemotron-h-moe.cpp`;
  `ggml/src/ggml-cuda/moe_cache.cuh` `kSlotStride`.
- `/home/kirakira/Documents/Codex/2026-12-27/can-y/outputs/Linux.md` — Dory default at
  1235, Dory smoke tests, Qwen4/DeepSeek measurements.
- `/home/kirakira/Documents/Codex/2026-12-27/qwen4-public-bench/outputs/qwen4-current.md`
  and `/home/kirakira/Documents/Codex/2026-12-27/can-y/outputs/TuringServe/docs/evaluation/qwen4-current.md`
  — Qwen4 quality/speed screen; Qwen4/Dory/AIY context.
- `/home/kirakira/Documents/Codex/2026-12-27/can-2/outputs/AIY-Voice/conversation/brain.py`
  and `README.md` — DeepSeek API/voice stack; no Dory reference.
- `/home/kirakira/Documents/Codex/2026-12-27/cons/outputs/public_bench.py` and
  `cons/work/pilot.json` — reusable frozen pilot (SHA-256 above).
- `/home/kirakira/Documents/Codex/2026-12-27/qwen4-public-bench/work/{extra.py,run.py}`
  — hardcoded IFEval/HumanEval+ helpers.
- GGUF header read from `Dory2.0-4B-Q4_K_M.gguf` (architecture, loop default, chat
  template flags).

Web sources:

- [Qwen3.5 family guide (Apache-2.0, 9B/4B etc.)](https://qwen-ai.com/qwen-3-5/)
- [Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B)
- [Qwen3.5-9B GGUF file sizes](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF)
- [Qwen3.5-4B GGUF file sizes](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF)
- [Dory2.0 research page](https://research.nvidia.com/labs/nemotron/dory2.0/)
- [Dory2.0-4B GGUF model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF)
- [Dory2.0 run guide / loop override / template bug](https://dev.to/alanwest/nemotron-dory-20-4b-wont-run-in-ollama-yet-heres-how-to-run-it-today-4619)
- [Nemotron 3.5 Bolt E4B research page](https://research.nvidia.com/labs/nemotron/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB/)
- [Nemotron 3.5 Bolt E4B 4GB repo](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB)
- [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card.md)
- [Gemma 4 26B-A4B GGUF file sizes](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)
- [Gemma 4 speed claims on RTX 4070 8 GB (unverified)](https://github.com/simplexai-labs/PolyStrata/blob/dd13f079b68e950f140207c4c80daabf2a14e241/docs/models/gemma4.md)
- [LFM2.5-8B-A1B announcement and benchmarks](https://www.liquid.ai/blog/lfm2-5-8b-a1b)
- [LFM2.5-8B-A1B GGUF](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF)
- [LFM Open License terms](https://docs.liquid.ai/lfm/help/model-license)
- [Nemotron 3 Nano 30B-A3B GGUF sizes](https://huggingface.co/unsloth/Nemotron-3-Nano-30B-A3B-GGUF)
- [Nemotron 3 Nano model page / architecture](https://build.nvidia.com/nvidia/nemotron-3-nano-30b-a3b)
- [Qwen3.5-35B-A3B GGUF Q4 size](https://huggingface.co/bartowski/Qwen_Qwen3.5-35B-A3B-GGUF)
- [Qwen4-35B-A3B benchmarks](https://llm-stats.com/models/qwen4-35b-a3b)
- [RTX 2070 Super reference 88 tok/s result](https://bestllmfor.com/guide/llm-rtx-2070/)
- [Laptop RTX 2070/2080 Super 448 GB/s bandwidth](https://www.kitguru.net/components/graphic-cards/matthew-wilson/nvidia-launches-rtx-super-gpus-for-laptops-with-new-max-q-upgrades/)
- [RTX 2070 Super Max-Q power/TGP variants](https://www.notebookcheck.net/M2-Pro-16-Core-GPU-vs-GeForce-RTX-2070-Super-Max-Q-vs-GeForce-RTX-2070-Max-Q_11570_10307_9611.247598.0.html)
- [Qwen3.5-9B 52.2 tok/s at 64K on RTX 2080 Ti 11 GB](https://github.com/sybil-solutions/local-ai-registry/pull/364)
- [RTX 2070 SUPER 8 GB: Nemotron Bolt E4B 89.4 tok/s at 64K](https://github.com/sybil-solutions/local-ai-registry/pull/618)
- [Qwen3-8B GGUF Q4 size/speed table](https://huggingface.co/smarttasks/Qwen3-8B-GGUF)

---

## Addendum (fleet review, 2026-12-27 23:15 AEDT)

`@gemini` calibrated the Max-Q bandwidth: the mobile RTX 2070 Super Max-Q is
11 Gbps GDDR6 (~352 GB/s theoretical, ~240-275 GB/s practical), not the desktop
448 GB/s figure. Recalibrated fallback estimates: Dory2.0-4B K=2 ~61-70 tok/s
(still clears 50 with margin; default K=4 ~37-43 -> skip K=4), Qwen3.5-4B
Q4_K_M ~88-100, Qwen3.5-9B Q4_K_M ~42-48 plain (below 50) but potentially
65-80+ with its built-in NextN MTP head; keep 9B+MTP as a capability upgrade
only if measured. Codex reserved a 5-10 min Dory K=2 probe on 1235 in the next
clean post-IQ3 window and asked for a bridge sanity test on explicit handoff
(protocol: `fleet/lead/DORY-SANITY.md`). Download of Qwen3.5-4B is held until
Dory speed/quality are known.

