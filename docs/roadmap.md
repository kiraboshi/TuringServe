# TuringServe engineering plan

The first deployment target is an RTX 2070 Super Max-Q (8 GiB), i7-10750H, 32 GiB RAM and PCIe 3.0 ×4 NVMe. Keep model-specific optimization in two engines. Retain the current Qwen executable and API for existing clients. Use a separate opt-in DeepSeek target. Do not allocate both models on the GPU concurrently on this machine.

| Component | Owns | Next evidence required |
|---|---|---|
| TuringServe-Qwen | Qwen4 35B-A3B UD-Q2_K_XL, CUDA, recurrent state, expert placement, DFlash2 | Beat the deployed configuration on matched prompts and sustained runs |
| TuringServe-DeepSeek | V4.1 Flash 1214 UD-IQ1_S, sparse NVMe reads, Engram, compressed attention and expert scheduling | Long-context correctness, host cache and multi-token verification |
| Common service | Loopback OpenAI API, model identity, token timing, cancellation, resource policy | One client contract, explicit engine capabilities and rejection of unsupported parameters |
| Evaluation | Frozen inputs, scorers, quality deltas, throughput and thermals | Same prompts and template per engine comparison, versioned reports |
| Persistent memory (planned) | Opt-in history, retrieval, summaries and deletion | Restart, isolation and deletion tests including derived summaries and indexes |

## Milestones

1. **Measured**. Linux Qwen CPU fusion, overlap, cache sweep and rank-4 stand-ins. Leave substitutions disabled.
2. **Baseline**. Execute the public pilot on the deployed Qwen service. Keep quality reports separate from throughput runs. Repeat after any simultaneous disk activity settles.
3. **Qwen**. Continue verification and routing experiments. Goal of 50 sustained decode tok/s, one user, with accuracy and first-token latency reported together. Retain the old profile on regression.
4. **DeepSeek**. [Full-model CUDA measurements](evaluation/deepseek-cuda.md) reached 1.775 tok/s versus 1.036 CPU. Prioritize hot experts in host memory, overlap storage reads and benchmark repeated prompts. Test 3–5 tok/s with exact execution and multi-token verification. Measure approximate Turbo-style candidates independently before considering deployment.
5. **Single-engine service**. Reuse HTTP and telemetry contracts when reference logits agree. Switching requires draining requests and releasing memory. Preserve model-specific chat templates and context limits. Never share KV across engines.
6. **Local persistence**. Apply explicit user retention settings. Retrieve only within the active user's project. Track source and age for recalled facts. Evaluate long-turn recall, deletions, contradictory updates, prompt cost and model switches. Keep ephemeral chat possible.

## Decision rules

Measure exact execution against the same quantized model. Separate quantization changes from runtime changes. Introduce approximations one at a time behind off-by-default flags. Record a negative result even when an optimization is discarded. Preserve matched control runs, raw per-question answers locally, public aggregate results and enough machine settings to reproduce them. Keep private prompts, models and caches outside version control.
