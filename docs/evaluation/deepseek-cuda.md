# DeepSeek V4.1 Flash 1214 on an RTX 2070 Super Max-Q

All five [UD-IQ1_S shards](../../deepseek/model.json) passed SHA-256 verification. The full model passed the component checks, serial and chunked geography continuation and chat arithmetic regression. CPU and CUDA cache tests exercised IQ1_S and IQ2_XXS with forced eviction. The inference engine keeps all six routed experts and the shared expert in every layer.

## Sustained free generation

On the six-thread CPU run, 96 output tokens took 114.71 seconds including model setup. The same request with CUDA, 5,376 MiB dense residency, 384 MiB of expert cache and prefetch took 72.32 seconds. Decode improved 71% and total time fell 37%. Dense-only CUDA at 5,760 MiB was within 0.5% on decode. Start with dense-only for simplicity. Keep caching optional and leave streaming off.

| CPU threads | Dense MiB | Expert MiB | Other options | Decode tok/s | Last 16 tok/s | First step s | Total s | Disk MB/step | Expert hits |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | 0 | 0 | First CPU | 1.037 | 1.04 | 18.72 | 111.64 | 410 | — |
| 4 | 4608 | 0 | Dense | 1.578 | 1.53 | 13.77 | 77.29 | 361 | — |
| 4 | 4608 | 1024 | Cache | 1.598 | 1.32 | 14.86 | 80.12 | 367 | 22.6% |
| 4 | 4608 | 1024 | Prefetch | 1.616 | 1.69 | 14.11 | 78.11 | 365 | 22.6% |
| 4 | 4608 | 1024 | Prefetch and stream | 1.262 | 1.20 | 21.45 | 102.32 | 355 | 22.4% |
| 4 | 4608 | 0 | Prefetch | 1.508 | 1.49 | 14.04 | 82.22 | 363 | — |
| 4 | 0 | 0 | CPU repeat | 0.969 | 1.12 | 21.25 | 120.60 | 406 | — |
| 6 | 0 | 0 | CPU | 1.036 | 1.19 | 21.81 | 114.71 | 417 | — |
| 6 | 5760 | 0 | Dense | 1.767 | 1.44 | 17.63 | 75.05 | 365 | — |
| 6 | 5376 | 384 | Prefetch | 1.775 | 1.78 | 12.95 | 72.32 | 353 | 12.2% |

The benchmark asks for a stable merge sort in Python with detailed comments and a worked example. It uses 21 chat prompt tokens, eight-token prefill chunks, greedy decoding, 96 generated tokens, one sequence and a fresh process per row. Decode equals 95 divided by summed step times after the first prediction. The first step includes the prompt and first prediction. It excludes model initialization. Total time includes process launch, loading, generation and exit. Disk reads are Linux /proc/self/io read_bytes deltas after step one. Cache hits exclude admissions and prompt processing.

Hardware was an i7-10750H, 32 GB RAM, 8 GB mobile GPU and EDILOCA EN870 NVMe on Linux. Qwen and the voice service were paused. The download and verification finished before timing. The OS page cache was left intact, GPU graphs disabled, and OpenMP waiting passive. Runs appear in execution order. This is a one-prompt screen with one run per CUDA setting. The four-thread CPU repeat varied by 6.6%. Small speed differences need repetition. The two sweeps changed CPU threads and allocation together.

## Quality

All CPU generations were identical. CUDA first diverged from CPU at output token 42. CPU and GPU both correctly explained that taking the left element on ties preserves order. The two six-thread CUDA outputs agreed for all 96 tokens. The completion stopped near the imports, so this test provides no evidence of executable code correctness.

A separate test fed the same gold prefix to each engine at each position. Targets were a factorial implementation (42 tokens), arithmetic (2), geography (2) and JSON sorting (8). Arithmetic and JSON include EOS. Lower mean negative log likelihood is better. Aggregate by token, so Python dominates. The concatenated teacher-forced predictions in the logs are diagnostic and cannot be read as independent generated answers.

| Threads | Configuration | Reference matches | Agreement with CPU | Mean NLL |
|---:|---|---:|---:|---:|
| 4 | CPU | 49/54 | 54/54 | 0.27515 |
| 4 | Dense | 49/54 | 54/54 | 0.29133 |
| 4 | Cache and prefetch | 49/54 | 54/54 | 0.29749 |
| 4 | Prefetch and stream | 49/54 | 54/54 | 0.28720 |
| 6 | Dense | 49/54 | 54/54 | 0.29045 |
| 6 | Cache and prefetch | 49/54 | 54/54 | 0.27840 |

Each scored 38/42 on Python, 2/2 on arithmetic, 2/2 on geography and 7/8 on JSON. The six-thread cached configuration increased NLL by 0.00326 nats/token relative to CPU. The quality reference used four CPU threads. The sample is small and does not prove equivalence. GPU samples peaked at 71.75 °C and 6,918 MiB in use across the two sweeps. No expert admission or staging failures were recorded.

## LocalMaxxer and next steps

[LocalMaxxer's published table](https://github.com/LocalMaxxer/LocalMaxxer/blob/9e79fe7884d0c8d0e74fcb51e85db691d7022f88/README.md#L117-L125) reports 1–3 tok/s with Turbo off and 15–20 for normal Turbo. The best observed rate sits inside the former range and reaches 9–12% of the latter. These are vendor numbers from a different setup. We did not run their engine. Their [Turbo configuration](https://github.com/LocalMaxxer/LocalMaxxer/blob/9e79fe7884d0c8d0e74fcb51e85db691d7022f88/engine/src/deepseek/mod.rs#L112-L122) loads a drafter and [rank-four expert replacements](https://github.com/LocalMaxxer/LocalMaxxer/blob/9e79fe7884d0c8d0e74fcb51e85db691d7022f88/engine/src/deepseek/standin.rs#L8-L16).

At the measured 353 MB per step, 15 tok/s would require roughly 5.3 GB/s of process-attributed disk reads if locality stayed the same. Streaming transferred 157 GB of expert misses over the entire prompt and completion. Prioritize a bounded host cache of frequently used experts and overlapping NVMe reads with computation. Measure host misses, read amplification and GPU wait time on repeated, varied prompts. Then test multi-token verification with a draft model and rollback against the exact baseline. Evaluate approximate replacements separately on held-out prompts. The current results cannot establish general quality or long-context accuracy.

## Reproduction

From the TuringServe root with the [two binaries and tokenizer](../../deepseek/README.md) ready, run the following on an idle machine using fresh output paths.

```bash
py=build/deepseek/venv/bin/python
"$py" deepseek/benchmark.py --cases code --arms cpu dense cache combined stream denseprefetch cpu --output speed.jsonl
"$py" deepseek/benchmark.py --cases python math capital format --arms cpu dense combined stream --output quality.jsonl
"$py" deepseek/benchmark.py --threads 6 --dense 5376 --cache 384 --cases code --arms cpu maxdense combined --output tuned.jsonl
"$py" deepseek/benchmark.py --threads 6 --dense 5376 --cache 384 --cases python math capital format --arms maxdense combined --output tuned-quality.jsonl
```

The [raw runs](deepseek-runs/) include prompt and output IDs, step times, NLL, cumulative disk and cache counters, and GPU samples at five-second intervals. The maxdense arm spends both budgets on dense weights.
