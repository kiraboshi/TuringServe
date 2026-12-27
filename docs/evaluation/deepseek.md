# DeepSeek V4.1 Flash 1214 CPU bring-up

[Verified full-model CPU and CUDA benchmarks](deepseek-cuda.md) include expert cache results, quality scores and reproduction commands.


**First text output passed on selected byte ranges.** The source model is the pinned Unsloth UD-IQ1_S split in [model.json](../../deepseek/model.json). Complete-file validation is tracked separately. The purpose of this run was to establish the full text pipeline while the 232.98 GB download was still in progress.

## Results

| Test | Observation |
|---|---|
| Raw prompt, The capital of France is | Generated token IDs 11111 and 16, decoding to a leading space followed by Paris. |
| Serial and six-token chunk | Both returned the same two IDs and printed top logits 19.3991 and 20.3125 |
| Chat, 2+2= | Generated IDs 22 and 1, the digit 4 followed by EOS. Input included the user, assistant and end-thinking markers. |
| Role marker and Unicode | Literal user role delimiters remained text. Multibyte script, emoji and whitespace cases passed. |
| Routing and attention | Tests covered selection bias, normalization, extreme softplus, 20-step Sinkhorn, mixing orientation, inverse rotations, sink contribution, causal masking, 128-slot eviction and synthetic top-512 ranking |
| Engram | 48/48 address matches and projected payload checks on the component fixture |
| CPU packed vs row-dequantized expert | Relative L2 of 1.572% at layer 0 and 1.426% at layer 20 for expert zero on embedding 123 |
| Independent block-zero NumPy check | Relative L2 of 0.577% over 20,480 residual values. Same six experts, last pair reversed in order. |
| Optional ggml resident weights | CPU backend retained two matrices under a 128 MiB budget and matched the BOS top token. CUDA-linked executable built. GPU inference not measured. |

## Evidence and limits

A temporary instrumented runner requested the exact missing ranges from the pinned model as experts were selected. It only used fixed public test prompts. Staged data included actual GGUF headers, dense weights, output projection, selected expert matrices, requested embeddings and Engram rows. The production decoder has no range-fetch hook. It replayed from local files with three CPU threads and tracing. A separate check matched all 920 layer routing records across the serial, chunked and chat replays against the acquisition traces and checked presence records for 7,378 distinct ranges totaling 21,077,711,984 bytes. Full SHA-256 verification requires the complete shards.

The serial and chunked geography replays took 10.87 s and 6.55 s total on one run each. The chat replay took 15.79 s. OS page cache warmth, background downloads and other workloads were uncontrolled. Each trial generated only two tokens. Do not use these timings as a sustained decode rate or as evidence of a prefill speedup.

Tests used floating-point KV storage, packed ggml dot products, all six selected experts, the shared expert and greedy decoding. No stand-ins or speculation. This is a correctness smoke test. It does not establish general answer quality, equivalence to the official full-precision model, long-context correctness or thermal stability.

## Reproduce after download

From the repository root run `deepseek/verify.sh`. Results of the initial automatic replay are written to build/deepseek/full-text-check.log. For an independent numerical check see [build and reference instructions](../../deepseek/README.md). The original partial-file fixture is disposable. Use all five verified files for subsequent evaluation.

Next collect full-file cold and warm timings, breakdowns of dense projection vs expert fault time, real sparse-index traces past position 512, and matched CUDA/CPU tests on an idle device. Only then run the [quality matrix](README.md) on the chosen deployment profile.
