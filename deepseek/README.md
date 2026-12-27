# TuringServe-DeepSeek

[Verified full-model CPU and CUDA benchmarks](../docs/evaluation/deepseek-cuda.md) include expert cache results, quality scores and reproduction commands.


A standalone Linux decoder for the [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) text model. The default path uses ggml CPU kernels and file-backed weights. It runs greedy single-turn chat or raw continuation. This target is opt-in and does not change Qwen or start a server.

## Run in the existing Linux checkout

Run from the TuringServe root after the five shards have finished download and verification.

```bash
deepseek/run.sh --prefill 4 -n 8 '2+2='
deepseek/run.sh --raw --prefill 6 -n 2 'The capital of France is'
```

The launcher writes text to stdout and per-step timings to stderr. It also accepts stdin. Use --ids-only to inspect formatting without the weights. No network requests are made by generation. The Python adapter uses a pinned tokenizer from the model publisher and follows the text-only non-thinking user template. Literal role markers in the user text are encoded as ordinary text. The native CLI also accepts numeric token IDs directly.

## Rebuild on Linux

Requires Python 3.11+, curl, CMake, Ninja and a C++17 compiler. On this development machine use `source ../env.sh` before configuring to select its local build tools.

```bash
cmake -S . -B build/deepseek -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build build/deepseek --target turingserve-deepseek test-deepseek -j 2
python3 -m venv build/deepseek/venv
build/deepseek/venv/bin/python -m pip install -r deepseek/requirements.txt
build/deepseek/venv/bin/python deepseek/generate.py --fetch-tokenizer
python3 deepseek/fetch.py
deepseek/verify.sh
```

The [pinned Unsloth model](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f/UD-IQ1_S) takes 232,979,612,925 bytes plus 12 GiB of reserved headroom. The downloader locks the destination, resumes .part files and checks length and SHA-256 against [model.json](model.json) before atomic rename. Rerun to resume or reverify. Only load trusted files. Do not modify the backing weights during inference.

The initial development download uses transient systemd user units. Check their logs with the following command.

```bash
journalctl --user -u turing-deepseek-fetch -u turing-deepseek-verify -u turing-deepseek-text-check -n 30
```

The last two jobs check component norms and then the full serial, chunked and chat regressions. See build/deepseek/full-model-check.json and build/deepseek/full-text-check.log. A reboot or ending the user session may interrupt these jobs. Resume with fetch.py and run verify.sh as needed.

## Inference path

- [Model loader](model.hpp) validates split numbering, tensor extents, layer plan, dimensions and vocabulary. Read-only mapping reserves virtual address space. Only touched pages need physical memory. Engram fetches 48 IQ4_NL rows per token from the 110.6 GB table.
- [Decoder](decode.hpp) expands the embedding into four residual streams, applies Engram gates at blocks 1 and 14, and performs 20 Sinkhorn iterations per hyper-connection mix. Each pre-mix is used by the following sublayer.
- Each of 40 layers uses rotary attention, a sink and a 128-token sliding cache. Source layers 2, 8 and 14 compress pairs of tokens. Layer 20 publishes a compressed row per token. Index sources select the best 512 completed rows once necessary. Indexing and KV values are kept as floats. This differs from the publisher's FP8/FP4 activation simulation.
- A bias selects six routed experts from 384. The unbiased square-root softplus scores set their weights. Each selected expert and the shared expert runs clipped SwiGLU. The default path evaluates all selected experts locally. Stand-ins and drafting require explicit flags.
- --prefill 1 is the serial default. Values 2–16 process prompt chunks in layer-major order through position 512. Each row sees only the compressed groups completed at that position. Later positions use serial evaluation. The 16,384-token combined limit keeps all candidate blocks eligible. Sparse selection has synthetic tests only. Long-context quality and speed remain unverified.
- --threads controls CPU parallelism. --offload-mib requests experimental CUDA0 residency for selected dense projections via [ggml](offload.hpp). It requires a CUDA-linked build, a free device budget and another 1 GiB headroom. This is a weight budget, not a total VRAM limit. The host coordinates activations, routing and cache management. Routed misses use the CPU unless streaming is enabled. Leave this off for the baseline.
- Set TS_DS_TRACE=1 to record router IDs and residual norms. Treat traces and local prompts as private. Disable tracing when measuring throughput. The first step includes all prefill time, and the timer excludes model construction. For a dedicated CUDA-linked build configure a separate directory with -DGGML_CUDA=ON and -DCMAKE_CUDA_ARCHITECTURES=75, build the same target and pass its path via --binary.

## Verification

Run build/deepseek/bin/test-deepseek without weights for deterministic numerical and cache tests. Passing the model directory also compares packed CPU dots against row-by-row dequantization. For an independent block-zero calculation, install numpy and gguf==0.19.0 into a separate environment and run deepseek/reference_block.py with that interpreter. See [measured results](../docs/evaluation/deepseek.md).

The [official model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py) and [encoding reference](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py) informed the implementation. See [DeepSeek notice](DeepSeek-LICENSE) and [LocalMaxxer notice](LocalMaxxer-LICENSE) for the [Engram reference](https://github.com/LocalMaxxer/LocalMaxxer/blob/9e79fe7884d0c8d0e74fcb51e85db691d7022f88/engine/src/deepseek/engram.rs). Model licensing is separate.

## CUDA and expert reuse

Use a CUDA-linked build of the same CMake target. On this host the test executable is build/deepseek/bin/turingserve-deepseek-cuda. To reproduce in a separate build tree, configure the CPU command above with -B build/deepseek-gpu -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 and build both DeepSeek targets there. Point --binary or the benchmark's --cuda at build/deepseek-gpu/bin/turingserve-deepseek.

```bash
export GGML_CUDA_DISABLE_GRAPHS=1
deepseek/run.sh --binary build/deepseek/bin/turingserve-deepseek-cuda \
  --offload-mib 4608 --expert-mib 1024 --prefetch --prefill 8 -n 32 'What is recursion?'
build/deepseek/venv/bin/python deepseek/benchmark.py --output build/deepseek/trial.jsonl \
  --arms cpu dense cache combined stream --tokens 96
```

Dense offload includes the eight independent output groups. The extra --expert-mib budget covers the three quantized projections per resident (layer, expert) and their backend input and output tensors. An expert becomes eligible on its second request. When space is tight an incoming expert must be more frequent than the victim. Ties among victims evict the least recently used first. Counts halve every 7,680 lookups. The cache starts empty for every invocation. Linux still manages the host file cache. --prefetch requests the six selected experts' missing pages immediately after routing. --stream reserves 16 MiB within the expert budget for reusable GPU buffers on misses. CUDA transfers and graph evaluation are synchronous. No cache path changes router weights or drops an expert. Different kernels can still alter logits and future routing.

The benchmark records one JSON line per run. The code task uses unconstrained greedy generation up to the limit or EOS. Throughput excludes startup, prompt processing and the first prediction. Other tasks score predetermined targets under teacher forcing. Their top choices are conditional on the reference prefix, so their concatenation is not free-running text. NLL uses natural logs. Exact formatting and EOS matter. These are small regression probes. They do not measure general coding or reasoning ability.

Use TS_DS_TEST_DEVICE=CUDA0 with a CUDA build of test-deepseek and the model directory to check expert replacement on real weights. TS_DS_TEST_DEVICE=CPU exercises the same graph cache on the host. The extra 1 GiB headroom check leaves room for backend overhead. Other workloads can still exhaust VRAM. Always run device tests on an idle GPU.

## Experimental options

The CPU expert cache uses --host-mib and concurrent storage reads use --readers (1–8). Run the Python environment's interpreter on deepseek/auxiliary.py to download and checksum the optional LocalMaxxer assets. Use --replace 1 to approximate one of six routed experts per layer, or --draft 2 to propose up to two tokens for verification. Both are disabled by default. Expert replacement can change answers. The linked CPU and CUDA measurements predate these experiments.
