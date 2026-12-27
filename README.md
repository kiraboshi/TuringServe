# TuringServe

A local GGUF inference server for Windows and Linux with an NVIDIA Turing GPU or a CPU. The project contains the llama.cpp and ggml sources, the sm_75 CUDA backend, and a native HTTP executable. It runs one model at a time. Clients use an OpenAI-compatible API at `http://127.0.0.1:1235/v1`.

[Engineering roadmap](docs/roadmap.md) · [DeepSeek evaluation](docs/evaluation/deepseek-cuda.md) · [DeepSeek development](deepseek/README.md)

## Run on Linux

Use Bash, a C++17 compiler, CMake 3.20 or newer, Ninja and Python 3.
For Debian 13, install the build tools with
`sudo apt install build-essential git cmake ninja-build python3 curl xz-utils`.
From the checkout, build and test on CPU first.

```bash
./scripts/build.sh cpu
ctest --test-dir build-cpu --output-on-failure
./scripts/serve.sh "/path/to/model.gguf"
```

Open <http://127.0.0.1:1235/> and run `python3 tests/smoke.py` in a second
terminal. The launcher looks for a model in its first argument, then
`TURINGSERVE_MODEL`, then a single absolute path in `model.local.txt`.
Use Linux paths, including for files on mounted Windows drives. Extra
server flags follow the model, for example `--port 1236 --no-ui --no-lab`.
Ctrl+C or SIGTERM shuts down the server.

### NVIDIA Turing on Linux

Check `nvidia-smi -L` first. GPU inference needs the NVIDIA driver and
`libcuda.so.1`. Nouveau cannot run CUDA. The compiler and driver are separate.
If you already have a compatible toolkit, set `CUDA_HOME` to its root or
put `nvcc` on PATH. Otherwise, on Debian 13 x86-64 with GCC 14, use the
optional installer below. It downloads about 1 GB of NVIDIA CUDA 12.8.1
components, checks each SHA-256 and extracts into a new directory. It
adjusts four math declarations in that private copy for glibc 2.41.
It leaves the system toolkit and driver alone.

```bash
export CUDA_HOME="$PWD/build/cuda-toolkit"
./scripts/setup-cuda.sh "$CUDA_HOME"  # only for a new toolkit
JOBS=6 ./scripts/build.sh cuda
ctest --test-dir build-cuda --output-on-failure
TURINGSERVE_BACKEND=cuda ./scripts/serve.sh "/path/to/model.gguf"
```

The Bash build wrapper uses the shared presets with separate output
directories `build-cpu` and `build-cuda`. The launcher selects CUDA when
the CUDA binary exists and `nvidia-smi -L` succeeds. Force either build with
`TURINGSERVE_BACKEND=cpu` or `TURINGSERVE_BACKEND=cuda`. Check
`/api/system` and the startup log for GPU detection and layer placement.
For the Qwen4 profile below, use PowerShell 7 on Linux with
`pwsh -File scripts/serve-qwen4.ps1` and both matching shards.
The Dory CUDA benchmark runs with `python3 scripts/benchmark.py /path/to/Dory.gguf`.

## Run on Windows

In PowerShell 7 from the project root, start a prebuilt server with a local model.

```powershell
.\scripts\serve.ps1 -Model "D:\Models\Dory2.0-4B-Q4_K_M.gguf"
```

The launcher also accepts `TURINGSERVE_MODEL` or a single absolute path in the ignored file `model.local.txt`. With either configured, run `.\scripts\serve.ps1` without arguments. Use Ctrl+C in the server terminal to stop it. No background service or startup task is installed.

The defaults are port 1235, one inference slot, a 4096-token context, Flash Attention, full GPU offload, and reasoning off. Use `-Context`, `-Port`, `-GpuLayers`, `-Alias`, or `-Reasoning on` to override them. Reduce context or GPU layers if your model exceeds VRAM. The default model ID is its filename without the final extension.

The listener accepts loopback IPv4 clients only (`--host` values other than loopback are rejected). When `webui/` is present, the server also serves the built-in TuringServe Web UI at `http://127.0.0.1:1235/` with streaming chat, Markdown/code rendering, live GPU VRAM and host RAM telemetry, sampling controls, a `/tokenize` inspector, and a Lab panel (pass `-NoUi` or `--no-ui` to run headless). Besides OpenAI-compatible routes, the server exposes `GET /props` (model and server properties), `GET /slots` (inference slot state), and `GET /api/system` (system telemetry and `config` flags including `ui_enabled` and `lab_enabled`).

By default no API key is set, so other applications on this computer can call protected endpoints. To require authentication, start `turing-serve.exe` directly with `--api-key-file <file>` (one key per line) or `--api-key <key>` (`scripts/serve.ps1` does not forward extra flags):

```powershell
.\build\bin\turing-serve.exe -m "D:\Models\Dory2.0-4B-Q4_K_M.gguf" --host 127.0.0.1 --port 1235 --api-key-file .\api-keys.txt
```

When a key is configured, `/health`, `/v1/models`, and static Web UI assets remain public; `/api/system`, `/v1/lab/*`, chat, and completions require `Authorization: Bearer <key>`. API keys are compared in constant time, startup logs an `authentication:` status line, and responses carry `X-Content-Type-Options: nosniff` plus `Content-Security-Policy` on HTML. Non-loopback `Host` headers and cross-origin browser `Origin` headers are rejected with `403`. Pass `--no-lab` to disable all `/v1/lab/*` routes. On shared or untrusted machines, use `--api-key-file` and/or `--no-lab`, since lab intervention and reset endpoints can mutate model behavior or clear KV state. No network listener for other devices is provided.

### Qwen4 on an 8 GB Turing GPU

For the two-shard Qwen4-35B-A3B `UD-Q2_K_XL` or `UD-Q4_K_M` quantizations, put
both GGUF files in `models/Qwen4-35B-A3B-<QUANT>/` and run
`.\scripts\serve-qwen4.ps1` from the project root (pass `-Quant UD-Q2_K_XL` or
`-Quant UD-Q4_K_M` to pick explicitly). The model ID is `Qwen4-35B-A3B`. This
launcher leaves the default model setting alone.

The profile uses a 2,048-token context, `q8_0` KV cache, up to 12 CPU threads,
and a 512-token microbatch, keeping `token_embd.weight` on CPU to stay cleanly
inside 8 GB WDDM VRAM. On `UD-Q2_K_XL`, it pins 13 expert blocks (`blk.0..12`)
on CUDA with pinned PCIe op-offload streaming enabled by default. On `UD-Q4_K_M`,
it pins 8 expert blocks (`blk.0..7`) with `--no-op-offload` by default (pass
`-LongPrefill` to enable pinned PCIe streaming for 512–1024+ token prompts).
Pass `-Mtp` to enable inline Qwen4 `blk.40.nextn` speculative decoding on GPU
(sets `LLAMA_QWEN4_RS=4` for the server process), or `-CpuExpertLayers` if VRAM
is tight. The profile also accepts `-Port`, `-Context`, `-Threads`, `-Quant`,
`-NumLayers` (default `40`, sets the layer range in the CPU-expert `-ot` regex),
and `-ExpertCacheMB` (`'0'` default, `'auto'`, `'stream'`, or a positive integer MB
string — see the environment table below). If `nvidia-smi` free VRAM cannot be read,
the launcher warns and falls back to heuristic block counts. Longer contexts require
additional memory. The first prompt can take longer while Windows reads expert
weights from disk.

### Neuron Laboratory

Neuron Laboratory (`/v1/lab/*`) provides live mechanistic interpretability on the loaded desktop model (CUDA or CPU): activation probes, Logit Lens, MoE router telemetry, neuron/head/expert ablation, directional steering, A/B compare, causal sweeps, and hard reset. Transactional probe/compare/sweep runs use a KV-preserving scratch context (up to 512 tokens) with `auto_restore` (on by default) so live chat KV state and prior settings are restored automatically.

It is enabled by default and serves the Web UI Lab tab (`webui/lab.js`). Python and MCP clients connect to `http://127.0.0.1:1235`:

```powershell
python -c "import sys; sys.path.insert(0, 'tools/neuron_lab'); from client import NeuronLabClient; print(NeuronLabClient().info()['model'])"
```

For MCP hosts, run `python tools/neuron_lab/mcp_server.py` as a stdio server with optional `TURINGSERVE_LAB_URL` (default `http://127.0.0.1:1235`) and `TURINGSERVE_API_KEY`. Both also read `api_key` / `base_url` constructor arguments and honor the legacy `MOBIINFER_LAB_URL` and `MOBIINFER_API_KEY` fallbacks.

Lab endpoints bind loopback only and inherit the server's Bearer key check. Use `--no-lab` to turn them off, or `--api-key-file` on untrusted local machines. Full protocol reference: [docs/neuron-laboratory-api.md](docs/neuron-laboratory-api.md); client, tool schemas, and MCP setup: [tools/neuron_lab/README.md](tools/neuron_lab/README.md).

## Connect a client

In another PowerShell window, discover the model and send a request.

```powershell
$base = 'http://127.0.0.1:1235'
Invoke-RestMethod "$base/health"
$id = (Invoke-RestMethod "$base/v1/models").data[0].id
$body = @{
    model = $id
    messages = @(@{ role = 'user'; content = 'Explain weight sharing in two sentences.' })
    max_tokens = 96
    temperature = 0
} | ConvertTo-Json -Depth 5
$reply = Invoke-RestMethod "$base/v1/chat/completions" -Method Post -ContentType application/json -Body $body
$reply.choices[0].message.content
```

Use `stream: true` in a JSON chat request for server-sent events. The server also exposes `POST /v1/completions`, `POST /v1/responses`, `POST /tokenize`, `POST /detokenize`, and `GET /metrics` with the launcher. If an API key is configured, pass `-Headers @{ Authorization = "Bearer <key>" }` to `Invoke-RestMethod`. For clients that require an API key field when authentication is off, a local placeholder is sufficient.

## Build on Windows

Use the Visual Studio x64 C++ build tools, Windows SDK, CMake and Ninja, and CUDA Toolkit 12.4. The build script locates MSVC via vswhere (importing `vcvars64` into the environment), prefers CUDA 12.4 and otherwise uses CUDA_PATH. The selected CUDA compiler must support sm_75.

```powershell
pwsh -File .\scripts\build.ps1 -Jobs 6
```

The script builds `turing-serve` plus the `test-neuron-lab` and `test-server-lab` C++ tests, and writes executables and runtime DLLs to `build\bin` (or `<BuildDir>\bin` when passing `-BuildDir <path>` to build on another drive; both `serve.ps1` and `serve-qwen4.ps1` also accept `-BuildDir <path>`). Keep the DLLs with the executables. The CUDA toolkit bin directory must be on PATH when running them directly; the launcher sets this for CUDA 12.4. Pass `-Test` to `scripts/build.ps1` to run `ctest` excluding label `cuda` and the Python unit tests after building.

The legacy Android/HTP MoE runtime library (`src/moe`, target `mobi_moe_runtime`) is controlled by `LLAMA_BUILD_MOBI_MOE_RUNTIME` and defaults to `OFF`; desktop builds do not need it.

### CMake presets

`CMakePresets.json` provides configure, build, and test presets as an alternative to `scripts/build.ps1`:

- `cpu-release`: build directory `build/cpu`, `GGML_CUDA=OFF`, `LLAMA_OPENSSL=OFF` (CPU-only build).
- `cuda-turing`: build directory `build/cuda`, `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=75`, `GGML_CUDA_GRAPHS=ON`, `LLAMA_OPENSSL=OFF`, with tests enabled.

```powershell
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
```

For the CUDA build, run `cmake --preset cuda-turing`, `cmake --build --preset cuda-turing`, and `ctest --preset cuda-turing`.

## Test and tune

### Qwen4 decode

On Linux the dedicated Bash launcher expects both UD-Q2_K_XL shards in
`models/Qwen4-35B-A3B-UD-Q2_K_XL/` or the directory named by
`TURINGSERVE_MODEL_DIR`. It serves one local slot on port 1236 with a
2048-token context. For the tested direct-transfer configuration, run

```bash
TURINGSERVE_Q4_PIN_MB=12900 TURINGSERVE_Q4_NAP_US=150 ./scripts/serve-qwen4.sh
```

The two options are off by default. Registering all 120 routed expert
matrices ties up 12,656 MiB of host memory until model unload. Unregistered
matrices use the original staging ring. The pause reduces CPU spinning
before the router readback. The CPU and GPU pacing targets are 92 and 84 °C
and do not enforce hard temperature limits.

On SM75, `TURINGSERVE_Q4_PROJECT=1` passes cache slots as kernel arguments.
Mode 2 also pairs compatible gate and up projections. Both preserve the
selected experts. On an 8 GiB RTX 2070 Super Max-Q, mode 2 reached 25.26
decode tok/s versus 24.99 for mode 0 over four consecutive 384-token
generations each. The small difference and higher sampled GPU energy per
token leave mode 0 as the default. To check the launch counters and compare
rollback logits with the server stopped, run

```bash
cmake --build build-cuda --target test-q4-rollback
scripts/q4/check-projections.sh build-cuda/bin/test-q4-rollback models/Qwen4*UD-Q2*/*00001-of*
```

With Qwen4-35B-A3B running on loopback, use the same input prompts and
sampling settings for each build. The benchmark takes the inference slot,
so let interactive requests finish first.

```bash
python3 scripts/bench-qwen4.py --port 1236 --rounds 2 > qwen4.csv
```

The first 20-token warmup is excluded. Each measured request uses greedy
decoding, no prompt reuse and a 96-token limit. Compare output hashes
across builds and divide total output tokens by total decode seconds.
Record the GPU temperature and keep model placement and context identical.
The CPU scheduler uses a shared queue for single-token IQ3_XXS, IQ3_S and
IQ4_XS expert projections with enough work to distribute. Run
`ctest --test-dir build-cuda -R moe-decode-cpu --output-on-failure`
to check these projections against the reference implementation.

#### Adaptive expert residency and temperature

For the 40-layer Qwen4-35B-A3B UD-Q2_K_XL on an 8 GiB Turing card, use
`TURINGSERVE_EXPERT_CACHE_MB=auto` and `TURINGSERVE_Q4_CACHE_LAYERS=40`.
Keep the expert weights in host memory and allow CUDA operation offload.
For example, append this override to a single-slot launch with all dense
layers on the GPU.

```bash
-ot 'token_embd\.weight=CPU,^blk\.[0-9]+\.ffn_(up|down|gate|gate_up)_exps\.weight$=CPU'
```

A value of 1 through 40 selects the first N eligible blocks. Unset the
layer variable for the original placement policy. The bounded cache uses
row-aligned offsets and favors recently reused matrices. Large prefill
batches use staging. Enable `TURINGSERVE_EXPERT_CACHE_STATS=1` for hits
and misses, or `TURINGSERVE_Q4_IO=1` for per-batch diagnostics. ID wait
includes outstanding work on the CUDA stream. Turn diagnostics off for
timing. Use `scripts/bench-qwen4.py --stream --draft-stats` for time to
first content and draft counts. Replay at least 392 tokens of recorded
continuation with `python3 scripts/q4/verification.py continuation.txt`.

Three independent, opt-in cache experiments apply with 40 eligible layers.
They do not change model weights or expert selection. Restart after changing
the environment. The regular cache remains the engine default.

* `TURINGSERVE_Q4_POOLS=1` partitions the VRAM budget by matrix size for
  UD-Q2_K_XL. Ten IQ3_XXS slots, three IQ3_S slots and two IQ4_XS slots
  per group match the distribution of matrices across the 40 blocks.
  Each pool has its own eviction list. Unsupported shapes use staging.
* `TURINGSERVE_Q4_SLABS=1` packs up to eight decode misses into the existing
  pinned buffers. Each matrix transfers as soon as its host copy completes.
  A single CUDA event protects the occupied portion of each 4 MiB buffer.
* `TURINGSERVE_Q4_ADMIT=48` reserves eight temporary slots per pool and
  admits a missed matrix to a full pool only on reuse within 48 single-row
  evaluations of that tensor. A bypassed matrix still runs normally. The
  range is 1–4096. Zero disables the filter. The I/O trace counts bypasses.

For a separate CUDA overlap trial on the same single-slot profile, set
`TURINGSERVE_Q4_CACHE_LAYERS=40`, `TURINGSERVE_Q4_POOLS=1` and
`TURINGSERVE_Q4_SLABS=1`. Keep the admission filter and routing bonus off.
Use `TURINGSERVE_Q4_DMA=0` for the original single stream, `1` to copy
misses on a nonblocking stream with a completion event before compute, or
`2` to also compute the contiguous cached prefix before the event wait.
This only applies to eight-route, one-token decode on the 256-expert model.
Prefill and multi-token verification retain the original path.

With `TURINGSERVE_Q4_IO=1`, the cumulative q4-dma report shows eligible
layer groups, transfer batches, split launches and CUDA event times. The
overlap counter intersects each grouped transfer interval with expert
compute intervals in the same layer. Intervals include gaps between
copies and kernel launches, so these counters do not measure hardware
utilization. Disable profiling before collecting wall-clock results.

Run `ctest --test-dir build-cuda -R q4-routing --output-on-failure` for
layout and admission tests. Use separate traced and untraced runs when
comparing throughput. Set the same `TURINGSERVE_EXPERT_CACHE_MB` in each
trial and check actual allocation in the log, since free VRAM caps it.

On Linux, `TURINGSERVE_CPU_TARGET_C` and `TURINGSERVE_GPU_TARGET_C`
enable soft decode pacing using x86 package temperature and NVML GPU 0.
Unset or zero disables a sensor. These targets cannot prevent throttling.
`TURINGSERVE_CUDA_BLOCKING=1` requests sleeping CUDA waits on SM75 and
blocking events for the pinned transfer ring.

#### Qwen4 research switches

All changes to routing are off by default. Use one model, one slot and
restart between experiments. The following modes are experimental.

* `TURINGSERVE_Q4_WIDE=1` allows cached SM75 MMVQ for up to eight rows
  on IQ3_S, IQ3_XXS and Q2_K with all 40 blocks eligible.
* `TURINGSERVE_Q4_ROUTE_BONUS` from 0 to 0.2 and
  `TURINGSERVE_Q4_PROTECT` from 5 through 7 (default 7) test a synchronous
  CPU routing policy on single-row softmax top-k. The bonus multiplies
  the probability range. All three matrices must be cached. The selected
  IDs gather original probabilities before normalization. Displaced mass
  is capped at 5% of the original top-eight sum. This mode changes model
  outputs and depends on request history. Keep it separate from speculation.
* For the CPU stand-in experiment use a hybrid placement, set
  `TURINGSERVE_Q4_CAPTURE` to an empty local directory and run
  `python3 scripts/q4/evaluate.py capture`. Treat activations as private.
  See `python3 scripts/q4/fit.py --help` for the offline fit. Restart with
  capture unset and `TURINGSERVE_Q4_STANDINS` pointing to the fitted directory.
  Use `python3 scripts/q4/evaluate.py quality` against both configurations.
  These substitutes have no work to replace in the all-CUDA cache profile.

#### Fused CPU expert experiment

Start the server with `TURINGSERVE_FUSE_EXPERTS=1` to try fused gate, up
and SwiGLU evaluation on the CPU. The switch is read at CPU initialization.
Leave it unset to use the existing separate projections. The fused kernel
targets a single 2048-element input shared across eight routed experts with
512 output rows and IQ3_XXS gate and up weights. It quantizes the input
once, keeps 32 rows of both projections on the worker stack, then writes
the activated output. Down projection and prefill use the existing kernels.
No weight conversion or additional model copy is required.

Run `ctest --test-dir build-cuda -R expert-swiglu-cpu --output-on-failure`
to compare against the reference, including per-expert inputs and a
two-token batch. For sustained comparisons keep GPU placement, context
and thread count constant and leave shared expert overlap disabled.

#### Experimental shared expert overlap

Set `TURINGSERVE_Q4_OVERLAP=1` before starting the server to try overlapping
the CUDA shared expert with CPU routed experts during Qwen4 single-token
decoding. Leave it unset for the default serial schedule. This experiment
uses the existing weights and requires no extra model copy. It helps only
when hidden GPU time exceeds the additional launch cost.

The scheduler submits the independent CUDA operations after copying the
router IDs and activations to the CPU. It waits for the routed output
before submitting the weighted reduction. It uses serial execution for
evaluation callbacks, multiple pipeline copies, extra split inputs, or
unrecognized graph layouts. Leave `GGML_CUDA_GRAPH_OPT` unset.

For a diagnostic run, set `LLAMA_Q4_IO_TIMING=1` and `Q4_SPLIT_PATH` to a
writable TSV path. A `CUDA-prefix` record shows early submission. Its time
measures host launch cost, not GPU duration. Disable tracing for benchmarks.
Use `--tokens 384` with the script above, alternate the launch order, and
monitor thermal throttling during sustained tests.

### General tests and Dory benchmark

Use Python 3 for the HTTP and benchmark scripts. Run `scripts/build.ps1 -Test`, or invoke CTest directly on a build tree configured with tests:

```powershell
ctest --test-dir build -LE cuda   # non-GPU tests (labels cuda and python mark suites)
ctest --test-dir build -L python  # Python Neuron Lab unit tests via CTest (python-neuron-lab)
python -m unittest discover -s tools/neuron_lab -v
```

CTest registers `delta-net-cpu` for the CPU backend, `test-neuron-lab` and `test-server-lab` as C++ tests, `python-neuron-lab` with label `python`, and `delta-net` with label `cuda` only when `GGML_CUDA` is enabled.

Run the smoke test against a live server started with the default launcher settings. If testing authentication, start `turing-serve.exe` with `--api-key-file` and pass the matching key (or set `TURINGSERVE_API_KEY`); `smoke.py` then also verifies auth enforcement and security headers. Stop the server before benchmarking to release VRAM.

```powershell
python tests/smoke.py --port 1235
python tests/smoke.py --port 1235 --api-key "my-secret-key"
.\build\bin\test-backend-ops.exe test -b CUDA0 -o GATED_DELTA_NET
python scripts/benchmark.py "D:\Models\Dory2.0-4B-Q4_K_M.gguf"
```

`tests/smoke.py` defaults to `--port 1235`. The benchmark compares the original expanded and compact Dory paths with CUDA Graphs enabled for both. It runs the pair in both orders and reports median tokens per second for three prompt lengths and 64-token generation.

Dory 2.0 with three updates per token and a 64×32 state uses compact prefill for multi-token batches. It reads grouped queries and keys, applies the gate on the first update, and emits one output after the third. Single-token generation keeps the original graph. For diagnosis, set `TURINGSERVE_EXPAND_GDP=1` before launching to restore the expanded prefill path. Remove the variable for the normal path. Leave `GGML_CUDA_DISABLE_GRAPHS` unset to use CUDA Graphs.

## Environment variables

| Variable | Default / values | Effect |
| --- | --- | --- |
| `TURINGSERVE_LAB_URL` | `http://127.0.0.1:1235` | Base URL used by Python client (when `base_url` omitted) and MCP server. |
| `TURINGSERVE_API_KEY` | unset | Bearer API key for Python client / MCP server; also read by `tests/smoke.py`. |
| `MOBIINFER_LAB_URL` / `MOBIINFER_API_KEY` | unset | Legacy fallbacks for the `TURINGSERVE_*` variables above (`TURINGSERVE_*` wins). |
| `TURINGSERVE_EXPERT_CACHE_MB` | `0` / unset | MoE expert streaming on CUDA: unset/`""`/`"0"` disables. Positive integer `N` enables host-weight expert streaming with an LRU VRAM cache budget of `N` MB (graph split direct-host `MUL_MAT_ID` enabled consistently). `"auto"` or negative integer uses free VRAM for the budget (reserving ~640 MB WDDM headroom plus staging). `"stream"` enables packed expert streaming with no LRU VRAM cache allocation while keeping static pinned GPU blocks resident. |
| `TURINGSERVE_EXPERT_CACHE_STATS` | unset (`1` enables) | Logs periodic MoE expert-cache hit-rate statistics. |
| `LLAMA_QWEN4_RS` | unset (`serve-qwen4.ps1 -Mtp` sets `4`) | Qwen4 recurrent-state rollback sequence count (`n_rs_seq`, bounded per-token ring). Unset/empty/`0`/negative keeps the normal full-checkpoint path. |
| `LLAMA_RESIDUAL_PROJ_PATH` | unset | Path to a `.safetensors` residual projection adapter loaded at model startup (enables residual projection steering). |
| `LLAMA_RESIDUAL_PROJ_SCALE` | `1.0` | Scale applied to the adapter in `LLAMA_RESIDUAL_PROJ_PATH` (must be a finite float). |
| `TURINGSERVE_EXPAND_GDP` | unset | Set `1` to restore the expanded Dory 2.0 prefill path for comparison. |
| `LLAMA_Q4_IO_TIMING` | unset (`1` enables) | Enables Q4 split I/O and split-path timing logging. |
| `Q4_SPLIT_PATH` | `q4-splits.tsv` on Windows | Output path for the split timing TSV log (defaults to `q4-splits.tsv` in the working directory on Windows). |
| `GGML_CUDA_DISABLE_GRAPHS` | unset | Disables CUDA Graphs when set; leave unset for normal use. |

## Source and licensing

The engine is a source snapshot from IPADS-SAI/Mobiinfer-Android at `dbe6fe2d` with local Windows, CUDA, and Dory 2.0 changes, including work based on `1f6cf0f1`. TuringServe adds the desktop entry point, build targets, compact DeltaProduct implementation and tests. No Android app, external worktree, or model weights are required to build it.

See [LICENSE](LICENSE), including its additional commercial-use terms, [third-party notices](THIRD_PARTY_NOTICES.md), [upstream provenance](UPSTREAM), and [the llama.cpp license](licenses/LICENSE-llamacpp). Model weights have separate terms.
