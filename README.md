# TuringServe

A local GGUF inference server for Windows on an NVIDIA Turing GPU. The project contains the llama.cpp and ggml sources, the sm_75 CUDA backend, and a native HTTP executable. It runs one model at a time. Clients use an OpenAI-compatible API at `http://127.0.0.1:1235/v1`.

## Run

In PowerShell 7 from the project root, start a prebuilt server with a local model.

```powershell
.\scripts\serve.ps1 -Model "D:\Models\Dory2.0-4B-Q4_K_M.gguf"
```

The launcher also accepts `TURINGSERVE_MODEL` or a single absolute path in the ignored file `model.local.txt`. With either configured, run `.\scripts\serve.ps1` without arguments. Use Ctrl+C in the server terminal to stop it. No background service or startup task is installed.

The defaults are port 1235, one inference slot, a 4096-token context, Flash Attention, full GPU offload, and reasoning off. Use `-Context`, `-Port`, `-GpuLayers`, `-Alias`, or `-Reasoning on` to override them. Reduce context or GPU layers if your model exceeds VRAM. The default model ID is its filename without the final extension.

The listener accepts local IPv4 clients only. Other applications on this computer can access it without a key by default. The native executable supports `--api-key-file`. No model management UI, upstream proxy, or network listener for other devices is provided.

### Qwen4 on an 8 GB Turing GPU

For the two-shard Qwen4-35B-A3B UD-Q4_K_M quantization, put both original
GGUF files in `models/Qwen4-35B-A3B-UD-Q4_K_M/` and run
`.\scripts\serve-qwen4.ps1` from the project root. The model ID is
`Qwen4-35B-A3B`. This launcher leaves the default model setting alone.

The profile uses a 2,048-token context, six CPU threads and a 256-token
microbatch. It places the first eight blocks' routed experts on the GPU and
memory-maps the others on the CPU. This placement is specific to the tensor
sizes in this quantization. Close GPU-heavy applications if VRAM is tight, or
use `-CpuExpertLayers 35` to keep the first 35 blocks' experts on the CPU
instead. The profile also accepts `-Port` and `-Context`. Longer contexts
require additional memory. The first prompt can take longer while Windows
reads expert weights from disk.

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

Use `stream: true` in a JSON chat request for server-sent events. The server also exposes `POST /v1/completions`, `POST /v1/responses`, `POST /tokenize`, `POST /detokenize`, and `GET /metrics` with the launcher. For clients that require an API key field when authentication is off, a local placeholder is sufficient.

## Build from source

Use the Visual Studio x64 C++ build tools, Windows SDK, CMake and Ninja, and CUDA Toolkit 12.4. The build script locates MSVC via vswhere, prefers CUDA 12.4 and otherwise uses CUDA_PATH. The selected CUDA compiler must support sm_75.

```powershell
pwsh -File .\scripts\build.ps1 -Jobs 6
```

Executables and runtime libraries are written to `build\bin`. Keep the DLLs with the executables. The CUDA toolkit bin directory must be on PATH when running them directly. The launcher sets this for CUDA 12.4.

## Test and tune

Use Python 3 for the HTTP and benchmark scripts. Run the smoke test against a live server started with the default launcher settings. Stop the server before benchmarking to release VRAM.

```powershell
python tests/smoke.py
.\build\bin\test-backend-ops.exe test -b CUDA0 -o GATED_DELTA_NET
python scripts/benchmark.py "D:\Models\Dory2.0-4B-Q4_K_M.gguf"
```

The benchmark compares the original expanded and compact Dory paths with CUDA Graphs enabled for both. It runs the pair in both orders and reports median tokens per second for three prompt lengths and 64-token generation.

Dory 2.0 with three updates per token and a 64×32 state uses compact prefill for multi-token batches. It reads grouped queries and keys, applies the gate on the first update, and emits one output after the third. Single-token generation keeps the original graph. For diagnosis, set `TURINGSERVE_EXPAND_GDP=1` before launching to restore the expanded prefill path. Remove the variable for the normal path. Leave `GGML_CUDA_DISABLE_GRAPHS` unset to use CUDA Graphs.

## Source and licensing

The engine is a source snapshot from IPADS-SAI/Mobiinfer-Android at `dbe6fe2d` with local Windows, CUDA, and Dory 2.0 changes, including work based on `1f6cf0f1`. TuringServe adds the desktop entry point, build targets, compact DeltaProduct implementation and tests. No Android app, external worktree, or model weights are required to build it.

See [LICENSE](LICENSE), including its additional commercial-use terms, [third-party notices](THIRD_PARTY_NOTICES.md), and [the llama.cpp license](licenses/LICENSE-llamacpp). Model weights have separate terms.
