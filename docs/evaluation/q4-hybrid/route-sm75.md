# Isolated SM75 template route build

This test checks whether the ordinary CUDA server can be linked with a template route in a separate executable. It leaves the stopped alternating experiment closed. It makes no claim about responses, runtime parity, checkpoint reuse or performance.

## Reproduce the compile and link check

Use a dedicated checkout of the test branch (base `b5baab2`), a fresh build directory and local CUDA 12.8.93. The observed Linux toolchain used GCC 14.2, CMake 3.31.6 and Ninja 1.12.1. Set `CUDA_HOME` to the toolkit root. The native CPU setting makes this build host-specific.

```sh
build=$(mktemp -d)
export CUDA_VISIBLE_DEVICES=""
cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DGGML_NATIVE=ON \
  -DGGML_CUDA_NCCL=OFF -DLLAMA_OPENSSL=OFF
timeout 2100 nice -n 12 ninja -C "$build" -j4 turing-route-test
readelf -d "$build/bin/turing-route-test"
readelf -d "$build/bin/libggml-cuda.so"
```

## Isolation checks

The generated Ninja graph omits the excluded executable from `server/all`. Only the test compilation of `server/main.cpp` defines `TURING_TEST_TEMPLATE_ROUTE`. Preprocessing both entry points with their actual compile flags yielded one POST registration for `/apply-template` in the test and zero in the default. Both use the ordinary model load, route metadata update and loopback-only HTTP initialization. The latter forces 127.0.0.1 and checks Host and Origin. No compilation defines the CPU harness interception macro `TURING_RENDERER_TEST`.

The compile database contains 139 CUDA translation units targeting compute_75 and sm_75. The existing CUDA buffer declarations in ggml-cuda.cu emitted three missing-field warnings for `is_host_addressable`. They were left unchanged.

## Link evidence

Ninja completed 438 steps in about 977 seconds. The test executable was present and the default executable was absent from the fresh build directory. Additional warnings were two sampler qualifier casts and a missing declaration for `common_speculative_n_max`. No binaries or logs are included here.

The following checks used the ELF interpreter's list mode without starting the program. Repeat on Linux x86-64 from a trusted directory.

```sh
/lib64/ld-linux-x86-64.so.2 --list "$build/bin/turing-route-test"
env -u LD_LIBRARY_PATH /lib64/ld-linux-x86-64.so.2 --list "$build/bin/turing-route-test"
```

* The executable RUNPATH was the isolated build's bin directory. Its direct project dependencies were llama-common, mtmd, llama, ggml and ggml-base. Both loader checks resolved those five plus ggml-cpu and ggml-cuda inside that directory.
* The CUDA backend needed ggml-base, libcudart.so.12, libcublas.so.12 and libcuda.so.1 alongside system libraries. Runtime, cuBLAS and cuBLASLt resolved from the toolkit. The link stub did not appear in loader resolution. The system driver resolved to libcuda.so.620.70.10.
* Six project libraries have a trailing empty RUNPATH component. ggml, ggml-cpu, llama, llama-common and mtmd list the build bin directory followed by an empty entry. ggml-cuda also lists the toolkit lib directory first. ggml-base has no RUNPATH. The empty entry can include the current directory in lookup. No installation or deployment was attempted.

The test executable SHA-256 was `3a0b29ef4c7e3dbb3adc4329e4903fc2fb1822fffb531a6a62dfd72cd9136903`. This identifies the local artifact built before committing the two source changes atop the base. Absolute build paths and embedded revision metadata can change hashes on rebuild. The compile and link phase involved no listener, model load or inference.

## Private renderer smoke test protocol

This protocol covers one start of the isolated executable. It is separate from the closed alternating experiment. Loading a CUDA model consumes resources even without generation. The server retains ordinary inference handlers, so restrict access and issue only the two POST types below.

1. Verify the executable and seven project library hashes against the reviewed build manifest and both GGUF shards against [identity.json](identity.json). Use absolute paths in the trusted build tree. Start from a newly created, empty, owner-only working directory. Keep logs and a random single-use key file in a separate private directory. Use a clean allowlisted environment without inherited loader, proxy or server settings. Repeat the loader list check there. Reject missing or unexpected libraries, stubs and installed project paths.
2. Claim the exclusive GPU lock and check AC, idle device, free memory, cooling, throttle counters, pressure and port availability under the existing safety limits. Use a single monitored process with a 260-second total deadline. Bind only 127.0.0.1 on port 1248. Pass `--no-lab --no-ui --no-warmup --api-key-file` with the private key path, omit metrics and use the reviewed Qwen4 model, CPU expert offload, PROJECT=0, Jinja, reasoning off, one slot, 2048 context, RAM cache off and two checkpoints. Never invoke the installed launcher.
3. Check readiness via the process log and socket ownership without probing public endpoints. Verify one listener on the exact loopback address owned by the test PID, lab disabled, authentication enabled, thinking off, expected flags and actual mapped paths and inodes. Require all seven project libraries from the isolated build, the expected toolkit and system driver, and both mapped shards. Stop before requests on any mismatch.
4. Use only direct authenticated loopback POSTs, with proxies and redirects disabled. Select the six default rows of [matrix()](../../../scripts/q4/renderer_parity.py) in order, reset and items 17 and 34 each with cache off and on. Send the exact body to `/apply-template`. Require HTTP 200, JSON and a string prompt containing the fixture. Hash the decoded prompt's UTF-8 bytes without normalization or trimming and compare to the first CPU pin for that fixture.
5. Send the returned string unchanged as `content` to `/tokenize` with both `add_special` and `parse_special` true. Require HTTP 200 and an ordered integer array, counts 33/570/570 by fixture and SHA-256 of concatenated signed little-endian int32 IDs equal to the second CPU pin. Require identical bytes and ID arrays across cache flags. Stop on the first failure, with no retries. At most 12 requests, no generation, lab, health, UI or other calls.
6. On every exit stop the owned process, verify port and compute PID release, remove the private key and release the lock. Check for zero completion launches and no unexpected activity. Report only aggregate comparisons, hashes, provenance and guard outcomes. Six passing pairs would establish renderer and tokenizer agreement with the pinned CPU fixtures on this build. They would leave live chat task construction, installed parity, checkpoint lineage and latency untested.

## Renderer smoke result

One isolated start under protocol `a199fb6` completed successfully. The executable identified above and its seven libraries matched the build hashes. Both model shards matched the evaluation manifest. The clean loader check and live device/inode checks before and after the requests agreed with the expected files. The process owned the single loopback listener on 127.0.0.1 port 1248. Authentication was enabled, lab and UI disabled, warmup disabled and thinking off. Key-exempt endpoints were left unqueried.

| Fixture | Cache flags | Exact rendered byte hashes | Exact ordered ID hashes | IDs per request |
| --- | --- | ---: | ---: | ---: |
| Reset | off, on | 2/2 | 2/2 | 33 |
| Item 17 | off, on | 2/2 | 2/2 | 570 |
| Item 34 | off, on | 2/2 | 2/2 | 570 |

All 12 authenticated POSTs returned HTTP 200. Each pair matched the [CPU pins](../../../scripts/q4/renderer_parity.py). For each fixture the two cache settings also produced identical bytes and ID arrays by direct comparison. No retries or completion launches occurred.

Across 38 guard samples the maximum CPU and GPU temperatures were 74 °C and 59.91 °C. The throttle counter stayed constant. Five-second memory and I/O PSI some percentages were 0.001% and 0.200% before startup, then 0.201% and 0.429% before the requests. Exit status was zero. The temporary key was removed and the port, compute PID and lock were released.

This establishes HTTP renderer and tokenizer agreement for these six inputs on the isolated build. No inference request tested live chat task creation, checkpoint survival or latency. The earlier installed-server screen remains closed at zero generations.
