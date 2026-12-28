# Qwen4 renderer parity before inference

The isolated CPU harness at `f9d2b84` on base `289fa27` matched rendered UTF-8 bytes and every ordered token ID in 24 valid cases. Both handlers rejected all six invalid cases. This checks agreement within one source build. The installed alternating screen remains closed at zero generations after the missing route returned HTTP 404.

## Reproduce the CPU check

Use a clean checkout of the test branch with the local two-shard Qwen4 model. Verify the two shard SHA-256 values against [identity.json](identity.json). Both matched during the original check. Set `GGUF` to the first shard and keep its sibling alongside it. Run from the repository root with a fresh external build directory. The observed Linux toolchain used GCC 14.2, CMake 3.31.6 and Ninja 1.12.1.

```sh
build=$(mktemp -d)
cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_C_FLAGS_DEBUG="-O0 -g0" -DCMAKE_CXX_FLAGS_DEBUG="-O0 -g0" \
  -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DLLAMA_OPENSSL=OFF
cmake --build "$build" --target renderer-parity --parallel 3
OMP_NUM_THREADS=1 python3 scripts/q4/renderer_parity.py \
  "$build/bin/renderer-parity" "${GGUF:?set GGUF to the first local shard}"
python3 -m unittest discover -s scripts/q4 -p 'test_*.py'
```

The excluded target loads vocabulary and template metadata only. It starts no listener or inference worker. The test macro intercepts the chat task immediately before enqueue. Separate handler calls parse the same serialized request. The template response goes through the tokenizer with both special-token flags true. The harness compares the decoded prompt and token vector directly to the chat task. The Python report hashes the rendered bytes and signed little-endian 32-bit IDs separately. Keep stderr separate from the JSON report.

## Observations

| Fixture | Default tokens | Before user | Before thinking |
| --- | ---: | ---: | ---: |
| Unrelated reset | 33 | 13 | −1 |
| Item 17 | 570 | 13 | −1 |
| Item 34 | 570 | 13 | −1 |

For each fixture, both cache settings preserved bytes, IDs and boundary metadata across corresponding variants. Jinja was enabled with reasoning off and empty template kwargs. Omitted and explicit false thinking agreed. Boolean true and disabling the generation prompt each changed bytes and IDs relative to default. Both handlers rejected string-valued false. All 75 Python tests passed. The coordinator independently reproduced the same JSON report.

The template capability detector warned that neither string nor typed content was supported. The archived opener log also contains this warning. Every valid case retained the complete fixture text. The handlers share a parser, the test initializes synthetic server metadata, and the [digest pins](../../../scripts/q4/renderer_parity.py) came from this build. They detect future drift. Independent template correctness, installed binary parity, checkpoint reuse and latency remain open.

## CUDA feasibility from local files only

The existing Release Ninja cache records NVCC 12.8.93, GNU 14.2, architecture 75, native CPU tuning enabled, NCCL and OpenSSL disabled. The local toolkit contains NVCC, cicc, ptxas, fatbinary, nvlink, libdevice, CUDA headers, the driver link stub, runtime and cuBLAS libraries. The previous CUDA build cache and installed binary have incomplete source provenance. No CUDA configuration, compilation or launch was performed for this assessment.

An isolated build appears feasible. The CPU harness is excluded when CUDA is enabled and intercepts enqueue, so it cannot serve a latency test. For a future experiment, use a separate pinned worktree and empty build directory. Add a dedicated excluded executable linked to the ordinary server core with a target-private guard for registration of the existing template handler. Keep the interception macro off. Preserve loopback-only binding and leave default routes, installed binaries, libraries and launchers untouched. Verify the new executable resolves its own libraries and check route availability and rendering before any timed work. Results would apply only to that new build.
