# Linux model mapping experiment

Only the exact environment value `TURINGSERVE_BOUNDED_PREFAULT=1` selects the prototype. It applies to Linux model mappings in the process. No server, launcher or default configuration enables it. Test in isolation.

The hypothesis is that smaller prefault operations could reduce long telemetry gaps during loading. The previous stops occurred before the offload log marker. They do not identify the blocking call. This change limits each explicit prefault request to 4 MiB. It gives no deadline guarantee and does not limit kernel readahead, CUDA allocation, registration or total load time.

The loader retains a single read-only shared mapping at the original size and offset. With the hint enabled, it omits whole-file MAP_POPULATE and issues MADV_POPULATE_READ over the requested prefix, capped at file size. Chunk starts are page aligned. The final length may be partial. On the first failure, the failed range and remaining ranges receive bounded POSIX_MADV_WILLNEED advice. Builds without MADV_POPULATE_READ use that advice from the outset. A failed advice call leaves the remaining range to demand paging. Unusable page geometry selects the original mapping path. Zero prefetch and NUMA retain their prior behavior.

## Synthetic check

From the repository root on Linux with GNU ld and MADV_POPULATE_READ headers, run

```sh
g++ -std=c++17 -O0 -ffunction-sections -fdata-sections -Isrc -Iinclude -Iggml/include -Ivendor \
    src/llama-mmap.cpp scripts/q4/test_bounded_prefault.cpp \
    -Wl,--gc-sections,--wrap=mmap,--wrap=madvise,--wrap=posix_madvise -o /tmp/test-bounded-prefault
/tmp/test-bounded-prefault
```

All nine cases passed. The test maps a sparse temporary file with a 37-byte final page fragment. It checks the real mapping and sentinel byte, wraps advice calls to inspect ranges and inject failures, and covers the unset flag, an invalid value, no prefetch, NUMA, full and partial prefixes, an exact chunk boundary and both failure paths. This does not establish kernel prefault effectiveness or model behavior. Any future evaluation needs a separately fingerprinted build and the existing safety gates.
