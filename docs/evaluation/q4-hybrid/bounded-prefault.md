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

## Real kernel check

On Linux 6.12.122+deb13-amd64 with 4096-byte pages, the [kernel test](../../../scripts/q4/test_prefault_kernel.cpp) used a fresh 8,388,645-byte sparse temporary file per case. Three marker bytes at offsets 0, 4 MiB and EOF minus one made three pages resident before mapping. No cache drops. The wrappers forward every call to the kernel. All advice calls returned zero and all four mappings passed full byte comparisons. [Raw results](prefault-kernel.txt) include each range, return code and error.

| Requested prefix | Path | Explicit advice lengths in bytes | Resident pages | Present in mapping | Outside prefix, resident / present |
|---|---|---|---:|---:|---:|
| 4 MiB + 1 | Default | WILLNEED 4194305 | 2049 | 2049 | 1024 / 1024 |
| 4 MiB + 1 | Bounded | POPULATE_READ 4194304, 1 | 1026 | 1025 | 1 / 0 |
| Full | Default | WILLNEED 8388645 | 2049 | 2049 | 0 / 0 |
| Full | Bounded | POPULATE_READ 4194304, 4194304, 37 | 2049 | 2049 | 0 / 0 |

The default also requested MAP_POPULATE for the **entire mapping** in both cases. Its extra populated pages cannot be attributed to readahead alone. In the bounded partial case the one resident page beyond the prefix was already resident before the test. No additional outside pages were observed in this snapshot. Kernel readahead and fault-around behavior can vary. Explicit ranges come from the syscall wrappers, independent of these observations.

The test checks mincore residency and the present bit in /proc/self/pagemap before touching contents. It requires Linux headers and a kernel supporting MADV_POPULATE_READ, readable self pagemap and sufficient memory to keep these small prefixes present through the snapshot. Sparse files do not represent cold model I/O. This experiment establishes neither a time bound nor a change in driver contention.

```sh
g++ -std=c++17 -O0 -Wall -Wextra -ffunction-sections -fdata-sections -Isrc -Iinclude -Iggml/include -Ivendor \
    src/llama-mmap.cpp scripts/q4/test_prefault_kernel.cpp \
    -Wl,--gc-sections,--wrap=mmap,--wrap=madvise,--wrap=posix_madvise -o /tmp/test-prefault-kernel
/tmp/test-prefault-kernel
```
