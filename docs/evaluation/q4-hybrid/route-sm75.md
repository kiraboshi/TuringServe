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
* The backend RUNPATH contained the toolkit lib directory, the build bin directory and a trailing empty component. Use a trusted working directory for these local artifacts. No installation or deployment was attempted.

The test executable SHA-256 was `3a0b29ef4c7e3dbb3adc4329e4903fc2fb1822fffb531a6a62dfd72cd9136903`. This identifies the local artifact built before committing the two source changes atop the base. Absolute build paths and embedded revision metadata can change hashes on rebuild. No HTTP listener, model load, GPU inference or benchmark was run.
