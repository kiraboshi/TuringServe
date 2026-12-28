# Prefill handoff

Branch `test/codex-prefill-staging`. Run commands from the repository root. The offline tools need no server or GPU.

## Ready offline

* [Print three lookup bodies](../../../scripts/q4/opener_example.py) with `python3 scripts/q4/opener_example.py lookups`. The [48-row example](opener-replay.md#opt-in-offline-example-for-48-rows) keeps reset and control separate. It assumes one exclusive slot and two checkpoints. Only the first lookup disables prompt reuse.
* [Reproduce the comparison](../../../scripts/q4/opener_replay.py) with `python3 scripts/q4/opener_replay.py docs/evaluation/q4-hybrid`. The [two archived orders](opener-replay.md#matched-policy-comparison) saved 858 evaluated tokens and 5.43–5.46 seconds of client wall time across two 48-row follow-ups versus always-on reuse. The [unrelated control](opener-replay.md#where-it-loses) slowed down. Keep this policy opt-in.
* [Cold batch evidence](prefill-review.md) separately favors physical batch 128 over 64 in four pressure-qualified pairs with one checkpoint. Keep that comparison separate from the two-checkpoint opener results.
* [Check an existing capture](staging-capture.md#offline-two-request-check) with the [two-request validator](../../../scripts/q4/validate_capture.py). Structural validity and pressure eligibility are separate checks. The old project2 archive lacks staging records and its warmup exceeded the memory pressure limit.

## Diagnostic build and open questions

Start with the [installed-profile differences](staging-capture.md#remaining-differences-from-the-installed-profile) before planning a live capture.

The [trace switch](prefill-review.md#opt-in-staging-diagnostic-on-the-test-branch) defaults off. The [SM75 build check](prefill-review.md#sm75-compile-check) compiled one CUDA translation unit in both configurations. The [backend](prefill-review.md#isolated-sm75-backend-link) and [server links](prefill-review.md#isolated-server-link) passed in both configurations with reused objects. A clean full build, runtime capture and speed effects remain unverified. [Synthetic bounds](prefill-review.md#how-often-could-full-streaming-have-occurred) permit 0–13 full layers. [Gap counters](prefill-review.md#internal-gap-counters) cannot establish a speedup. Any future measurement needs the [capture protocol](staging-capture.md) and [benchmark review](benchmark-review.md).

## Clean paired builds and schema 2

**Future recipe, checked against existing plans only.** Use one clean Linux checkout, Bash, Python 3.9+, Git, GNU readelf, CMake, Ninja and a compatible host compiler. Put one CUDA toolkit on PATH for both builds (the recorded NVCC was 12.8.93). Choose a private, writable scratch parent outside the checkout with no spaces in its path. Keep both builds and the manifest private because search paths can disclose local directories.

For capacity planning, two existing SM75 trees occupied 203 and 208 MiB each. Allow roughly 410 MiB for the pair plus temporary files, logs and headroom. The donor Ninja log's last recorded durations for the 420 server object files summed to 136.6 minutes, including 106.1 for CUDA. Doubling gives about 4.6 hours of accumulated compilation work for two arms. Parallel contention affected those timings. Clean serial elapsed time and peak storage are unknown. The 12–13 second single-object checks do not estimate a full build.

Run from the repository root. Set TMPDIR to the chosen scratch parent. This builds only the server target and its dependencies. It never starts the server.

```bash
set -euo pipefail
umask 077
src=$(pwd -P)
test -z "$(git status --porcelain)"
pair=$(mktemp -d "${TMPDIR:?set TMPDIR outside the checkout}/q4-pair.XXXXXXXX")
pair=$(cd "$pair" && pwd -P)
printf 'Private pair directory %s\n' "$pair"
export CUDA_VISIBLE_DEVICES=""
cat > "$pair/paths.cmake" <<'CMAKE'
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  function(q4_local_paths)
    get_filename_component(cuda_dir "${CUDA_CUDART}" DIRECTORY)
    if(NOT EXISTS "${CUDA_CUDART}" OR cuda_dir MATCHES "/stubs$")
      message(FATAL_ERROR "Expected a real CUDA runtime library")
    endif()
    set_property(TARGET ggml-cuda APPEND PROPERTY INSTALL_RPATH "${cuda_dir}")
  endfunction()
  cmake_language(DEFER CALL q4_local_paths)
endif()
CMAKE
for mode in OFF ON; do
  cmake -S "$src" -B "$pair/$mode" -G Ninja \
    -DCMAKE_PROJECT_INCLUDE="$pair/paths.cmake" -DCMAKE_SKIP_INSTALL_RULES=ON \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN' \
    -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=OFF \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_CUDA_ARCHITECTURES=75 -DBUILD_SHARED_LIBS=ON \
    -DGGML_BACKEND_DL=OFF -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON \
    -DGGML_CUDA_NCCL=OFF -DGGML_CUDA_Q4_STAGE_TRACE="$mode" \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF
done
python3 scripts/q4/stage_plan.py "$src" "$pair/OFF" "$pair/ON"
for mode in OFF ON; do
  ninja -C "$pair/$mode" -j1 bin/turing-serve
done
check=(python3 scripts/q4/stage_manifest.py "$src" "$pair/OFF" "$pair/ON")
"${check[@]}" > "$pair/pair.json"
"${check[@]}" --verify "$pair/pair.json" > /dev/null
python3 - "$pair/pair.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    manifest = json.load(f)
for arm in ("off", "on"):
    for warning in manifest[arm]["warnings"]:
        print(arm, warning)
PY
```

The [pre-build check](../../../scripts/q4/stage_plan.py) queries Ninja commands and targets without building. It expects the eight Linux outputs and exact CMake quoting in this recipe, with no install targets or scripts. It compares normalized compiler arguments across arms. Stop on unexpected paths, missing outputs or different flags. Regenerate in fresh directories after correcting the configuration.

The [post-build checker](../../../scripts/q4/stage_manifest.py) records the Git revision, cache and normalized compile-plan hashes, object hashes and the server, registry, CUDA backend and base library records. It checks the ELF dependency chain, marker isolation, Ninja dependencies and link freshness including every CUDA object. The [regressions](../../../scripts/q4/test_stage_manifest.py) cover stale and mixed inputs. Keep the original schema 2 JSON unchanged. Repeat only the `--verify` command in the same shell to detect drift. A mismatch needs investigation before replacing the baseline.

* **Paths.** Each file lists ordered RPATH or RUNPATH components. The checker recognizes the local bin directory including `$ORIGIN` and external library directories derived from existing CMake FILEPATH entries for CUDA_CUDART, CUDA_cudart_LIBRARY, CUDA_cublas_LIBRARY and CUDA_cublasLt_LIBRARY. Check that both arms point to the intended toolkit. A driver stub is for linking only. Investigate foreign, relative or unrecognized paths and correct the build configuration before retrying in fresh directories.
* **Warnings.** Empty components can search the working directory. Schema 2 reports their zero-based positions even when verification succeeds. The donor registry and backend each had a trailing empty entry. Hold live use until the search paths are reviewed and corrected. Check the final artifacts again after any change.
* **Limits.** Two scratch configurations generated the recipe’s server plans and all 420 compile commands agreed after normalizing build paths and the trace define. Neither scratch plan was built. Static checks cannot certify compiler provenance, runtime loader selection, trace emission, pressure eligibility or performance. The [capture protocol](staging-capture.md) still applies separately.

### Why override the build search path?

The original generated install scripts recorded an OLD_RPATH ending in a colon and an empty NEW_RPATH for the registry and CUDA backend. The trailing separator was already present in the generated link arguments. It is consistent with CMake reserving room for install-time path rewriting. Enabling CMAKE_BUILD_RPATH_USE_ORIGIN and skipping install rules together still left six trailing separators in the eight server-chain outputs.

For these disposable builds, the recipe uses the install path at link time and disables installation rules. CMake 3.31.6 warned that install rules had been specified and skipped, as intended. The single quotes preserve literal `$ORIGIN`. The deferred hook runs after target creation and appends the directory of the configured CUDA runtime only to ggml-cuda. Keep the private bin directory free of unrelated libraries. Never use these settings to package or install a server.

**Offline validation.** Both trace plans yielded seven origin-only paths and one origin followed by the toolkit library directory. For each plan, passing each of the eight generated path arguments to a minimal scratch shared-library link produced the expected GNU readelf RUNPATH with no empty fields or driver stub paths. Schema 2 classified those fields as local or toolkit. These probes tested linker arguments only. No TuringServe targets were built and no probe libraries were loaded. Inspect the final pair before relying on these results.

## Offline tests

Run the [example](../../../scripts/q4/test_opener_example.py), [replay](../../../scripts/q4/test_opener_replay.py) and [capture](../../../scripts/q4/test_validate_capture.py) regressions with the full Python suite. Compile the [host counter test](../../../scripts/q4/test_stage_trace.cpp) separately.

```sh
python3 -m unittest discover -s scripts/q4 -p 'test_*.py'
(
  set -e
  tmp=$(mktemp -d)
  trap 'rm -f "$tmp/check" && rmdir "$tmp"' EXIT
  c++ -std=c++17 -Wall -Wextra -Werror -Iggml/src scripts/q4/test_stage_trace.cpp -o "$tmp/check"
  "$tmp/check"
)
```
