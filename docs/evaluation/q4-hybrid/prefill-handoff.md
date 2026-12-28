# Prefill handoff

Branch `test/codex-prefill-staging`. Run commands from the repository root. The offline tools need no server or GPU.

## Ready offline

* [Print three lookup bodies](../../../scripts/q4/opener_example.py) with `python3 scripts/q4/opener_example.py lookups`. The [48-row example](opener-replay.md#opt-in-offline-example-for-48-rows) keeps reset and control separate. It assumes one exclusive slot and two checkpoints. Only the first lookup disables prompt reuse.
* [Reproduce the comparison](../../../scripts/q4/opener_replay.py) with `python3 scripts/q4/opener_replay.py docs/evaluation/q4-hybrid`. The [two archived orders](opener-replay.md#matched-policy-comparison) saved 858 evaluated tokens and 5.43–5.46 seconds of client wall time across two 48-row follow-ups versus always-on reuse. The [unrelated control](opener-replay.md#where-it-loses) slowed down. Keep this policy opt-in.
* [Cold batch evidence](prefill-review.md) separately favors physical batch 128 over 64 in four pressure-qualified pairs with one checkpoint. Keep that comparison separate from the two-checkpoint opener results.
* [Check an existing capture](staging-capture.md#offline-two-request-check) with the [two-request validator](../../../scripts/q4/validate_capture.py). Structural validity and pressure eligibility are separate checks. The old project2 archive lacks staging records and its warmup exceeded the memory pressure limit.

## Diagnostic build and open questions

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
for mode in OFF ON; do
  cmake -S "$src" -B "$pair/$mode" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_CUDA_ARCHITECTURES=75 -DBUILD_SHARED_LIBS=ON \
    -DGGML_BACKEND_DL=OFF -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON \
    -DGGML_CUDA_NCCL=OFF -DGGML_CUDA_Q4_STAGE_TRACE="$mode" \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF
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

The [checker](../../../scripts/q4/stage_manifest.py) records the Git revision, cache and normalized compile-plan hashes, object hashes and the server, registry, CUDA backend and base library records. It checks the ELF dependency chain, marker isolation, Ninja dependencies and link freshness including every CUDA object. The [regressions](../../../scripts/q4/test_stage_manifest.py) cover stale and mixed inputs. Keep the original schema 2 JSON unchanged. Repeat only the `--verify` command in the same shell to detect drift. A mismatch needs investigation before replacing the baseline.

* **Paths.** Each file lists ordered RPATH or RUNPATH components. The checker recognizes the local bin directory including `$ORIGIN` and external library directories derived from existing CMake FILEPATH entries for CUDA_CUDART, CUDA_cudart_LIBRARY, CUDA_cublas_LIBRARY and CUDA_cublasLt_LIBRARY. Check that both arms point to the intended toolkit. A driver stub is for linking only. Investigate foreign, relative or unrecognized paths and correct the build configuration before retrying in fresh directories.
* **Warnings.** Empty components can search the working directory. Schema 2 reports their zero-based positions even when verification succeeds. The donor registry and backend each had a trailing empty entry. Hold live use until the search paths are reviewed and corrected. Check the final artifacts again after any change.
* **Limits.** The two recorded diagnostic caches matched the recipe and all 420 compile commands agreed after normalizing build paths and the trace define. Those directories held only one compiled CUDA object each. Static checks cannot certify compiler provenance, runtime loader selection, trace emission, pressure eligibility or performance. The [capture protocol](staging-capture.md) still applies separately.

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
