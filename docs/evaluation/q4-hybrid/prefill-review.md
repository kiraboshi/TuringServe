# Cold prefill review

**Keep physical batch 128 for the tested cold table lookups.** The strongest evidence is the [fixed-budget comparison](README.md#physical-microbatch-size-and-cold-prefill). Across eight individual requests in four pressure-qualified pairs, server prompt time was 99.03–99.71% of client time to first visible text. These clocks have different boundaries. Their ratio identifies prefill as the main latency target without partitioning the remaining time.

| Launch pair | Zero-based position | Prompt tokens | Prompt ms, 128 | Prompt ms, 64 | Reduction vs 64 |
|---|---:|---:|---:|---:|---:|
| A3 / B2 | 3 | 570 | 3521 | 5436 | 35.22% |
| A4 / B3 | 0 | 570 | 3757 | 5163 | 27.24% |
| A4 / B3 | 2 | 922 | 5856 | 8440 | 30.62% |
| A4 / B3 | 3 | 570 | 3596 | 5168 | 30.42% |

Logical batch stayed at 128, with 10,920 expert slots, one checkpoint and no speculation. B2 ran before A3 and A4 before B3. Both sides had to stay below 1% memory and 2% I/O pressure. Four pairs failed that historical gate. All measured responses matched the expected visible answer. Only one longer pair qualified. Exclude automatic-capacity comparisons because slot counts changed. No decode benefit follows from these data.

## What the traces measure

The [single-slot trace](trace1/trace.txt) used automatic capacity in a separate diagnostic process. Skip the first response (warmup) and all decode graphs. The second response's five prompt chunks took 977.410, 772.868, 738.923, 701.096 and 560.224 ms. The four full 128-token chunks consumed 85.1% of the 3750.521 ms sum. The final 58 tokens cost 9.66 ms/token versus 5.48–6.04 for the three middle chunks. The first full chunk also ran slower at 7.64 ms/token. Position, router selections and chunk size vary together. The [trace synchronizes each graph](../../../tools/server/server-context.cpp#L5522), so these durations include completed work and cannot measure ordinary overlap. The [server prompt time](trace1/results.jsonl) of 3751.406 ms covers those same chunks.

Separate private Q4_IO logs for ioA, project1 and project2 show the first measured 56-token lighthouse prompt after warmup. At 4500 MiB, all three recorded 40 ID reads, 3668 summed unique routes, 4734001152 logical expert bytes (4.409 GiB), three cached operations and zero cache misses. The [packed path](../../../ggml/src/ggml-cuda/moe_cache.cuh#L813) also counts bytes. The cached path's zero staging and direct counters do not imply zero copies. Identify prefill by request boundaries because the final operation can report width one. The ID waits ranged from 518 to 618 ms and include upstream work. They cannot establish transfer time, device utilization or a projection-mode advantage. Keep these short prompts separate from the table comparison.

## Next measurement

Prioritize traffic per prompt chunk. The packed path streams all 256 experts once at least 192 are used. Otherwise it copies contiguous runs of selected experts. Record selected counts, full versus packed decisions, bytes and copy counts by layer and chunk before changing the threshold. Compare the existing policy with packing above the cutoff on identical routes. Fewer bytes may require more copy submissions. Use separate device timing diagnostics and untraced prompt latency controls with fixed capacity, reversed launch order, exact outputs and pressure checks. Current evidence cannot rank transfer, compute and synchronization costs or establish savings from changing the cutoff.

## Offline reproduction

Run from the repository root. Keep only within_bands pairs and divide the difference in prompt times by the 64-token physical batch result. The private Q4_IO observations above are aggregate evidence.

```sh
d=docs/evaluation/q4-hybrid
python3 scripts/q4/compare_microbatch.py "$d/mbA3.json" "$d/mbB2.json"
python3 scripts/q4/compare_microbatch.py "$d/mbA4.json" "$d/mbB3.json"
python3 scripts/q4/validate_q4trace.py --trace "$d/trace1/trace.txt" \
  --warmup "$d/trace1/warmup.jsonl" --results "$d/trace1/results.jsonl"
```

## Synthetic staging controls

The archived [route replay](../../../scripts/q4/replay_routes.py) covers eight-ID cached operations, including a final-layer group at prefill. The Q4_IO totals lack the per-projection ID sets for packed multi-token chunks. The following [estimator](../../../scripts/q4/prefill_runs.py) therefore uses **synthetic** controls. Each row compares two layouts of 25 tokens × eight IDs for one IQ3_XXS projection. Repeated IDs fill the remaining positions.

| Unique experts | Packed weight bytes | Clustered runs | Scattered runs | Current policy |
|---:|---:|---:|---:|---|
| 191 | 76,668,928 | 1 | 66 | Packed |
| 192 | 77,070,336 | 1 | 65 | Full |
| 193 | 77,471,744 | 1 | 64 | Full |

Full staging uses one logical run of 102,760,448 weight bytes. At 192 experts, packing would avoid 25,690,112 weight bytes in either layout and upload a separate 800-byte remapped ID array. The [source scan](../../../ggml/src/ggml-cuda/moe_cache.cuh#L838) visits experts in ascending storage order. Each selected expert without a selected predecessor starts a run. The scattered controls isolate every omitted expert between selected neighbors. Their run counts reach the maximum for these set sizes. Actual transfer counts can differ because the pageable staging ring can subdivide a run. The estimates exclude allocation padding, device compute and timing.

```sh
python3 scripts/q4/prefill_runs.py --synthetic
python3 -m unittest discover -s scripts/q4 -p 'test_prefill_runs.py'
```

For private replay use `--input FILE.jsonl` instead of `--synthetic`. Supply one object per staged projection per chunk with a source label in `source`, a unique projection and chunk label in `chunk`, `format` (IQ3_XXS, IQ3_S or IQ4_XS) and flattened integer `ids` in groups of eight. Keep layers and projections separate. The estimator assumes the staging path has already been selected. It does not model cache admission or predict throughput.

## How often could full streaming have occurred?

**Zero through 13 of 39 staged layers** can reproduce the archived 56-token first measured prompt. That means 0, 3, …, 39 full projections among 117. Even the logical weight bytes attributable to copying unselected experts range from zero to 130,351,104 (2.75% of the reported payload). The counters alone do not establish that full streaming occurred.

The loader reported 41 layers including one next-token prediction layer. The [main graph](../../../src/models/qwen4exp.cpp#L452) uses 40. For a single requested output without the all-hidden-state path, [layer 39 selects output rows before the FFN](../../../src/models/qwen4exp.cpp#L533). This agrees with width one at the last down projection, three cached operations and zero misses. The [unique counter](../../../ggml/src/ggml-cuda/moe_cache.cuh#L565) counts distinct gate IDs once per layer. Subtract eight final-layer IDs and zero cache-fill bytes, leaving 3660 layer-local selections and 4,734,001,152 bytes.

This reconstruction assumes the ordinary [shared route path](paired-projection.md#expert-id-layout-from-router-to-cache), eight distinct IDs per token, all first 39 layers staging the 56-token chunk and no additional byte contributors. The [older route archive](../../../scripts/q4/replay_routes.py) places layer 39 in the IQ4_XS down class. Together with the loader counts that leaves 24 IQ3_S and 15 IQ4_XS down layers. This corroborates the model geometry without recovering this prompt's routes.

Let X and Y count copied experts summed by down class, once per layer. Two IQ3_XXS projections plus down cost 306 or 332 units of 4096 bytes per expert. Thus 306X + 332Y = 1,155,762. For a class with L layers and F full layers, its copied count lies between 256F + 8(L−F) and 256F + 191(L−F). Each full layer can copy 0–64 unselected experts. The difference X + Y − 3660 must fit those capacities. The [enumerator](../../../scripts/q4/prefill_bounds.py) checks these integer ranges and allocates excess to both classes to bound bytes.

The [synthetic witnesses](../../../scripts/q4/test_prefill_bounds.py) use 56 rows of eight distinct IDs per layer. One packs all layers. The other uses 248 unique experts in each of 13 IQ3_S down layers, copying eight extra experts per layer. Both reproduce the aggregates exactly. Neither is an observed route distribution. Recovering actual frequency requires per-layer counts or a full-stream counter.

```sh
python3 scripts/q4/prefill_bounds.py
python3 -m unittest discover -s scripts/q4 -p 'test_prefill_bounds.py'
```

## Opt-in staging diagnostic on the test branch

The default CMake option `GGML_CUDA_Q4_STAGE_TRACE` is OFF. A separate diagnostic build requires `-DGGML_CUDA_Q4_STAGE_TRACE=ON` and the process must set `TURINGSERVE_Q4_STAGE_TRACE=1` before first staging. The runtime switch is read once. The [counter](../../../ggml/src/ggml-q4-stage-trace.h) accepts known gate, up and down names on layers 0–39 with 256 experts and eight selections. It emits only aggregate fields to stderr.

Each [staged projection](../../../ggml/src/ggml-cuda/moe_cache.cuh#L833) reports layer, projection, token width, distinct experts, actual full or packed branch, bytes per expert, summed logical weight bytes, contiguous stage calls and pinned-source status. The hook counts the existing weight calls before submission. A full layer has one call **per projection**. Packed calls count contiguous runs. The ID remap, padding and any ring subdivisions are excluded. No IDs, tensor names, addresses or request contents are logged.

Cached projections return earlier. A one-token fallback can stage too. Align records with separate request and chunk boundaries in an isolated run. Missing records alone cannot identify cache hits. There is no new device synchronization, event or transfer. An enabled stderr write under the existing cache lock can perturb host timing. Exclude diagnostic launches from throughput comparisons.

### CPU-only review

```sh
c++ -std=c++17 -Wall -Wextra -Werror -Iggml/src scripts/q4/test_stage_trace.cpp -o /tmp/test_stage_trace
/tmp/test_stage_trace
python3 -m unittest discover -s scripts/q4 -p 'test_prefill*.py'
```

The [host test](../../../scripts/q4/test_stage_trace.cpp) checks disabled and invalid inputs, output fields, independent projections, 191 selected experts in one and 66 runs, and full staging at 192. With the build switch absent, preprocessing the cache header body after omitting includes and pragma lines matched cd40d0e with CUDART_VERSION unset and set to 12000. With the switch defined, the body contained one counter hook and one emission site. Runtime-off diagnostic builds still check the switch and have conditional accounting code. This source comparison cannot establish binary equality. The SM75 translation unit compiled as described below. Runtime attribution and device behavior remain untested.

## Isolated request validation
See the [capture and rejection criteria](staging-capture.md) for the two-request sequence and independent provenance checks.

The [offline validator](../../../scripts/q4/validate_stage.py) targets the pinned, single-slot, 56-token reference above with Q4_IO and staging diagnostics enabled. Use a private consecutive server log excerpt starting at the measured slot-zero processing launch and ending at its untruncated release, both included. Preserve every intervening line. Do not concatenate runs or include warmup. The supported verbose log format includes prompt length, zero cached prompt tokens, sampler initialization, graph summaries and final timing lines.

```sh
python3 scripts/q4/validate_stage.py request.log
python3 -m unittest discover -s scripts/q4 -p 'test_validate_stage.py'
```

The first Q4_IO record closes prefill after exactly 39 ordered gate/up/down triples. The validator checks the known per-layer byte sizes, shared counts, full cutoff, logical totals and pinned status. With U selected experts, packed calls range from one to min(U, 257−U). Each separator needs an omitted expert. Full staging requires one call. Layer 39 contributes eight unique IDs and three cache hits at the projection level. The validator requires 3668 summed selections and 4734001152 logical weight bytes. Subsequent Q4_IO records must fit the reference decode profile and request length. They contribute nothing to the staging totals.

The [tests](../../../scripts/q4/test_validate_stage.py) exercise both synthetic endpoints and malformed, fragmented, mixed and incomplete records. In a separate offline parser check, inserting each synthetic endpoint into the archived ioA, project1 and project2 request envelopes passed all six combinations, excluding 383 decode rows each. Those archives contain no measured staging rows. The checker deliberately rejects unfamiliar layouts. Aggregate agreement cannot recover IDs, prove identical route sets, authenticate origin or distinguish spliced records with identical fields. The stage lines have no task ID, so independent isolation evidence remains essential. Actual transfer subdivision, completion, output correctness and speed require separate evidence.

## SM75 compile check

At a72adbd, two isolated Ninja Release builds with NVCC 12.8.93 produced the CUDA object below. The generated commands both targeted compute_75 and sm_75. Only the enabled build defined GGML_CUDA_Q4_STAGE_TRACE and included the diagnostic header in its dependency list. Only its object contained the switch and format strings. Both emitted the same three missing-initializer warnings for ggml_backend_buffer_type_i::is_host_addressable in ggml-cuda.cu at lines 850, 1171 and 1563. This checked one translation unit. No backend link, GPU execution, deployment or model launch was performed.

From the repository root with CMake, Ninja, a compatible CUDA toolkit and host compiler on PATH, use Bash and a fresh scratch directory. The default arm omits the option. Keep the generated files local.

```bash
set -eu
export CUDA_VISIBLE_DEVICES=""
root=$(mktemp -d)
obj=ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/ggml-cuda.cu.o
for variant in default enabled; do
    out="$root/$variant"
    opts=()
    if [[ "$variant" == enabled ]]; then opts+=(-DGGML_CUDA_Q4_STAGE_TRACE=ON); fi
    cmake -S . -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
        -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_NCCL=OFF \
        -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF "${opts[@]}"
    grep '^GGML_CUDA_Q4_STAGE_TRACE:BOOL=' "$out/CMakeCache.txt"
    ninja -C "$out" -j1 "$obj" >"$out/compile.log" 2>&1
    ninja -C "$out" -t deps "$obj" >"$out/deps"
    grep 'warning:' "$out/compile.log" || true
done
python3 - "$root" "$obj" <<'PY'
import json, pathlib, sys
for variant in ("default", "enabled"):
    path = pathlib.Path(sys.argv[1]) / variant
    enabled = variant == "enabled"
    data = (path / sys.argv[2]).read_bytes()
    commands = json.loads((path / "compile_commands.json").read_text())
    cmd, = [c["command"] for c in commands if c["file"].endswith("/ggml-cuda.cu")]
    assert "compute_75" in cmd and "sm_75" in cmd
    assert ("-DGGML_CUDA_Q4_STAGE_TRACE" in cmd) == enabled
    assert ("ggml-q4-stage-trace.h" in (path / "deps").read_text()) == enabled
    for marker in (b"TURINGSERVE_Q4_STAGE_TRACE", b"q4-stage layer=", b"gap1=%d gap2=%d"):
        assert (marker in data) == enabled
PY
```

## What small-gap grouping could change

Consider only already packed projections. Leave full staging unchanged. Merge consecutive selected runs across internal gaps of at most one or two omitted experts by also copying the intervening weights. This would require a destination layout and ID remap that preserve those holes. The existing compact buffer cannot safely accept such copies unchanged.

For U selected experts, each bridged gap removes one logical stage call and adds its length times the expert size. At most U−1 gaps can be bridged. Summing across the 39 layers and three projections bounds the reduction at 3 × (3660−39) = 10,863 calls. Zero is also possible. With a one-expert limit, the maximum added bytes are the original 4,734,001,152 minus one expert per projection (50,479,104). With a two-expert limit, copying the entire weight span is the upper bound.

| Maximum gap | Feasible calls removed, endpoints | Additional logical weight bytes, endpoints |
|---|---:|---:|
| One expert | 0 to 10,863 | 0 to 4,683,522,048 |
| Two experts | 0 to 10,863 | 0 to 8,188,649,472 |

The [synthetic endpoint checks](../../../scripts/q4/test_prefill_gaps.py) reuse the all-packed witness. Clustered IDs give zero. Separating every selected ID by one hole attains both one-gap maxima. Distributing all unused experts between selections in gaps of one or two attains both two-gap maxima. Even knowing the existing run count cannot identify savings. Two runs per projection separated by one versus three holes have identical baseline counters but permit 117 versus zero merges at limit two.

Run `python3 -m unittest discover -s scripts/q4 -p 'test_prefill_gaps.py'` offline. The archive cannot establish a positive saving in calls or time. The opt-in diagnostic now counts internal gaps of lengths one and two by projection. Transfer cost, submission overhead and remap work would still need separate measurements. No runtime change is proposed from these bounds alone.

## Internal gap counters

The current opt-in format appends `gap1` and `gap2` to each staging line. The [host counter](../../../ggml/src/ggml-q4-stage-trace.h) scans the existing selection mask in expert storage order. A gap closes only at the next selected expert. Leading and trailing omissions, and gaps longer than two, contribute to neither field. The scan runs only when the diagnostic is enabled and the projection is recognized. No raw routes are emitted.

The [validator](../../../scripts/q4/validate_stage.py) requires both fields, including zeros, and checks agreement across each triple. For packed calls R with gap counts A and B, R−1−A−B must be nonnegative. At least A+2B+3(R−1−A−B) unselected experts must fit. For full staging the actual single call reveals no run count in the selection mask. Only the selected-count and available-hole constraints apply.

Output `projection_gaps` totals each policy separately across projections. Three projections sharing one gap contribute three observations. Only packed gaps could eliminate existing stage calls. Bridging both sizes would eliminate A+B packed calls and add `packed_bridge_bytes`, the sum of (A+2B) times each packed projection's expert size. Full-policy gaps describe omitted selections inside a span already copied. Neither field estimates time.

The updated CPU checks cover edge omissions, internal lengths one through three, fragmented masks, policy separation and malformed counters. Both isolated SM75 objects were recompiled with the same three warnings. Only the enabled object contained the new format. All six synthetic archive combinations validated using the updated schema. No measured gap records, GPU execution or deployment were involved.

## Isolated SM75 backend link

**Both trace configurations linked offline.** This checks link compatibility at 86ecf3b using existing objects. No shared library was loaded. No server, model or GPU ran.

### Reuse checks

* Rejected the 151ddba worktree's build because Ninja marked `gated_delta_net.cu.o` stale. Left it untouched.
* Used a separate 34f1691 build with a clean tracked ggml subtree. The ggml diff against 86ecf3b contained two CMake changes, the guarded cache header edits and the new counter header. The only C++/CUDA use of the trace define was in `moe_cache.cuh`. Only `ggml-cuda.cu.o` depended on that header.
* Compared all 139 CUDA compile commands across the donor and two diagnostic configurations. After normalizing source roots and removing the enabled arm's trace define, the commands matched, including Release, compute_75/sm_75, graphs and fast math. Checked Ninja dependency records for all 139 donor objects and both replacement objects. Each record was valid, each listed dependency existed and none was newer than its object. Only the enabled replacement listed the counter header.
* Used Ninja query tools only. Copied the objects and versioned ggml-base library into a fresh temporary directory, checked distinct file identities and matching hashes, and kept linker output and dependency files inside it. Replaying the donor link there reproduced its original backend byte for byte.

### Link evidence

The diagnostic links kept 138 donor objects and replaced `ggml-cuda.cu.o` with the corresponding [compile check](#sm75-compile-check) object. The generated link commands differed from the donor in build paths and the cuBLASLt library selection. Used the diagnostic configuration's toolkit cuBLASLt in place of the donor stub, retained the CUDA driver stub, set RUNPATH to `$ORIGIN` and added `-Wl,-z,defs`. The host linker was GNU ld 2.44 through g++ 14.2.0.

| libggml-cuda.so.0.13.1 | Bytes | SHA-256 for this local check |
|---|---:|---|
| Donor replay | 62410592 | `353f915b0fd5333cd81c365cb0d02b26775c4120fcdf8c012e59c8406095a614` |
| Trace off | 62410592 | `c3518f7d07a32677224bfc4ee11fdff7f8b634901905880656069747eff3c2d3` |
| Trace on | 62411016 | `f9c3a492931727c1b08cd23a20e03c0baf322177824edfcf56ec04a400c71cfb` |

Static ELF inspection found matching SONAME and ordered NEEDED entries for all three. Only the enabled diagnostic contained the runtime switch, staging format and gap markers. All 158 checked input and build metadata hashes were unchanged afterward. Temporary copies and outputs were removed.

**Remaining limits.** Ninja metadata and a matching donor link cannot certify historical compilation provenance. The 138 reused objects were compiled without the target-wide define. A clean build of the complete backend and server, actual library mapping and [guarded capture](staging-capture.md) remain outstanding. No runtime symbol resolution, trace emission, overhead or speedup has been measured.

## Isolated server link

**The server linked against both backend variants in fresh scratch at 8762587.** This was a static inspection of dynamically linked artifacts. No server or generated binary ran, and no GPU, installation or service was involved.

**Compatibility before reuse.** Repeated the [backend checks](#isolated-sm75-backend-link). The donor's current server and public headers matched the test tree. All 281 non-CUDA-backend compile targets in the server graph matched. After path normalization, nine commands differed only in the GGML revision label (`0c06eee-dirty` versus `5b5bedc-dirty`). Ninja recorded valid dependencies for all 281, with no missing or newer inputs. Compared the recorded donor source-tree dependencies outside the build directory byte for byte with the test tree. The generated server link recipes also differed in llama, llama-common and mtmd filenames (0.0.12 versus 0.0.95). Kept the donor set together. Both backend variants retained all 1,149 donor dynamic export names, including the registry's required `ggml_backend_cuda_reg`.

**Link procedure.** Copied the donor inputs into a temporary directory and created local SONAME symlinks. Relinked the backend, then the two registry objects into libggml, then the server from its main object, archives and shared libraries. Used linker maps, `-z defs`, `--no-allow-shlib-undefined` and link-time search paths for the scratch libraries and toolkit. The donor replay reproduced all three original hashes. The two diagnostic arms used `$ORIGIN` RUNPATH for the three relinked outputs. The registry and server retained their original ordered NEEDED entries. Maps identified the local inputs and ELF inspection confirmed the dependency chain `turing-serve → libggml.so.0 → libggml-cuda.so.0`.

| Output | Donor replay SHA-256 | Trace off and trace on SHA-256 |
|---|---|---|
| libggml.so.0.13.1 | `757a1f5e190e540024f2ca28a1bee25da9aa443fd7f0fec4aa54355fb9c58788` | `ba11e660b06794fbdc26ee7799c8abf95f95f186363f7bb0a8ea223d1dff90ab` |
| turing-serve | `6a9315b7c3b4e67534ec8c35ce28754826abc07d6e891ba824a492274331cca3` | `4bc499e557117491fb99773265c9f81add16151a8888cacd3a497468a6022e53` |

The diagnostic server and registry hashes were identical across settings because the changed implementation lives in a separate shared library with the same SONAME. The backend hashes differed as recorded above. All 170 checked donor inputs and metadata files retained their hashes. Temporary outputs were removed.

**Still open.** The donor carries older generated build metadata. Source comparisons, export names and successful links cannot establish historical build provenance, full ABI behavior or which backend a loader would select. A clean build, verified runtime mappings and [guarded capture](staging-capture.md) are still needed before making runtime claims.
