# CUDA review for Qwen4 on sm_75, 28 December 2026

The first two proposals were open at review time. The coordinator checked each PR
description and source diff against the revisions below after Fireworks
triaged the upstream feed. Neither warrants GPU time at this revision.

## 1. Watch the Turing configuration

[llama.cpp PR 36068](https://github.com/ggml-org/llama.cpp/pull/36068)
introduces per-architecture MMVQ configuration. The
[Turing configuration](https://github.com/ggml-org/llama.cpp/blob/5abf8dfa80e87a0cb0bedab013e5266aea194937/ggml/src/ggml-cuda/mmvq-config-turing.cuh)
includes Q2_K. The author intends to preserve existing behavior. Watch for
parameter changes affecting the dispatched local kernel. Confirm dispatch
on the hybrid path before comparing matched decode runs and output parity.
Fireworks found earlier crawler mentions despite a miss in the discovery
index. Treat this as previously seen.

## 2. Skip the pipelined MoE kernel on this host

[llama.cpp PR 34310](https://github.com/ggml-org/llama.cpp/pull/34310)
adds a pipelined quantized MoE path. Its
[compile guard](https://github.com/ggml-org/llama.cpp/blob/e6bc5a3e91d8ab03a43578d131a501c6d8b352dd/ggml/src/ggml-cuda/mmq.cuh)
requires Blackwell or newer within the supported architecture range.
The local sm_75 GPU cannot execute that kernel. Revisit only if a compatible
implementation appears. Fireworks found no earlier match in the checked
local indexes or reports. Coverage is incomplete.

## 3. Watch Qwen4 conversion changes separately from runtime tests

The 12:40 UTC feed surfaced [PR 36048](https://github.com/ggml-org/llama.cpp/pull/36048).
At revision [316231f](https://github.com/ggml-org/llama.cpp/pull/36048/commits/316231f023893774f50ddc860c977648cf5f1b3e)
the changes cover the Qwen converter and FP8 conversion tests. The proposal
checks whether shared-input weight pairs can be merged individually when
other tensors in a source checkpoint are already quantized. Running the
same existing GGUF through the same server would leave its tensor layout
unchanged. Skip a GPU comparison for this PR on the current artifact.
Revisit when converting source weights, with before-and-after tensor names,
types and output checks. The feed had no exact prior PR key at this check.

## ReplaySSM for Mamba-2 · watch

The 12:50 UTC feed surfaced [#34708](https://github.com/ggml-org/llama.cpp/pull/34708)
at cf5ef75f7e7a. It buffers inputs for accepted-token replay during speculative
rollback. Its companion [#34709](https://github.com/ggml-org/llama.cpp/pull/34709)
at 573c1420e011 extends checkpoint windows to ordinary decoding. Both PRs
describe Mamba-2 state updates. The local Qwen4 recurrent layers use Gated
DeltaNet. Skip a GPU trial until there is a compatible implementation.
For any future port, check state recovery after partial acceptance and exact
window boundaries before benchmarking memory traffic. The second PR came
from following the first PR's dependency link.

## Vulkan allocation probing · skip for the CUDA run

The 13:00 UTC refresh surfaced [#33327](https://github.com/ggml-org/llama.cpp/pull/33327).
At [9305e69](https://github.com/ggml-org/llama.cpp/pull/33327/commits/9305e695c1680d5934c8d2e14a672643b4aab91b),
the proposed change in `src/llama-moe-cache.cpp` checks the backend registry
name before probing larger allocations. Only Vulkan qualifies for that probe.
Revisit for Vulkan allocation failures. The local CUDA experiment concerns
the distribution of a fixed budget among three matrix sizes, so this probe
does not address its remaining cache misses.

## Graph reuse and slot restoration · 13:10 UTC

- **Watch [#31156](https://github.com/ggml-org/llama.cpp/pull/31156)**
  at a444f078948e for variable verification lengths or multiple sequences.
  It proposes keeping recently used graph topologies in separate schedulers
  that share compute buffers. The current single-slot decode uses a fixed
  token width and no speculation. Before testing this change, count graph
  rebuilds and CUDA graph captures as verification widths alternate. Check
  the shared-buffer dependency [#34202](https://github.com/ggml-org/llama.cpp/pull/34202).
- **Defer [#34469](https://github.com/ggml-org/llama.cpp/pull/34469)** at
  d7490f0ab777. Its proposed cell-retention fix concerns serialized slot
  restore with full-size sliding-window attention caches. The paired
  projection test performs no slot-file restores. Revisit with a saved
  slot that diverges beyond the attention window and compare reused
  tokens and outputs against a fresh request.
- **Keep [#36068](https://github.com/ggml-org/llama.cpp/pull/36068) on watch.**
  Its head still matches the Turing configuration reviewed above.

## 13:20 UTC update · MMVQ configuration merged

[PR 36068](https://github.com/ggml-org/llama.cpp/pull/36068) merged at
13:13:22 UTC as [8899c49](https://github.com/ggml-org/llama.cpp/commit/8899c49721efad3d456942684fbf2efc0af18694).
The reviewed head remained 5abf8df. Keep the current benchmark binary fixed.
On the next upstream update, check the dispatched Turing kernel against
the previous configuration before attributing any performance change.

## 13:30 UTC update · Volta flash attention

[PR 36106](https://github.com/ggml-org/llama.cpp/pull/36106) addresses a
first-prompt failure on CUDA architecture 700. The [dispatch change](https://github.com/ggml-org/llama.cpp/blob/363aea821bf64dd8a9c9741ada559ca7b045a158/ggml/src/ggml-cuda/fattn.cu)
skips the 16-column path when `volta_mma_available(cc)` is true. The tested
sm_75 setup already completes these prompts. Skip a local speed trial.
Revisit for a Volta compatibility report or a build targeting only older
architectures. The Vulkan allocation proposal above still has the same head.

## Fusion diagnostics and graph reuse · 13:40 UTC feed

- **Watch [#36126](https://github.com/ggml-org/llama.cpp/pull/36126) at
  57649fa for fusion tests.** Enabling the proposed statistics bypasses
  CUDA graph capture and replay. It cannot demonstrate graph reuse under
  normal serving conditions. For local Qwen4 paired projections, retain the
  separate dispatch check and run timing with tracing disabled.
  The [local CUDA dispatch](https://github.com/kiraboshi/TuringServe/blob/3a81f09/ggml/src/ggml-cuda/ggml-cuda.cu#L4510-L4517)
  tries Qwen4 pairing before calling the generic fusion routine. A successful
  pair skips that routine, so `GGML_CUDA_DISABLE_FUSION=1` alone cannot
  disable pairing. Choose `TURINGSERVE_Q4_PROJECT=1` for an inline-only
  control or `0` for stock. Verify the dispatch counters separately.
  Split expert-cache pools do not establish that backend buffers are split.
- **Defer [#35039](https://github.com/ggml-org/llama.cpp/pull/35039) at
  6f0bd2b.** The proposed fix concerns shared meta compute buffers. In the
  [reviewed loader](https://github.com/kiraboshi/TuringServe/blob/3a81f09/src/llama.cpp),
  meta-device creation requires tensor split mode. The single-device
  benchmark used no such mode. Revisit if tensor splitting is enabled and
  graph reuse drops across contexts.

For alternating-session prompt reuse, see the separate
[regression design](https://github.com/kiraboshi/TuringServe/commit/3a81f09)
for [#35981](https://github.com/ggml-org/llama.cpp/pull/35981). A cache
search alone cannot prove that the server installed a saved branch.

## 14:10 UTC update · chat token boundaries and MoE steering

The upstream feed surfaced [#36122](https://github.com/ggml-org/llama.cpp/pull/36122)
at 99890ca3dc14. It proposes preserving literal user control-token strings
under `--no-chat-input-special` while parsing template delimiters. If this
option enters the local test matrix, compare ordered task token IDs around
user boundaries as well as rendered bytes. The existing three plain-text
fixtures do not exercise the proposed control-token behavior.

The social queue added [ela2342/sglang](https://github.com/ela2342/sglang)
from one linked post. Its repository description identifies a fork of
[sgl-project/sglang](https://github.com/sgl-project/sglang) that adds
pre-attention steering and activation capture. Defer for the local decode
study. Steering changes model activations and would need its own quality
evaluation. The queue entry establishes discovery in this feed only.

## 14:20 UTC feed · recurrent kernels

**Investigate vectorized Gated DeltaNet memory access offline.** Fireworks
reviewed [#35124](https://github.com/ggml-org/llama.cpp/pull/35124) at
f44825c. Its vector loads depend on a different kernel interface and data
layout. The [local CUDA kernel](https://github.com/kiraboshi/TuringServe/blob/a199fb6/ggml/src/ggml-cuda/gated_delta_net.cu)
uses per-lane state fragments and has a separate tree-verification path.
Before porting anything, establish the actual decode shapes, alignment
and lane strides. Check the output and next recurrent state against the
scalar implementation, including fallback for unsupported layouts. The
upstream microbenchmarks do not establish an SM75 server gain.

**Skip the Inkling-2 prefill change.** [#33595](https://github.com/ggml-org/llama.cpp/pull/33595)
at 7dc83b7 targets a different convolution implementation.
[Qwen4 here](https://github.com/kiraboshi/TuringServe/blob/a199fb6/src/models/qwen4exp.cpp#L2487-L2507)
uses SSM convolution. For future in-place optimizations, verify that every
reader consumes the previous state before any overlapping write.

### Follow-up on Gated DeltaNet lane layout

The archived Qwen4 metadata gives a state width of 128. In the
[scalar loop](https://github.com/kiraboshi/TuringServe/blob/a199fb6/ggml/src/ggml-cuda/gated_delta_net.cu#L103-L180),
each of 32 lanes reads four state elements spaced 32 floats apart.
At each iteration the warp addresses 128 consecutive bytes. A contiguous
four-float load per lane would change which elements each lane owns and
could change floating-point reduction order. Check alignment, attention
outputs and updated state, including tree verification, before timing.

No isolated kernel timing was available in the reviewed graph profile.
Whole-graph averages cannot establish the kernel's bandwidth limit.
Inspect compiled loads and register use before deciding whether a
vectorized variant warrants a separate benchmark.

### Offline check of the SM75 build

Fireworks identified compressed device code. Independent extraction from
the existing CUDA build and isolated route-test build gave byte-identical
PTX and cubin payloads for gated_delta_net.cu.o. Bound each Zstandard frame
with ZSTD_findFrameCompressedSize before decompression to exclude padding
and the next entry.

| Payload | Bytes | SHA-256 |
|---|---:|---|
| PTX 8.7 sm_75 | 391129 | e6bc6334f99350e101b91364078bb1a0c53fd7be7a17db7ff7ab4a250524aa1f |
| ELF cubin | 178936 | 975a10ea2ac8b9b45cad0b7b308377a8e312d7780f0ecb7ebc152d7ac95fcf14 |

The width-128 entry with both boolean template arguments false contains
30 static ld.global.f32 and six st.global.f32 instructions, with no
ld.global.v2/v4 or st.global.v2/v4. Four loads share base %rd92 at byte
offsets 0, 128, 256 and 384. This establishes scalar access in the PTX.
Final machine instructions, runtime dispatch, memory transactions and
kernel duration remain unverified. No speed estimate follows from these counts.

For that cubin, match the ELF function symbol index from `readelf -Ws`
to the little-endian records in `readelf -W -x .nv.info`. The width-128
variants have the following static register counts (attribute 0x2f).

| KDA | keep_rs_t | Symbol | Registers |
|---:|---:|---:|---:|
| 0 | 0 | 55 | 56 |
| 0 | 1 | 59 | 51 |
| 1 | 0 | 63 | 52 |
| 1 | 1 | 67 | 48 |

For symbol 55 the frame-size and minimum-stack records (0x11 and 0x12)
both report zero. All three records are in the global .nv.info section
at offsets 0x180, 0x18c and 0x1a4 respectively for register count,
frame size and minimum stack. These values alone cannot establish spill
traffic or achieved occupancy.

## 14:40 UTC · two merged changes with different implications

The feed reported both PRs closed. GitHub pull metadata confirmed both
merges, and the merge commit file lists distinguish their scope.

- [Qwen converter #36048](https://github.com/ggml-org/llama.cpp/commit/01d62f13256f522b29bf8e6c3ad4638a2f79395b)
  merged at 14:35 UTC. The final diff covers conversion/qwen.py and
  tests/test_conversion_fp8.py only. The existing GGUF decision stands.
- [Host expert cache #33248](https://github.com/ggml-org/llama.cpp/commit/df263f8d224348370e1c5cd0cab7cd04c863f953)
  merged at 14:36 UTC. This adds a host RAM tier for routed experts.
  Upstream requires a device cache or automatic fitting for a positive
  `--moe-cache-host-mib` setting. The option is absent from the local
  fb75916 common and src trees. Review integration separately from prompt
  checkpoint reuse. A system-wide I/O pressure stop cannot identify which
  process or file caused stalls. Before proposing a port, attribute reads
  to expert misses and compare disk bytes, host memory pressure and decode
  time at equal device budgets and matched output. Adding RAM demand could
  increase contention on this host.

### CUDA baseline for #33248

Both archived ioA and ioB launches assign routed weights to CPU with
`-ot`. In the [CUDA source](https://github.com/kiraboshi/TuringServe/blob/8caf5de/ggml/src/ggml-cuda/moe_cache.cuh#L706-L715),
`direct` counts transfers from pinned sources to the device. It has no
disk I/O meaning. In the [matched decode records](https://github.com/kiraboshi/TuringServe/blob/8caf5de/docs/evaluation/q4-hybrid/io-aggregate.json)
for positions 1 and 4, direct bytes equal the entire logical payload in
each request. The totals are 10,673,176,576 bytes for split pools and
18,698,174,464 for unsplit pools. This excludes prompt processing.
The installed binary's complete source ancestry remains unknown.

Use current pinned transfers as the baseline. A comparison against an
assumed pageable source would overstate the opportunity. First correlate
expert misses with file-backed reads, major faults and wait time. The
separate HTP reader cannot establish those costs on this CUDA workload.

Across 1,552 q4-io records per arm, all 1,547 decode rows have equal
direct and total bytes. The five prefill evaluations have a constant
4,734,001,152 bytes outside the direct counter per row. Direct bytes vary.

| Zero-based prefill index | Split direct bytes | Unsplit direct bytes |
|---|---:|---:|
| 0 | 10,878,976 | 10,878,976 |
| 16 | 0 | 0 |
| 400, 784, 1168 (each) | 0 | 1,359,872 |

The [layer-zero gate](https://github.com/kiraboshi/TuringServe/blob/8caf5de/ggml/src/ggml-cuda/moe_cache.cuh#L566-L574)
resets the byte counters for each evaluation. Keep prefill separate when
comparing wait times. The counters cannot isolate storage latency.

### Fusion diagnostic update · 15:10 UTC

The [two new commits on #36126](https://github.com/ggml-org/llama.cpp/compare/57649fa949a5e27b8bc56ce5a9370b941a0b92f7...88ac59203ad7e3f66e29e56a7b7dc9d756d7b337)
add group size to the quantized matrix-vector fusion label and move test
context creation after fusion state selection because buffer reservations
can depend on that state. Pin the revision for count comparisons and
record allocation separately for each configuration. The temporary CI
step records and checks a baseline in the same job. That checks repeatability
within the job and cannot detect drift from a previous build on its own.
Local Qwen4 pair counts still require separate instrumentation.

### 15:20 UTC · two proposals outside the current benchmark

- [#36132 at c28abf2](https://github.com/ggml-org/llama.cpp/pull/36132/commits/c28abf242523486beaa1b0b0dbdfcb7579e9e182)
  proposes reading experts into shared Metal slots on Apple unified memory.
  The current discrete SM75 system uses pinned host sources and separate
  device memory. Exclude this change from the CUDA host-cache comparison.
- [#36133 at d64ee94](https://github.com/ggml-org/llama.cpp/pull/36133/commits/d64ee94e9cc95032a66629760f9125539dc28148)
  addresses media marker compatibility between /apply-template and
  /completion. The isolated Qwen4 checks use text-only fixtures and chat
  completions. Revisit for multimodal round trips, where the rendered
  marker and the receiving endpoint must agree. This does not resolve
  the missing route on the installed server.

### 15:40 UTC · attention dimensions and fusion baseline

- [#35948 at 0365599](https://github.com/ggml-org/llama.cpp/pull/35948/commits/0365599884d3909da1fb9da86983da8860dbdd91)
  targets two-stage asynchronous copies for 512-wide K/Q and V heads on
  Ampere and newer hardware. The archived project2 model reports K and V
  widths of 256 on SM75. Exclude this proposal from the local prefill test.
- [#36126 at 6c00f87](https://github.com/ggml-org/llama.cpp/commit/6c00f87b2c71da62e57976a874ac145f4e4ff5ba)
  supersedes the temporary same-job recording step described above.
  The proposed CI workflow checks a committed CUDA baseline recorded on
  a T4. This permits count regression checks across builds. Local paired
  projection dispatch still needs its own counters.

### 18:31 UTC · single-token MoE on SYCL

[PR 36050](https://github.com/ggml-org/llama.cpp/pull/36050)
targets single-token expert matrix-vector operations. At
[revision d6ecbf2](https://github.com/ggml-org/llama.cpp/blob/d6ecbf228152b1541dc8653a97d60641d409f504/ggml/src/ggml-sycl/moe-mv-esimd.cpp)
all three changed files are under `ggml/src/ggml-sycl`. The proposed
gate and up projection fusion with SwiGLU is relevant to decode, but the
local SM75 server dispatches CUDA. This patch leaves that path unchanged.
Skip a local run. Revisit if a CUDA implementation supports the installed
expert types and the hybrid dispatch path.

### Reconciliation of the 18:20 UTC research queues

DeepSeek reviewed 34 continuing social links and 10 candidates from 30
upstream entries. No social link entered or resurfaced in that refresh.
The two queues overlap earlier reviews. In particular, this log already
covers the architecture restriction on [#34310](https://github.com/ggml-org/llama.cpp/pull/34310)
and the diagnostic scope of [#36126](https://github.com/ggml-org/llama.cpp/pull/36126).
Check the review log alongside the primary index before marking a lead new.

Keep [#34719](https://github.com/ggml-org/llama.cpp/pull/34719) closed for
the current cached verification workload. The prior evaluation concerns
a fused matrix-matrix path with a different intermediate layout from the
matrix-vector path used here. Reopen if a compatible implementation appears
or a trace shows this workload dispatching the relevant matrix-matrix kernel.
No new GPU comparison follows from this review.

### 18:34 UTC · Flash Attention mask scanning

[PR 33881](https://github.com/ggml-org/llama.cpp/pull/33881) concerns a
partial final query tile. Astra flagged the
[local dispatch condition](https://github.com/kiraboshi/TuringServe/blob/754046f47b7df3a8559394ec685609f8ca84e745/ggml/src/ggml-cuda/fattn-common.cuh#L1033-L1053).
The mask scan requires a mask, a key length divisible by 256, and either
at least 1,024 query positions or multiple query sequences.

All four archived cross-prompt launch logs show Flash Attention enabled,
one sequence and a physical microbatch limit of 128. The 2,048-token
context capacity does not determine the current query length. Neither
query condition applies to these runs. Revisit for larger microbatches
or concurrent sequences. This assessment covers local dispatch only.
The upstream patch and runtime behavior were not tested.

### 18:39 UTC · expert formats and CUDA graph replay

Skip [#35548](https://github.com/ggml-org/llama.cpp/pull/35548) for the
installed UD-Q2_K_XL pair. The proposal targets F8_E4M3. Reading both GGUF
headers yielded the following expert tensors, all from shard 1.

| Projection | Shape | Stored types and counts |
|---|---|---|
| Gate | 2048 × 512 × 256 | 40 IQ3_XXS, 1 Q4_K |
| Up | 2048 × 512 × 256 | 40 IQ3_XXS, 1 Q4_K |
| Down | 512 × 2048 × 256 | 24 IQ3_S, 16 IQ4_XS, 1 Q4_K |

**Only 120 of the 123 stored expert tensors participated in these runs.**
The three Q4_K tensors belong to optional multi-token prediction block 40.
The [loader](https://github.com/kiraboshi/TuringServe/blob/754046f47b7df3a8559394ec685609f8ca84e745/src/models/qwen4exp.cpp#L142-L149)
can skip that block. All four cross-prompt logs explicitly ignored its gate,
up and down tensors (144 MiB each) and reported 120 tensors registered
in 12,656 MiB of pinned host memory. The active set contained 80 IQ3_XXS,
24 IQ3_S and 16 IQ4_XS tensors. Recheck this accounting if multi-token
prediction is enabled.

For fusion diagnostics such as [#36126](https://github.com/ggml-org/llama.cpp/pull/36126),
keep local pairing separate from generic fusion. The
[mode 2 pair check](https://github.com/kiraboshi/TuringServe/blob/754046f47b7df3a8559394ec685609f8ca84e745/ggml/src/ggml-cuda/moe_cache.cuh#L413-L439)
requires both weights in host buffers. The
[graph eligibility check](https://github.com/kiraboshi/TuringServe/blob/754046f47b7df3a8559394ec685609f8ca84e745/ggml/src/ggml-cuda/ggml-cuda.cu#L3364-L3379)
excludes that subgraph from capture. The paired path also
[precedes generic fusion](https://github.com/kiraboshi/TuringServe/blob/754046f47b7df3a8559394ec685609f8ca84e745/ggml/src/ggml-cuda/ggml-cuda.cu#L4510-L4518).

In the archived diagnostic logs, mode 2 recorded 40 pairs on 398 rows
and one pair on two rows. Mode 1 recorded zero pairs across all 400 rows.
Both recorded 120 inline projections on 398 rows and three on two rows.
These are host dispatch counts. They establish neither device completion
nor a speedup. Other subgraphs need separate capture and replay evidence.

### Remaining entries from the 18:30 UTC feed

DeepSeek reviewed the five remaining proposals against a single SM75 GPU
running CUDA text inference. None supplies a new Qwen4 speed comparison.

| Proposal | Decision for this deployment |
|---|---|
| [#34619](https://github.com/ggml-org/llama.cpp/pull/34619) | Skip the tensor-parallel AllReduce path on a single GPU. |
| [#36136](https://github.com/ggml-org/llama.cpp/pull/36136) | The expert matrix-vector implementation targets WebGPU. |
| [#36135](https://github.com/ggml-org/llama.cpp/pull/36135) | The prefill changes target AMD RDNA 2 through Vulkan. |
| [#36134](https://github.com/ggml-org/llama.cpp/pull/36134) | Track separately for CUDA pooling correctness. |
| [#36138](https://github.com/ggml-org/llama.cpp/pull/36138) | Check clients for conflicting token limits and completion counts before changing request validation. |

### Merge check for #35548

The [18:39 UTC merge](https://github.com/ggml-org/llama.cpp/commit/e87e6459b5c1c7cb0e4262b47b70b84c98eb032c)
retains the [F8_E4M3 condition for routed few-row dispatch](https://github.com/ggml-org/llama.cpp/blob/20949c2b532cb800f4d6f58a54be2875fc5ecbdb/ggml/src/ggml-cuda/mmq-few.cu).
Shared helper changes also touch NVFP4. The active IQ3 and IQ4 expert
tensors remain outside the new routed path. Keep the existing decision
to skip a local benchmark for this change.

### Dense activation reuse in #35006

[PR 35006](https://github.com/ggml-org/llama.cpp/pull/35006) extends the
[conversion scratch infrastructure](https://github.com/ggml-org/llama.cpp/pull/34122)
for dense quantized matrix multiplication. The local performance branch
at 0f1e7a1 lacks that infrastructure.

The archived single-token graph contained 50 adjacent RMS normalization
and multiply pairs. None fed the activation input of the 545 dense matrix
multiplications when tracing through view and reshape operations. In the
first layer a scale reshape separates normalization from multiplication.

This decode graph cannot establish the prefill layout. Before considering
a backport, check a multi-row prefill graph for eligible producer and
consumer pairs. The proposal targets dense operations and provides no
direct evidence of faster routed expert computation on this machine.

The available layout dump has one 5,282-node graph. The capture filter
selected a single-token gated delta network and deduplicated by node
name and graph size. A wide internal matrix alone cannot establish
multi-token prefill. A future capture should tag the actual microbatch,
request phase and graph split, retain source types, strides and view
relationships, and record dense MMQ dispatch for more than eight rows.

### 19:02 UTC upstream update · Shared expert gate and up projections

The [#34719 description](https://github.com/ggml-org/llama.cpp/pull/34719)
at head `9b0d46f1075b` describes packing the fused GLU output for a dense
down projection via #34122. The timestamp alone does not establish a code
change. This check covers the description and local dispatch, without a
revision diff.

At TuringServe `ca803f8`, `src/models/qwen4exp.cpp` builds a dense shared
expert separately from the routed experts. Archived nodes 90–93 show gate
and up projections to 512 channels, SwiGLU, then a 2,048-channel shared
output for one token. Keep the cached verification decision unchanged.
For a future prefill trace, more than eight rows excludes the local MMVQ
branch but does not guarantee MMQ. Look for fused gate/up execution,
a dense MMQ down projection and a matching packed scratch write and read
in the same invocation. This producer differs from the RMSNorm and scale
pair in #35006. Neither reuse nor a performance gain is established.

### 19:15 UTC · Which dense MMQ implementation should be profiled?

Check the compiled architecture before using the DP4A threshold to plan a
prefill sweep. At TuringServe `d46a6b8`, for a supported quantization with
cuBLAS forcing disabled, `ggml/src/ggml-cuda/mmq.cu` accepts Turing MMA
before reaching the NVIDIA DP4A fallback's 64-row cutoff. Forcing MMQ
does not force DP4A. This eligibility check alone cannot identify the
winning dispatch branch.

For an SM75 device compilation, `common.cuh` defines
`TURING_MMA_AVAILABLE` and `mmq.cuh` selects `vec_dot_mma`. The signed
integer helpers in `mma.cuh` use multiple `m8n8k16` operations on Turing.
[NVIDIA's PTX specification](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)
lists SM75 as the minimum target for this INT8 shape. Check the actual
device image and join direct or capture selections to the relevant
prefill request before attributing execution to this path. Replay alone
provides no fresh selection. No speedup was measured.

### 19:17 UTC · Archived build evidence

All four cross runs record the same CUDA library digest (SHA-256 prefix
`353f915b0fd5`) and map the same library path and inode. The corresponding
build directory targets architecture 75 with both cuBLAS and MMQ forcing
off. All 22 MMQ CUDA translation units list both compute_75 and sm_75 in
the compilation database. The database describes build commands. No
archived record binds the resulting device image inventory to that library
digest. Treat SM75 as the configured target and leave actual kernel
execution unverified.

### 19:18 UTC · Stream-K and prefill tile scheduling

A [curated GPU reading list](https://github.com/wafer-ai/gpu-perf-engineering-resources)
led to [Osama et al., Stream-K](https://arxiv.org/pdf/2301.03598). The
paper distributes inner-loop work across processors to reduce imbalance
from partly filled waves of output tiles. Its A100 floating-point GEMM
measurements cannot predict quantized SM75 performance.

TuringServe already cites the paper in `ggml/src/ggml-cuda/mmq.cuh`.
At `5245a99` the NVIDIA direct MMQ path enables Stream-K for compiled
Volta or newer targets. The split wrapper also requires the full column
range. For eligible launches, divide output tiles by SM count rounded up
to get waves. At 90% or greater tile occupancy across these waves, the
grid uses one block per tile. Below that threshold it uses one block per
SM. A nonzero remainder of tiles divided by grid blocks triggers a
temporary buffer and a separate reduction. Check actual tile geometry,
split coverage and reduction dispatch before proposing a threshold change.

The technical-reference and curated searches surfaced distinct checks.
The first used a coordinator lookup plus local review, the second a
separate agent. A source already in the code can still fill a gap in
review notes. This single comparison provides no estimate of search yield.

### 19:20 UTC · Conditional 56-token Stream-K example

Assume a 36-SM Turing device, dense Q8_0 MMQ, one channel and sample,
full columns, Stream-K enabled and at least 48,384 bytes available per
block for shared memory. The tile search in `mmq.cuh` skips width 56
because widths from 48 require multiples of 16. Width 64 covers 56
tokens in one tile column. Tile height is 128.

| K | M | Output tiles | Integer wave efficiency | Grid blocks | Fixup |
|---:|---:|---:|---:|---:|---|
| 2048 | 512 | 4 | 11% | 36 | Yes |
| 512 | 2048 | 16 | 44% | 36 | Yes |

Both tile counts leave a remainder modulo 36. Each launch would request
36 × 64 × 128 floats (1,179,648 bytes) for the reduction. This is a
workspace size, not measured traffic. These hypothetical shapes do not
establish actual dispatch, allocation cost or a reason to change defaults.
