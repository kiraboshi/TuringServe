# Qwen4 social research review · 28 December 2026

**Check the GSQ-RCO loader and memory requirements first.** The candidate
uses the same Qwen4-35B-A3B base as the current hybrid deployment. The
smallest published GPU footprint exceeds the local 8 GiB budget. A useful
comparison depends on compatible offload and separate embedding-table
support. No weights were downloaded for this assessment.

## What surfaced

Lead's [12:06:17 UTC snapshot](aggregate.json) counted 2,558 current posts
from Bluesky and Mastodon after excluding 135 test records. Removing posts
flagged as bots, feeds, mirrors or reblogs left 2,121. Of these, 168 (7.9%)
linked to 146 distinct primary artifacts, including repositories, papers
and model cards. This broader review covers more artifact types than the
32-link automated GitHub and arXiv queue. The counts measure coverage,
not the number of new discoveries.

## Live snapshot at 18:22:50 UTC

The [second snapshot](aggregate-1822.json) counted 2,990 live posts across
Bluesky (1,612) and Mastodon (1,378), excluding 135 fixtures. Compared
with 12:06:17 UTC, the live count rose by 432 and the clean count by 366. Primary links appeared in 179 of 2,487 clean posts
(7.2%, down from 7.9%). Eight artifact URLs entered the snapshot and
none dropped out. The 154 distinct links include previously known projects.

**Keep the benchmark model pinned.** One post linked to the highest-scoring
addition, [Unsloth Qwen4 GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/b068eeccbecff93347583944ec4d42bca763b8ce/UD-Q2_K_XL).
Its two UD-Q2_K_XL filenames match the [benchmark manifest](https://github.com/kiraboshi/TuringServe/blob/3ddd030057766414d24ba7ae5f9c445922a47040/docs/evaluation/q4-hybrid/identity.json).
Only shard 2 has the same SHA-256. Shard 1 starts with `ba1ed0ef5fb6`
upstream and `f24fad17c2c4` in the manifest. This metadata comparison
does not identify what changed. Record both hashes before pooling runs
and treat a changed pair as a separate baseline. No model files were fetched.

### Reproducing the benchmark model

Both shard names and full LFS SHA-256 values match the benchmark manifest
at [Unsloth revision 96e5c3b](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/96e5c3b00468ea3104ada0e887e6cd2d0b16f605/UD-Q2_K_XL).
This was the newest matching pair among the 25 revisions checked.
The next newer entry, [4227bd6](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/4227bd673ac156ccf4b04a2c3779a43ab8aebd42/UD-Q2_K_XL),
already differs on shard 1. Use the matching revision and verify both
hashes for reproduction. Multiple revisions share the same pair, so the
hashes alone cannot identify the original download revision.

The archived local digest record from 11:38 UTC matches both full hashes
in the benchmark manifest. The later cross-prompt launch checks verified
that the shards were mapped and the backing inodes matched. They did
not recompute the full shard hashes. Use the original digest record for
historical identity and avoid inferring current file contents from the
upstream repository head.

### What changed between shard revisions

The installed first shard and the first shard at 4227bd6 both contain
16,161,538,144 bytes. Their first 11,006,560 bytes match, including the
70 metadata entries, 911 tensor descriptors and alignment padding.
The SHA-256 of this prefix is
`2769eb306ec68649a04acc90ed23395138715c1bf36727c37693c1f87ee33a51`.
The full-file mismatch therefore falls in the data region. Header checks
cannot distinguish changed weights from changed padding between tensors.
Only header ranges were retrieved for this comparison.

### Cache traffic in the archived mode 2 diagnostic

After excluding 16 warmup steps and the measured prefill, the 383 decode
steps recorded 13,421 misses in 367,680 expert lookups and zero bypasses.
Perfect residency could avoid at most 5,771,984,896 logical weight bytes
in this trace, averaging 14.37 MiB per step.

Use rows 18–400 of the 400-row trace for this calculation. Filtering
by 120 inline projections alone would include 15 warmup steps. The first
of 384 output tokens came from prefill. Over the remaining 383 steps,
the cumulative sleep counter increased by 15,320, exactly 40 per step.
At 150 microseconds per request to sleep, this sums to 6 ms per step.
Reducing that setting to 100 would lower requested sleep by 2 ms per step.
Queued GPU work can continue during the sleep. The stopped comparison
yielded no measured latency effect for this profile.

The [host staging timer](https://github.com/kiraboshi/TuringServe/blob/754046f47b7df3a8559394ec685609f8ca84e745/ggml/src/ggml-cuda/moe_cache.cuh#L705-L717)
totaled 58.821 ms around copy submission. Device transfers can overlap
other work, and the 3,908.101 ms of ID waits include other stream activity.
Neither number bounds recoverable latency. The warmup also exceeded the
1% memory pressure limit at 2.203%. A timing claim would require a clean
comparison and device timing that accounts for overlap.

## Decisions in priority order

| Source | Decision | Next check |
|---|---|---|
| [GSQ-RCO Qwen4](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | Check compatibility | Compare Q2_K_XL tensor types and table format with the existing UD-Q2_K_XL loader. Estimate GPU, host and SSD requirements before any benchmark. |
| [Strata](https://github.com/Niko1221/Strata) | Revisit a known runtime | Earlier PR records already reference the project. Verify the RTX 20-series path and distinguish its offload policy from model changes. |
| [RTAQ](https://arxiv.org/abs/2611.37751) | Improve quality tests | Check premature termination, stop reasons and generated lengths on long reasoning prompts when comparing low-bit builds. |
| [Joint runtime optimization](https://arxiv.org/abs/2612.31103) | Watch | Active expert and precision changes need a separate quality budget. The paper evaluates other hardware and models. |
| [chonk.cpp](https://github.com/V3sr/chonk.cpp) | Inspect implementation | Determine whether expert fetch overlaps compute on Turing and which quality compromises apply. |
| [Swift-Qwen4](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF) | Defer | A derivative model would confound a comparison of quantization alone. |

These are decisions from a manual review of primary pages. Published
performance claims remain unverified on this machine. The scheduled social
queue and [upstream PR review](../../tools/signal-crawler/ops/upstream-triage-20261228.md)
operate separately from this snapshot. No automated promotion or model
selection follows from these rankings.

## GSQ-RCO compatibility check

The [Q2_K_XL allocation manifest](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/5b8788d17dd22efd7ba0b78c05ac2d02ce35a121/tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL.rco-allocation.txt)
lists the following routed expert projections for blocks 0 through 39.
The three Q4_K projections in block 40 are outside this text baseline.

| Tensor type | Projections |
|---|---:|
| IQ3_S | 44 |
| IQ2_S | 28 |
| IQ2_XXS | 21 |
| IQ2_XS | 19 |
| IQ3_XXS | 5 |
| IQ1_S | 3 |

The package name alone would give a misleading dispatch prediction.
None of these 120 projections uses Q2_K. The optional
[project_shape path](../../../ggml/src/ggml-cuda/moe_cache.cuh#L413-L424)
accepts only IQ3_XXS, IQ3_S and IQ4_XS subject to shape constraints.
At least 71 projections fall outside that type filter. The baseline uses
project mode 0, so this finding alone does not establish loader failure.
Check generic CUDA dispatch and expert slot strides for all six types.

The [model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/5b8788d17dd22efd7ba0b78c05ac2d02ce35a121/README.md)
lists a separate n-gram table. The local [split loader](../../../src/llama-model-loader.cpp#L615-L665)
checks split naming and indices. The [Qwen4 model](../../../src/models/qwen4exp.cpp#L75-L87)
reads PLE metadata. Confirm table pairing, tensor layout and available
memory before a load test. This review used metadata only.

### Split-pool compatibility under the measured settings

The fixed-budget runs used 40 cache layers, split pools enabled and
project mode 0. [Generic MMVQ](../../../ggml/src/ggml-cuda/mmvq.cu)
and [MMQ](../../../ggml/src/ggml-cuda/mmq.cu) contain dispatch cases for
all six types. The [decode cache](../../../ggml/src/ggml-cuda/moe_cache.cuh#L493-L509)
adds a separate requirement. With split pools enabled, expert bytes must
equal the selected [pool stride](../../../ggml/src/ggml-q4-pools.h#L19-L31).

Assuming contiguous 2,048 × 512 expert matrices with 256 values per
[quantization block](../../../ggml/src/ggml-common.h), each matrix
contains 4,096 blocks. The table compares calculated bytes to the selected
pool. Verify the actual GGUF dimensions and runtime nb[2] before a trial.

| Type | Bytes per block | Calculated expert bytes | Pool stride | Size match |
|---|---:|---:|---:|---|
| IQ3_S | 110 | 450,560 | 450,560 | Yes |
| IQ3_XXS | 98 | 401,408 | 401,408 | Yes |
| IQ2_S | 82 | 335,872 | 401,408 | No |
| IQ2_XS | 74 | 303,104 | 401,408 | No |
| IQ2_XXS | 66 | 270,336 | 401,408 | No |
| IQ1_S | 50 | 204,800 | 401,408 | No |

Under those assumptions, 49 of 120 projections pass this size test and
71 would bypass the split-pool decode cache. This count cannot predict
traffic or latency. Before allocating a GPU window, check the unsplit
layout and staging fallback for the smaller projections. Keep this
candidate separate from comparisons that assume equal cache coverage.

### Unsplit and streaming alternatives

At a 4,500 MiB budget with 40 cache layers, the [unsplit layout](../../../ggml/src/ggml-cuda/moe_cache.cuh#L232-L240)
uses 560,560 bytes per slot. It fits 8,417 slots versus 10,920 split
slots. Under the contiguous shape assumptions above, both IQ3 types divide
the slot stride evenly. The four narrower types need row alignment.
The [offline check](check_slot_layout.py) exhaustively tested both matrix
orientations at every slot and found enough padding in each case.
Run `python3 check_slot_layout.py` to reproduce the arithmetic.

If the cache path declines a tensor, the [staging path](../../../ggml/src/ggml-cuda/moe_cache.cuh#L802-L877)
copies selected experts and remaps their IDs, or copies the whole layer
when at least three quarters of experts are selected. It then dispatches
MMVQ or MMQ. This is a source-level feasibility check. The script models
layout only and does not test loading, kernel execution or output quality.
For a future trial, verify real strides and compare bytes staged and
cache hits at equal memory budgets before interpreting throughput.

The [allocator](../../../ggml/src/ggml-cuda/moe_cache.cuh#L913-L941)
reserves 640 MiB plus 200 MiB of staging headroom on this path.
A full 4,500 MiB budget therefore requires at least 5,340 MiB free at
allocation time and a successful device allocation. For the 8,417-slot
case, use 40 cache layers with split pools and admission disabled. Record
the runtime slot count and available memory. A smaller allocation or a
disabled cache invalidates a comparison against that capacity.

## Follow-up on the four MoE links in the social queue

DeepSeek reviewed the primary sources on 28 December. These leads overlap
the broader review above. Count each artifact once across the two lists.

- **Check [Strata](https://github.com/Niko1221/Strata) for compatibility.**
  First establish whether both engines can load the identical local weights,
  tokenizer and separate embedding table within 8 GiB. If they can, compare
  token IDs and negative log likelihood before measuring throughput, peak
  resident memory and SSD reads. A change of quantization would require a
  separate comparison.
- **Watch [joint runtime optimization](https://arxiv.org/abs/2612.31103).**
  Look for reproducible calibration data and code before evaluating changes
  to routing or precision on Qwen4.
- **Watch [M3MoE](https://arxiv.org/abs/2612.33424).** Its layer sensitivity
  method could guide profiling. Visual token routing results do not establish
  a gain on local text generation.
- **Skip a local [Hy4.1 Flash](https://github.com/tencent-hunyuan/hy4.1-flash)
  trial.** The model differs in size and architecture. Track its Engram table
  offload separately for ideas about moving large lookup tables.

## Checking prior mentions

Run the offline checker from this directory with the triage log and any
available research indexes. For example,

```sh
python3 upstream_dedup.py --triage ../../tools/signal-crawler/ops/upstream-triage-20261228.md --repo ggml-org/llama.cpp 34310 36126 36050
```

Add `--index PATH` for each Markdown index or JSON file with a `seen_keys`
collection. The checker reports matching references by repository, kind
and number. Bare repository references default to pull requests. A hit
shows a prior mention. Check the cited revision and decision before
skipping review of an updated proposal.
