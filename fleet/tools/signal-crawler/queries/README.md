# Inference link triage

Run with psql against signal_crawler using a read-only connection and
`-X -v ON_ERROR_STOP=1 -f inference-leads.sql`. This view ranks up to 30
GitHub repositories, pull requests and arXiv abstracts linked from
eligible social posts. The rank reflects keywords in the referring post.
A bare mention of MoE is insufficient. Grouping by URL removes exact repeats.
Linked posts may repeat one claim. The latest observation is not a publication
date or proof that a discovery is new.

## Review example, 2026-12-28 UTC

Two retained posts linked to [llama.cpp pull request 35101](https://github.com/ggml-org/llama.cpp/pull/35101).
The queue assigned priority 2. GitHub reported the proposal open and unmerged
at review. Its description addresses precision when comparing indexer keys and
bounds on top-k selection. Keep it as a correctness watch item. There is no
evidence here that the Qwen4 benchmark exercises that kernel or that the
change speeds up local inference. Exclude it from tonight’s performance trials.

## Upstream review, 2026-12-28 UTC

The first 30-PR upstream refresh returned 11 keyword matches. The highest
ranked was [llama.cpp #33595](https://github.com/ggml-org/llama.cpp/pull/33595).
Its description concerns Inkling 2 short-convolution prefill with in-place
state. Exclude it from the Qwen4 trial queue. The Qwen4 graph in
`src/models/qwen4exp.cpp` builds convolution state and applies SSM_CONV
followed by SiLU. The CUDA backend in `ggml/src/ggml-cuda/ggml-cuda.cu`
already has a conditional fusion matcher for that pair. Static inspection
does not establish that the running model takes the fused route.

Revisit only with a local trace showing a relevant unfused operation and
compatible state layout. For closer prior art inspect
[the GDN state proposal](https://github.com/ggml-org/llama.cpp/pull/33868)
and [tiled prefill](https://github.com/ggml-org/llama.cpp/pull/34386).
Neither establishes performance on the target Turing GPU.
