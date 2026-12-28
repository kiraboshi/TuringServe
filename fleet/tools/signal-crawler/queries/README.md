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
