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
