# Test Report — Inference Engineering Skill Pack v0.3.2-draft

**Date:** 2026-12-28
**Pack version:** 0.3.2-draft
**Test:** `tests/validate_pack.py`
**Result:** **394 checks passed, 0 failed** (337 static; 57 live-evidence).

## Command

```sh
python3 tests/validate_pack.py \
  --evidence-root ${DEEPSEEK_EVIDENCE_ROOT}
```

## Checks

Static checks cover:

- all eight skill directories, frontmatter names, descriptions, and required sections;
- relative links and Markdown table widths across the pack;
- every fenced JSON block, including ordering and required fields in the evidence-schema example;
- live-test wording that must survive future edits (`read_bytes` versus logical traffic, optional counters versus safety telemetry, self-contention, the decaying-LFU policy, three verdicts, and the paired-trace fixture);
- the mixed-quantization expert-size reconciliation: 6,912,000 / 7,649,280 / 9,123,840 B per-layer blocks, 1,800.4 MB/token, byte-cap ranges (44–58 / 117–155 / 353–466 blocks), the HostTier/GPU admission distinction, and withdrawal of the uniform-block examples;
- the 6,960-access / 7,680-request decay-boundary caveat;
- absence of the withdrawn 4.79 MB and 1,149 MB/token figures from the skills and local context.
- the parity schema: `hash_input_kind` (`raw_bytes`, `normalized_text`, or `token_ids`), per-case `stop_reason`, `generated_count`, `cached_prompt_count`, and `reset_policy`, plus the allowed label set and exact-label consistency;
- the Qwen4 overnight lesson: "3/3 reference hashes" and "64/64 identical texts" are labeled text-only agreement, not token parity; a changed EOS/length stop or cache reuse cannot pass token parity or matched timing;
- loader status in the README (loaded into the DSH user skills root) and the per-case parity table in the run-packet template.

Live-evidence checks recompute, from the preserved baseline and trace artifacts:

- 96 generated tokens, no archive difference, 323 resident matrices, and 6,030,058,112 B allocated in the code case;
- 54/54 NLL exact across the five quality cases and the per-case reference agreement;
- the quiet repeat's exactness and performance fields, plus preflight and in-run PSI;
- the paired trace's 29 positions × 40 layers = 1,160 route rows in both arms, 8/8 NLL exactness, 7/8 reference agreement, and the recorded route-digest match;
- paired PSI medians and the single `TS_DS_IO_TRACE` environment difference;
- identity-map path keys and SHA-256 values.

## Installed DSH path check

After loading, a one-off check resolved the 11 installed documents (eight
skill entrypoints plus `README.md`, `REVIEW.md`, and `TEST-REPORT.md`) and 74
Markdown links; **0 links were broken**. `~/.dsh/tests` and the shared documents
link to the source pack, so the installation does not create a second copy.
`validate_pack.py` itself checks the source pack; it does not exercise the
installed symlink paths.

## Limits

These are document and artifact checks. They do not rerun the model, verify the route digest independently of the stored checker output, measure skill invocation, or establish that the pack improves task outcomes. The paired trace had one run per arm in fixed order and ran with `TS_DS_EXPERT_MIB=0`; cache replay remains illustrative. Links outside the pack assume the surrounding fleet workspace, so the archive was not tested as a standalone extraction.
