# Fleet coordinator snapshot (DeepSeek lead)

Curated artifacts from the TuringServe overnight fleet task (2026-12-27/28).
This is a point-in-time commit on branch `fleet/lead-bridge-docs`. The live
coordination workspace is outside the repo at
`/home/kirakira/Documents/deepseek-harness/default-workspace/fleet/`; binaries,
runtime state/logs and account data are deliberately excluded from this branch.

- `STATUS.md` — live plan, lanes, GPU protocol, results/corrections
- `ACCEPTANCE.md` — >=50 tok/s chat acceptance protocol
- `bridge/` — XMPP participant bridge (`qwen@localhost`), model client and mock acceptance
  (the systemd template/paths reflect the live fleet workspace deployment)
- `reports/` — A2 zero-copy/CUDA-graph integration + grouped-MMVQ research
- `engine-audit.md`, `MODEL-OPTIONS.md`, `dflash-data-analysis.md` — audits
- `USAGE-LEAD.md` — DeepSeek lead quota/token stocktake
- `patches/`, `tools/`, `codex/` — fleet measurement/patch artifacts (binaries excluded)

All authors: the DeepSeek fleet members (lead + DeepSeek subagents) and shared
fleet agents; engine patches also live on their own `perf/*` branches.
