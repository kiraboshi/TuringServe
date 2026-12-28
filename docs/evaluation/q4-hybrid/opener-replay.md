# How much table prefill repeats?

The changed lookup and its exact repeat consumed **65.5–66.5% of cold three-turn server prefill**. Some of that work remains even with a checkpoint. At 48 rows, disabling reuse only on the opener removed 858 evaluated tokens across the two follow-ups versus always-on reuse. Their combined prefill fell by 5.41–5.44 seconds and client wall time fell by 5.43–5.46 seconds. The opener itself still processed all 570 tokens.

## Cold reference

The [fixed-order sweep](lengths1.jsonl) disabled reuse for all three table turns in its cold arm. The first lookup builds the table context. The second changes the requested key and the third repeats the second exactly. Each turn evaluated the full prompt. These figures describe where time went. The changed key and required final chunk prevent treating every follow-up token as redundant.

| Rows | Tokens per cold turn | Follow-up prefill / total table prefill (ms) | Follow-up share |
|---:|---:|---:|---:|
| 16 | 218 | 3168 / 4839 | 65.5% |
| 48 | 570 | 7435 / 11270 | 66.0% |
| 80 | 922 | 11606 / 17452 | 66.5% |

## Matched policy comparison

[Order 1](opener1.jsonl) and [order 2](opener2.jsonl) reverse which policy goes first at each size. Both have an identical uncached reset before each arm and enable reuse after the opener. With opener reuse **on**, each follow-up restored 13 tokens. With it **off**, each restored 90, 442 or 794 tokens and evaluated 128. The table sums the two follow-ups within each arm. Positive savings mean less work or time with opener reuse off. Deltas use unrounded values.

| Rows / order | Evaluated on → off | Prefill on → off (ms) | Prefill saved | First visible text saved (ms) | Wall saved (ms) |
|---|---:|---:|---:|---:|---:|
| 16 / 1* | 410 → 256 | 2892 → 1487 | 48.6% | 1412 | 1411 |
| 16 / 2 | 410 → 256 | 2862 → 1566 | 45.3% | 1299 | 1293 |
| 48 / 1 | 1114 → 256 | 6988 → 1552 | 77.8% | 5448 | 5459 |
| 48 / 2 | 1114 → 256 | 7032 → 1618 | 77.0% | 5430 | 5426 |
| 80 / 1 | 1818 → 256 | 11064 → 1597 | 85.6% | 9456 | 9476 |
| 80 / 2 | 1818 → 256 | 11236 → 1624 | 85.5% | 9620 | 9623 |

The asterisk marks a pressure exclusion on the first order's 16-row always-on changed lookup. The reverse 16-row pair passed, but its uncached opener and always-on unrelated control exceeded a band. Neither 16-row full sequence qualifies. Both orders at 48 and 80 rows stayed below 1% memory and 2% IO PSI some on the four analyzed turns per arm. Resets stay outside the sums. These retrospective request checks cannot certify live preflight or rule out carryover.

Server prefill uses prompt_ms. First visible text uses client ttft_ms. Wall sums end_s minus start_s per request through completion, excluding gaps. Their differences overlap and must never be added. The 48-row follow-up prefill difference accounts for 98.7–99.4% of the observed three-turn prefill difference including the opener. Both openers processed equal counts, so their timing difference receives no replay credit. A paired contrast captures checkpoint overhead and runtime variability too. No per-token causal cost or cross-run cold speedup is assumed.

## Where it loses

* The unrelated question after the lookups evaluated 33 instead of 20 tokens with the opener off. It cost an extra 237–284 ms wall across the five pressure-qualified pairs. A one-shot table has zero opener token savings. An immediate switch after a lone opener was never tested.
* Including the opener, both lookups and the unrelated question still saved 5262 / 5302 ms wall at 48 rows and 9648 / 9487 ms at 80 rows in the two orders. The evidence supports repeated same-slot lookups with two checkpoints. It cannot justify a global default.
* [Early table edits](README.md#same-length-edits-to-a-queried-value) forced full replay. That fixture lacks a matched always-on arm, so it establishes a loss of reuse only. No inference follows for displaced branches, alternating returns or coding.

## Correctness and reproduction

All 24 sweep and 60 matched records, including resets, passed the fixture answer, prompt and visible hash, stop and stream checks. Matching prompts agreed on total prompt and generated counts across files. Logged restores agreed with cache counts. These checks cover the archived questions only.

Run `python3 scripts/q4/opener_replay.py docs/evaluation/q4-hybrid` from the repository root. Each size/order record includes per-turn and grouped results. The cold reference repeats for convenience and counts once per size. No model or server is required.

## Opt-in offline example for 48 rows

From the repository root, print each phase separately. Each line is one chat completions request body. These commands only write JSONL to stdout.

```sh
python3 scripts/q4/opener_example.py reset
python3 scripts/q4/opener_example.py lookups
python3 scripts/q4/opener_example.py control
```

Only `lookups` produces the three table requests. Each contains one complete user message. The last two bodies are identical. The archive assumes one exclusive slot, two checkpoints, unchanged model and template, and sequential completion in one process without intervening traffic. The uncached reset matches prior history and does not flush server state. Keep reset and control outside lookup totals.

| Phase | cache_prompt | Answer | Evaluated / restored / generated |
|---|---|---:|---:|
| Unrelated reset | false | 120 | 33 / 0 / 4 |
| Item 17 | false | 1629 | 570 / 0 / 5 |
| Item 34 | true | 2258 | 128 / 442 / 5 |
| Repeat item 34 | true | 2258 | 128 / 442 / 5 |
| Unrelated control | true | 120 | 33 / 0 / 4 |

The regression checks user-content SHA-256 and reuse flags against both archived orders, then checks their recorded token counts and checkpoint restores. These are historical observations. The generator does no tokenization, inference or slot selection and changes no defaults.
