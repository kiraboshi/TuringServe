# DFlash2 / MTP speculative decoding — raw-data analysis

Read-only analysis by `spec-data`, 2026-12-27. No GPU, build, server, or service
action was taken; nothing outside `fleet/` was modified.

Sources:

- `can-y/work/pilot/{dflash1,dflash3,dflash5,dflash7,wideflash7,mtp3,dflash3trace,dflash1long,exact0,exact0long}.log`
- `can-y/outputs/Qwen4-verification.md`, `Qwen4-rollback.md`, `Qwen4-staging.md`
- `can-y/work/pilot/trials.csv`, `trial.py`, `verify.csv`, `wide.csv`, `verify-io.csv`, `wide-io.csv`
- `can-y/work/roll/{full,ring3,fused3,fdprobe3}.log` (secondary, exploratory)
- `can-y/outputs/TuringServe/src/models/dflash.cpp`, `common/speculative.cpp`,
  `tools/server/server-context.cpp`, `ggml/src/ggml-cuda/moe_cache.cuh` (to interpret counters)
- `fleet/STATUS.md` and `fleet/engine-audit.md` for the fleet's existing per-task figures

Conventions and caveats:

- All tables below **exclude the 16-token warmup**. Short runs are the two 64-token
  benchmark prompts; long runs are the two 384-token prompts. The 64-token
  `dflash3trace` run is one prompt plus its warmup.
- "Draft step" = one `common_speculative_draft` call, which is also one target
  verify batch. The `statistics` counter `#calls(b,g,a)` fields are
  `n_call_begin`, `n_call_draft`, `n_call_accept`; the middle value is the
  draft-call count. Per-request values are the deltas of the cumulative counter.
- The `statistics` fields `#gen tokens` and `#acc tokens` are **not** the slot's
  accepted-draft counts. In `dflash3trace`, cumulative `#acc tokens` was 51 while
  the actual 64-token request accepted 24 drafts. Use the per-request
  `draft acceptance = accepted / generated` line, which matches the trace.
- TTFT and decode tok/s are the client-measured `trials.csv` columns; decode tok/s
  is the mean of the two per-request server-reported rates (the 384-token mean
  differs by 0.02 from the aggregate-weighted value in the handover).
- Acceptance per proposed token, acceptance per draft call, and emitted tokens
  per draft call are different denominators. They are kept separate here.

## 1. Run inventory

### 64-token runs (warmup excluded; 128 emitted tokens per row)

| Run | n_max | draft/verify steps | drafted | accepted | accepted/proposed | accepted/step | emitted/step | decode tok/s | mean TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| exact0 (no draft) | 0 | 0 | 0 | 0 | – | – | – | 21.69 | 1166.1 |
| mtp3 | 3 | 40 | 119 | 60 | 50.4% | 1.50 | 3.20 | 20.37 | 1229.6 |
| dflash1 | 1 | 62 | 62 | 45 | 72.6% | 0.73 | 2.06 | 24.79 | 1050.1 |
| dflash3 | 3 | 43 | 128 | 50 | 39.1% | 1.16 | 2.98 | 19.37 | 1114.6 |
| dflash5 | 5 | 39 | 189 | 49 | 25.9% | 1.26 | 3.28 | 16.27 | 1078.0 |
| dflash7 | 7 | 38 | 252 | 51 | 20.2% | 1.34 | 3.37 | 8.64 | 1048.3 |
| wideflash7 (`TURINGSERVE_Q4_WIDE=1`) | 7 | 38 | 252 | 51 | 20.2% | 1.34 | 3.37 | 14.29 | 1053.5 |

`accepted/step` = accepted draft tokens per draft/verify call. For example
mtp3 has 40 calls and 60 accepted drafts; dflash7 has 38 calls and 51 accepted
drafts. This is the number that stays roughly flat-to-rising as depth grows.

Note the accepted-total lower bounds: with one acceptance per call if only
position +1 could ever be accepted, mtp3 (60 > 40), dflash3 (50 > 43),
dflash5 (49 > 39) and dflash7 (51 > 38) each **must** have accepted tokens at
positions beyond +1. That is a counting argument independent of the trace
parsing.

### Trace, long and baseline runs

| Run | n_max | emitted | draft steps | drafted | accepted | accepted/proposed | accepted/step | emitted/step | decode tok/s | mean TTFT ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dflash3trace (one prompt) | 3 | 64 | 22 | 65 | 24 | 36.9% | 1.09 | 2.91 | 20.05 | 1053.7 |
| dflash1long (384-token prompts) | 1 | 768 | 382 | 382 | 276 | 72.3% | 0.72 | 2.01 | 24.10 | 1051.2 |
| exact0long (384-token prompts) | 0 | 768 | 0 | 0 | 0 | – | – | – | 21.86 | 1063.5 |

The `dflash3trace` row comes from a single client request in `trials.csv`; its
log has warmup plus one prompt. The 384-token rows use two prompts.

Where data is missing:

- No per-position breakdown exists for mtp3, dflash5, dflash7, wideflash7, or
  dflash1 (n_max=1 is position +1 only). Only the 64-token dflash3 trace has it.
- No trace, recompute-graph count, or verify/recompute wall-time split exists
  for dflash5/dflash7/mtp3. `dflash7` in particular has no measured target
  verify time in these files, only total decode time and draft time.
- The trace covers only the first of the two dflash3 prompts.
- No stochastic sampling, EOS, multi-turn, or cache-reuse runs for these paths.

### Measured emitted tokens per call and draft/verify cost

| Run | steps | emitted/step | draft ms/call | verify ms/call | post-rejection recompute |
|---|---:|---:|---:|---:|---|
| dflash3trace (64 tok) | 22 | 2.91 | 8.8 (192.8 ms total) | 88.8 (22 verify graphs, 1954.2 ms) | 17 graphs, 42.5 ms avg, 722.1 ms total |
| dflash1 | 62 | 2.06 | 4.1 | not traced | not traced |
| dflash3 | 43 | 2.98 | 8.9 | not traced | not traced |
| dflash5 | 39 | 3.28 | 11.6 | not traced | not traced |
| dflash7 | 38 | 3.37 | 12.2 | not traced | not traced |
| mtp3 | 40 | 3.20 | 10.4 | not traced | not traced |

`dflash3trace` totals for its 64-token request: 22 draft calls, 65 drafts, 24
accepted, 22 target verify graphs (one is width 3 because the final call had
`n_draft=2`), 17 replay graphs, 22 checkpoint updates (~25 ms) and 17 checkpoint
loads (~19 ms). The 64-token request's server eval time was 3192.7 ms. The
budget is therefore: 2676.3 ms verify+recompute, 192.8 ms draft, ~44 ms
checkpoint update/load, ~279 ms other (sampling, DFlash process/injection,
graph and CPU overhead). All of these are one-prompt observations, not repeats.

For dflash7, the second 64-token prompt took 18 calls and the first 20 calls
(64/20 = 3.20 and 64/18 = 3.56 emitted tokens per call); both used 64-token
outputs. Its average draft cost is ~12.2 ms/call, but there is no trace to split
its target verify cost.

## 2. Per-position acceptance: what the data says about the "+2..+7 broken" hypothesis

### Reconstructing position outcomes from the trace

For each draft call in `dflash3trace`:

- the verify graph has width `n_draft + 1`;
- if there is no following replay graph, all `n_draft` proposals were accepted;
- if the next decode graph has `recompute=1` and width `w`, the accepted prefix
  length is `a = w - 2`. This was validated by rebuilding the warmup
  (11 drafts, 8 accepted) and the 64-token request (65 drafts, 24 accepted)
  exactly against the per-request slot acceptance lines.

The resulting 64-token request (22 draft calls) has match histogram
(accepted calls / accepted tokens): 0 matches: 9 calls; 1: 6 calls; 2: 3 calls;
3: 4 calls. That sums to 24 accepted drafts, exactly the slot's 24/65. (This
also reproduces codex's `9/6/3/4` reconstruction.)

| Position | Offered | Accepted | Per-proposal (marginal) | Conditional on prefix accepted |
|---|---:|---:|---:|---:|
| +1 | 22 calls | 13 | 59.1% | 13/22 = 59.1% |
| +2 | 22 calls (all have `n_draft>=2`) | 7 | 31.8% | 7/13 = 53.8% |
| +3 | 21 calls (`n_draft>=3`) | 4 | 19.0% | 4/6 = 66.7% |

Attempts for +2 are 22 because every call proposes at least two tokens; the
conditional denominator is 13 because only the calls whose +1 was accepted can
test +2. For +3, six calls reached position 3 (4 full accepts of 3 and 2 calls
that accepted 2 of 3), and 4 accepted it. The two per-proposal percentages are
diluted by early rejection: of the 43 proposals at positions +2/+3, only 11
were accepted; the other 32 ended in a rejected or unreached suffix.

The trace's conditional rates reproduce the observed per-task acceptance for
dflash3. With independent per-position rates 0.591, 0.538 and 0.667, the
expected accepted proposals per 3-proposal call is

```
0.591 + 0.591*0.538 + 0.591*0.538*0.667 = 1.121
average per offered proposal = 1.121 / 3 = 0.374
```

Observed: 24/22 = 1.091 accepted per call, and 24/65 = 0.369 accepted per
offered proposal. The trace's one-prompt result is consistent with the
two-prompt per-task 36.9% / 41.3% figures; the latter is an average over
positions, not a position-2 acceptance rate.

### Reconciliation with the "pod pilot" per-task acceptance

The pilot per-task (per-proposed-token) figures are:

| Depth | Prompt 0 | Prompt 1 |
|---|---:|---:|
| DFlash 1 | 23/31 = 74.2% | 22/31 = 71.0% |
| DFlash 3 | 24/65 = 36.9% | 26/63 = 41.3% |
| DFlash 5 | 24/96 = 25.0% | 25/93 = 26.9% |
| DFlash 7 | 24/131 = 18.3% | 27/121 = 22.3% |
| MTP 3 | 31/59 = 52.5% | 29/60 = 48.3% |

These are **not** conditional per-position rates. They are (accepted drafts in
all positions) / (drafts proposed in all positions). As n_max grows, each call
proposes more tokens, so the denominator rises faster than the accepted count;
the average over positions falls even when every position has a healthy
conditional acceptance rate. This is exactly the pattern in the table:

| n_max | accepted per draft call | accepted per proposed token | emitted per draft call |
|---:|---:|---:|---:|
| 1 | 0.72 | 72.6% | 2.06 |
| 3 | 1.16 | 39.1% | 2.98 |
| 5 | 1.26 | 25.9% | 3.28 |
| 7 | 1.34 | 20.2% | 3.37 |

The total accepted count looks flat (45 → 50 → 49 → 51 for 128 tokens) while
draft calls fall (62 → 43 → 39 → 38). That is the expected consequence of
deeper proposals, not evidence that positions +2..+7 are capped at zero.

### What remains untested

- Positions +2 and +3 demonstrably accept at healthy conditional rates.
- Positions +4..+7 are not directly measured anywhere. The arbitrary
  "almost never accepted" hypothesis is already false at +2/+3 and is not
  supported by the aggregate numbers. For dflash5/7 the aggregate accepted
  drafts exceed the number of calls (so at least 10 and 13 drafts, respectively,
  were accepted beyond +1), but the logs cannot tell whether those came from +2
  only or deeper positions.
- Circumstantially, accepted per call rises 1.16 → 1.26 → 1.34 as n_max grows,
  which is what adding accepted deep positions would do. Counter-caveat: the
  draft graph's block geometry (`block_size=8`, block input depends on n_max)
  can also change the first positions' proposals, so this is suggestive, not a
  proof of +4..+7 acceptance. A single n_max=7 trace resolves it (plan in §5).

**Conclusion for the Window A/B plan: do not allocate a GPU window to a
"+2..+7 bug" fix. The data supports normal acceptance dilution plus expensive
early rejection, not a drafter/rollback/tap/causal bug. The remaining
uncertainty is the cost of the verify pass, not acceptance at +2..+7.**

## 3. Recompute cost and enabling the recurrent-state ring

### The trace's isolated recompute cost

On the 64-token `dflash3trace` request (22 draft calls, 65 drafts, 24 accepted):

- 22 verify graphs: 1954.2 ms total, 88.8 ms average.
- 17 post-rejection recompute graphs: 722.1 ms total, 42.5 ms average.
- recompute is 37.0% of verify time, 27.0% of verify+recompute, and 22.6% of the
  3192.7 ms server eval time.
- Ideal, isolated arithmetic if the 17 recompute graphs simply disappeared (same
  22 verifies, same 24 accepted drafts, same draft calls):
  3192.7 − 722.1 = 2470.6 ms → 64/2.4706 = **25.90 tok/s** versus the measured
  20.05 tok/s, a 29.1% decode-rate increase. If the 22 checkpoint updates (~25 ms)
  and 17 loads (~19 ms) also vanished, 2426.5 ms → **26.38 tok/s** (+31.5%).
  These are isolated upper bounds, not measurements of the ring.

There is an even tighter ceiling: the 22 verify graphs alone take 1954.2 ms for
64 outputs, i.e. 32.75 tok/s before any draft, replay, checkpoint or sampling
cost. To reach the fleet's 50 tok/s target, 64 outputs must complete in 1280 ms;
the current verify pass alone already exceeds that by 53%.

### What the existing ring measurements actually showed

The isolated arithmetic above is **not** an expected 29% win. Enabling the ring
changes the schedule:

- `Qwen4-rollback.md`, n_max=1, ABBA over 384-token responses:
  direct ring 22.76 tok/s versus checkpoint 22.21 tok/s (+2.5%, smaller than
  run-to-run variation). In that environment the checkpoint arm made 62 draft
  calls, 17 checkpoint loads and 17 recompute graphs (81 decode graphs); the
  direct-ring arm made 75 draft calls, no checkpoint saves/loads and no
  recompute graphs (76 decode graphs). Removing replay was mostly offset by more
  draft calls.
- Exploratory depth-3 runs in `can-y/work/roll` (`ring3`, `fused3`, `fdprobe3`)
  had no recompute graphs and no checkpoint loads at all, but made 56 draft
  calls for the two 64-token prompts versus 43 in the dflash3 checkpoint run.
  On the first prompt their target-graph wall times were 2562–2902 ms (26–27
  verify graphs) versus 2676 ms (22 verify + 17 recompute graphs) for
  `dflash3trace`. Their measured decode rates were 20.23/19.50, 21.81/19.51 and
  22.73/18.97 tok/s versus 19.60/19.14 for the checkpoint dflash3; the direction
  is inconsistent between the two prompts. These runs had tracing enabled, were
  not ABBA-controlled, and did not have `TURINGSERVE_Q4_PIN_MB`, `Q4_WIDE`,
  `DFLASH_SEL_CPU` and the verify-DMA grouping combined.

So: the 722 ms is real in this trace, but removing recompute via the ring does
not by itself deliver the isolated 29%. The RS path tends to issue additional
full-width verify calls (one 4-wide call costs ~89 ms in the trace), and its
per-step ring maintenance remains. **The RS ring is worth combining with pinned
direct transfers and wide verification in the planned Window B, but the existing
data does not justify a 29%-speedup prediction for it alone, and it is not a
substitute for reducing verify cost.**

## 4. Verify cost levers

### (a) Multi-token verify direct pinned DMA and slab grouping

Code path (`ggml/src/ggml-cuda/moe_cache.cuh`): `ne_ids = n_exp_used * n_tokens`;
at width W the top-k is 8 per token, so `ne_ids = 8W`. The cached-decode pass uses

```
const bool group = slabs_ && ne_ids <= 8;   // line ~614
```

and the direct pinned branch (`q4_is_pinned(...) -> cudaMemcpyAsync` per miss)
and grouped slab copy both live inside that `group` block (lines ~706–727). For
any verify width W≥2, `ne_ids≥16`, so multi-token verify falls back to
per-miss `turing_global_h2d_ring().copy_async(..., stream)` staging. This
matches the suspicion in `STATUS.md`/the prompt.

Measured proxies:

- The only direct-vs-staging measurement is single-token ordinary decode
  (`Qwen4-staging.md`): staging 23.33 tok/s vs direct 24.58 tok/s (+5.4%;
  24.65 with the 150 µs pause, +5.7%). On the traced 320-route steps
  71.29 MB/token traversed PCIe; staging+submission fell 15.34 → 0.58 ms, while
  route-sync time rose 8.75 → 16.51 ms. Net saving ≈ 7.0 ms/token, gross
  staging saving ≈ 14.76 ms/token (≈0.207 ms/MB gross, ≈0.098 ms/MB net).
  The end-to-end gain is much smaller than the raw staging counter because the
  work moves into route synchronization/overlap.
- At width 8 the ordinary replay moved 1472/1492 MB (`cached_ops=18`, misses
  75/80); with `Q4_WIDE` it moved 219/240 MB (`cached_ops=120`, misses 507/557).
  The 6.2–6.7× byte drop is mostly a **cached-MMVQ eligibility** effect (it
  brings the 102 projections that dropped out of the cache back in), not a direct
  DMA effect. VERIFY_DMA alone cannot remove that 1.2 GB streaming penalty
  unless WIDE is also on.
- With WIDE on, the width-8 replay still has `ne_ids=64`, so its 219–240 MB of
  cache-miss copies are currently staged, not direct. That is the remaining
  direct-DMA headroom. If the single-token per-byte saving transfers linearly
  (unverified: width-8 has 8× the IDs and different overlap), 240 MB would save
  ~24 ms net or ~50 ms gross; 219 MB would save ~21 ms net or ~45 ms gross.
  Relative to the 113.6 ms width-8 wide replay that is a rough **19–21% net /
  39–44% gross** further reduction. Treat the high end as an upper bound and the
  low end as speculative.
- At widths 4 and 6 all 120 projections are already in the cached path
  (`cached_ops=120`), so VERIFY_DMA/direct applies to all cached miss copies.
  Using the same linear scaling: width 4 at prefix 384 moves 252.7 MB (100.2 ms
  target) → ~25 ms net / ~52 ms gross; width 6 moves 299.6 MB (119.7 ms) →
  ~29 ms net / ~62 ms gross. These are larger potential fractional wins than at
  width 8, and they are exactly the widths used by K=3 and K=5/6. This is the
  strongest reason to add width-4/6 replay cells to Window A rather than
  measuring only width 8.
- Caveats: the 0.098/0.207 ms/MB scaling comes from a 1-token ordinary decode
  trial, not from any verify path; verify has far more bytes per call, may
  overlap differently, and the route-ID sync has a 40-row serialization that
  direct copies do not remove. `Qwen4-verification.md` explicitly says the
  ordinary staged path already packs unique experts and that its counters do not
  isolate readback latency. Direct DMA requires registered/pinned host matrices
  (`TURINGSERVE_Q4_PIN_MB`); without pinning, the `q4_is_pinned` branch is inert.
  The VERIFY_DMA patch is untested on GPU (`fleet/patches/kimi-verify-dma.patch`;
  env `TURINGSERVE_Q4_VERIFY_DMA=1`).

### (b) Cached MMVQ width 8 and the width-16 question

- On SM75 the default `get_mmvq_mmid_max_batch` caps for the Qwen4 routed types
  are IQ3_S=6, IQ3_XXS=7, Q2_K=7; IQ4_XS already defaults to 8. `Q4_WIDE=1`
  raises the three wide types to 8 when 40 cache layers are enabled and the
  device is Turing.
- The mechanism can act once the verify width reaches 7 or 8: at width 8
  ordinary used cached MMVQ for 18 of 120 projections, wide for 120 of 120.
  At width 7 the default IQ3_S cap of 6 would still exclude those projections
  (the other two types have cap 7), but width 7 was not measured. At widths 1–6
  all 120 projections were already cached in both runs (`cached_ops=120`), so
  the width 1–6 differences in the replay table (e.g. width 4: 142.2 vs
  124.7 ms at prefix 48) **cannot be attributed to the flag** and should be
  treated as one-shot run/cache-occupancy/thermal variation, not as expected
  gains.
- The only measured width-8 effect:
  - prefix 48: 346.3 → 116.3 ms (2.98×), 1472 → 219 MB, cached ops 18 → 120;
  - prefix 384: 363.2 → 113.6 ms (3.20×), 1492 → 240 MB, cached ops 18 → 120;
  - the corresponding ideal target-only rates are 68.8 and 70.4 rows/s, not
    generation rates; they omit draft, replay, rollback and sampling.
- End-to-end confirmation at n_max=7: dflash7 8.64 tok/s → wideflash7 14.29 tok/s
  (1.65×), with unchanged acceptance (51/252) and identical text hashes between
  dflash7 and wideflash7. The end-to-end factor is much smaller than the 3×
  target-replay factor because width-8 verify is only part of the decode budget.
  Both texts still differ from ordinary greedy for both prompts, and the wide
  path also produced slightly different distinct-expert counts, so it is not a
  bitwise-parity claim.
- Widths 9–16: no measurement exists, `Q4_WIDE` hard-caps at 8, and DFlash2's
  draft file declares `block_size=8`, so the current maximum verify width is 8
  (n_max=7). Width 9–16 has no current DFlash2 use; only a larger block/tree
  proposal would need it. Do not budget a speedup from it.
- What this means for depth choices: WIDE is measured to help K=7 (width 8);
  K=6 (width 7) may get a partial benefit from restoring the IQ3_S projections
  but is untested. K=3 and K=5 (widths 4 and 6) get no cached-MMVQ benefit from
  WIDE. Their lever is VERIFY_DMA, not WIDE.

## 5. Is there a bug? Most likely source area and cheapest verification plan

The evidence **does not support** a systematic DFlash2 bug at positions
+2..+7 or in rejection/rollback/tap accounting:

- per-position trace: +2 accepted 7/22 proposals (31.8%) and 7/13 conditional
  (53.8%); +3 accepted 4/21 proposals (19.0%) and 4/6 conditional (66.7%);
- the trace-derived acceptance reproduces the slot's 24/65 exactly, and the
  per-call histogram matches codex's reconstruction;
- per-task acceptance at depth 5/7 is diluted by early rejection and more
  proposals per call; accepted per draft call rises to 1.26 and 1.34;
- every aggregate with accepted > draft-call count forces accepted proposals
  beyond position +1.

The remaining unattributed variable is the **causal-attention contract**, not a
proven bug. `common/speculative.cpp` lines ~1390–1401 keep `causal_attn=false`
by default, citing a ~12 percentage-point acceptance drop on Hexagon HTP when
enabled; the pilot forced `LLAMA_DFLASH_CAUSAL=1` (causal_attn=1) to match the
draft GGUF's declared contract. Its effect on this Linux/CUDA draft's
per-position acceptance has never been A/B'd in these files. This is a plausible
experimental variable for the observed +1 rate (59% one prompt, 72.6% depth-1
two-prompt) and for deeper positions; it is not evidence of a coding bug.

If a suffix bug is still suspected after those measurements, the likely places
are the DFlash2 selector/denoising rows and the block-input construction, not the
server rollback:

- `src/models/dflash.cpp` around lines 1458–1510: selector-only path, slice of
  rows `[1 .. block_size-1]` per block, block-size and head construction;
- `src/models/dflash.cpp` around line 1292: draft attention mask/causal path;
- `common/speculative.cpp` lines 1390–1421: causal flag, block size, DFlash2
  draft-max clamping;
- `common/speculative.cpp` lines 2675–3230: selector chain / emitted draft
  truncation (positions are built in the selector loop);
- `tools/server/server-context.cpp` lines ~6040–6140: rollback/checkpoint and
  accepted-prefix accounting.

Concrete, code-free verification plan (not run here; all marked **untested**,
and all require a GPU claim and service replacement):

1. **n_max=7 trace to measure +4..+7.** Existing harness, no code change, from
   `can-y/work`:

   ```bash
   PYTHONPATH=. python3 pilot/trial.py dflash 7 trace
   # untested here; replaces the local user service; writes pilot/dflash7trace.log
   # and appends to pilot/trials.csv. Restore the production service afterwards.
   ```

   It uses the same 16-token warmup and first benchmark prompt as the dflash3
   trace. Parse `Q4TRACE draft call` / `Q4TRACE graph` records; for a call with
   no replay accepted = `n_draft`, and with a replay width `w` accepted = `w-2`.
   Check the sum per request equals the slot's accepted count, then report
   `offered`, `accepted`, per-proposal, and conditional per position. Expected
   comparison: if +4..+7 conditionals are in the same 50–70% range as +1..+3,
   the 3.37 emitted/call and 1.34 accepted/call are coherent; if +4 and beyond
   drop near zero, the accepted/call rise must have another explanation.

2. **Causal contract A/B at n_max=3 and n_max=7.** No code change; only toggle
   env. Existing documented launcher invocation (from
   `can-y/outputs/Qwen4-verification.md` reproduction), e.g. for causal on:

   ```bash
   cd can-y/outputs
   LLAMA_SPEC_ADAPTIVE=0 LLAMA_DFLASH_CAUSAL=1 \
     ./start-qwen4.sh --spec-type draft-dflash \
       --spec-draft-model "$PWD/../work/pilot/draft.gguf" \
       --spec-draft-n-max 3 --spec-draft-n-min 1 --spec-draft-p-min 0 \
       -ctkd q8_0 -ctvd q8_0
   # untested; requires stopping/replacing the production service and a GPU window.
   ```

   Repeat with `LLAMA_DFLASH_CAUSAL` unset. Confirm the logged
   `causal_attn=0/1` field, then run the same 64-token trace and compare
   per-position acceptance and output hashes. A hash difference is expected if
   proposals differ; it must not be called a free speedup until quality/regression
   checks are run.

3. **Verify path isolation (feeds the lead's Window A/B).** For width 8, WIDE=1
   vs WIDE=1+`TURINGSERVE_Q4_VERIFY_DMA=1`, both with registered/pinned matrices
   (`TURINGSERVE_Q4_PIN_MB`) and `TURINGSERVE_Q4_IO=1`; also add width-4 and
   width-6 cells since WIDE is a no-op there and VERIFY_DMA is the only lever.
   Record target_ms, bytes, misses, direct/stage/route-wait split, and the
   next-text/response hash. This directly tests the §4 arithmetic without a
   generation benchmark.

No code change was made, and none is indicated until a +4..+7 trace or the
causal A/B shows a real cliff. The current evidence points to acceptance
dilution/early-rejection cost and verify-pass cost, not a proposal bug.

## 6. Bottom line for the fleet

- DFlash2 acceptance is **not broken** at +2/+3: trace conditional rates are
  +1 59.1%, +2 53.8%, +3 66.7%; per-task 36.9% is an average over all proposed
  positions diluted by early rejection. Do not spend a GPU window hunting a
  +2..+7 drafter/rollback bug.
- The flat ~50 accepted totals at depths 3/5/7 are a call-count artifact:
  calls fall 43 → 39 → 38 while accepted per call rises 1.16 → 1.26 → 1.34.
  Deeper drafting is not viable today because verify work grows faster than
  emitted tokens (dflash3 19.37, dflash5 16.27, dflash7 8.64 tok/s vs ordinary
  21.69 in the same old baseline).
- The 722 ms recompute cost is real (22.6% of eval time), but the ring is not a
  clean 29% switch: measured ring runs traded recompute for more full-width
  verify calls and gained ~nothing in controlled ABBA at n_max=1. The isolated
  29% figure is an upper bound.
- The only measured large lever is width-8 `Q4_WIDE`: 346→116 ms replay and
  8.64→14.29 tok/s end-to-end at n_max=7, still below ordinary. `Q4_WIDE` is a
  no-op at widths ≤6, so it cannot help K=3/K=5; K=6 (width 7) is untested.
- The remaining open lever is multi-token verify DMA/slabs (`VERIFY_DMA`), which
  can apply at widths 4/6/8 and is currently unmeasured. Window A should test
  width 8 with WIDE control plus width 4 and 6, with pinned matrices and I/O
  counters; that is the one cheap GPU trial justified by this data. Do not run
  another acceptance-only DFlash screen first.
- Config for the bounded trial: WIDE=1 and WIDE=1+VERIFY_DMA at widths 4, 6, 8;
  `TURINGSERVE_Q4_PIN_MB` enabled, `LLAMA_Q4_TRACE=1`/`TURINGSERVE_Q4_IO=1` for
  diagnostics, 16-token warmup, deterministic prompts, response hashes; then, if
  DMA pays, one ABBA DFlash K=3/5/7 combined run with `TURINGSERVE_SPEC_RS=K`,
  `LLAMA_Q4_FUSED_RS_VERIFY=2`, `TURINGSERVE_Q4_DIRECT_RS=1`,
  `LLAMA_DFLASH_CAUSAL=1`, `LLAMA_Q4_DFLASH_SEL_CPU=1`, and the same
  `TURINGSERVE_Q4_WIDE=1` for K=7 only.
- MTP3 (20.37 tok/s, 60/119 accepted, 1.50 accepted/call) is not worth a
  standalone trial. If VERIFY_DMA lands it may be a better depth-3 speculative
  arm than DFlash3 and is worth one control cell, but there is no MTP trace,
  no per-position data, and no recompute count to support more than that.
- Deployment gate: every DFlash/MTP arm tested so far changed greedy output
  versus ordinary decode (dflash1/3: 1 of 2 texts matched; dflash5/7/mtp3: 0 of
  2; wideflash7: 0 of 2). Until the chosen config matches the ordinary hashes
  and passes the quality screens, no speculative arm is acceptable for the
  fleet's 50 tok/s acceptance target, regardless of its replay row/s.
