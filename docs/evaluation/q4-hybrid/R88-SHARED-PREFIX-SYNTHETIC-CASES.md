# R88 — Synthetic changed/repeat/unrelated prefix cases and parity checks

**Status:** design only, revised against R94 (`5b2965f`). No model, server,
GPU, live request, or build executed. Applies to the R85 shared-prefix opener
(`shared_prefix_opener`, branch `perf/codex-shared-prefix`, commits `0207c60`,
`1e963a1`, and `5b2965f`) and to the R87 predeclared comparison plan. This
document defines the synthetic cases and the parity gates; it does not report
a timing or correctness result.

**R94 correction:** immediate exact repeat disables exact-tail rollback, so
the prompt-end checkpoint at `len - 1` fails the strict position comparison.
With hint off, an immediate exact repeat therefore restores `13` at 397, 398,
570, and 922 tokens; with hint on it restores `13`, `270`, `442`, and `794`.
Immediate append still permits exact-tail rollback, so hint off restores the
full opener length there. Inactive-hint cases (media, SWA, pre-think,
default-off, one checkpoint) assert only `opener_boundary = -1`; R94 makes no
restore-length prediction for them. Selected checkpoint/restore position is
separate from `cache_n`.

## 1. Purpose

R85's existing `scripts/q4/test_opener_policy.py` exercises the extracted
`opener_boundary`, `is_checkpoint_usable`, `opener_saved`, and prompt-end
predicates on synthetic token sequences. It already covers changed, repeated,
appended, unrelated, threshold, media, SWA, think, and default-off behavior.

The [case matrix](r88_prefix_cases.json) covers 29 single-turn cases. The four JSON session examples use 570-token openers. The following checks apply to both lengths.

1. A fixed synthetic token-sequence matrix for **changed**, **repeat**, and
   **unrelated** prefixes, including edits on both sides of the opener boundary
   and multi-turn slot reuse.
2. Explicit expected restore positions for hint-on and hint-off, so a later
   offline or live run can reject a wrong restore without interpreting timings.
3. Parity checks that must pass before any R85/R88 timing is used: output
   identity, prompt/cache accounting, no restore past the common prefix, no
   cross-slot or stale-prefix reuse, and no prompt-end suppression unless the
   current request actually saved the opener checkpoint.

No execution is performed now. The matrix is intentionally token-ID based so it
can run without a tokenizer or model; live text fixtures are a later step.

## 2. Mechanism under test

For a completion request with `shared_prefix_opener=true` and `cache_prompt=true`:

- `target = prompt_len - min(n_batch, n_ubatch)`.
- The opener is active only when: `n_ctx_checkpoints >= 2`, `n_swa == 0`,
  `n_before_user > 0`, `n_before_gen_think <= 0`, no media, and the target
  sequence-removal type is `FULL` or `RS`.
- The target must clear `n_before_user + checkpoint_min_step`.
- If active, the request stops prefill at `target`, saves a checkpoint there,
  and marks `opener_saved` for that request.
- `try_create_post_prefill_checkpoint` skips the prompt-end checkpoint only when
  `opener_saved` is true and the last checkpoint is this request's opener
  boundary. A preexisting checkpoint at the target does not suppress prompt-end.
- Follow-up requests leave `shared_prefix_opener` absent. They compute the
  actual common prefix with the opener and select the latest usable checkpoint
  at or before that common prefix. Token matching and rollback are unchanged.

Constants used below: `n_before_user = 13`, `checkpoint_min_step = 256`,
`n_ctx_checkpoints = 2`, `n_batch = n_ubatch = 128`, so `tail = 128`.

## 3. Synthetic sequences

Let `F` be 13 framing tokens and `B` a body. `P570 = F + B570` has length 570;
`P922 = F + B922` has length 922. The opener targets are 442 and 794.

| ID | Sequence | LCP with opener | Purpose |
|---|---|---:|---|
| C1 | `P570` / `P922` unchanged | 570 / 922 | exact repeat |
| C2 | same prefix, last token changed | 569 / 921 | changed question after the boundary |
| C3 | token at `target` changed | 442 / 794 | edit immediately after the boundary |
| C4 | token at `target-1` changed | 441 / 793 | edit immediately before the boundary |
| C5 | token at `target-10` changed | 432 / 784 | edit inside the shared prefix |
| C6 | token at index 12 changed | 12 | edit inside framing |
| C7 | `P + one token` | 570 / 922 | immediate append |
| C8 | `F + different body` | 13 | unrelated table, framing only |
| C9 | different first token | 0 | unrelated, no shared framing |
| C10 | length 397 | 397 | target 269 fails `> 13 + 256`; opener inactive; immediate repeat restores 13/13 |
| C11 | length 398 | 398 | target 270 is the first active target; immediate repeat restores 270/13 |
| C12 | `P` with media flag | n/a | opener inactive; eligibility only, no restore prediction |
| C13 | `P` with `n_before_gen_think > 0` | n/a | opener inactive; eligibility only, no restore prediction |
| C14 | `P` with `n_swa > 0` | n/a | opener inactive; eligibility only, no restore prediction |
| C15 | `P`, `shared_prefix_opener=false` | n/a | default-off control; eligibility only, no restore prediction |
| C16 | `P`, `n_ctx_checkpoints=1` | n/a | opener inactive; eligibility only, no restore prediction |
| C17 | preexisting checkpoint at target, request does not save opener | n/a | prompt-end must still save |
| C18 | opener in slot A, request in slot B | n/a | no cross-slot restore |
| C19 | opener then unrelated request in same slot | 13 | no stale table reuse |

For C1–C11 and C19, the expected restore positions are defined in §4. C12–C16
are inactive-hint eligibility cases: the expected opener boundary is `-1` and
no restore length is asserted. C17 is an active-target predicate case (target
442), and C18 is a cross-slot isolation case.

## 4. Expected restore positions

The table below is the expected behavior under the extracted-predicate model.
`hint-on` means the opener request carried `shared_prefix_opener=true` and
saved the target checkpoint; `hint-off` means the opener request did not carry
the hint and saved the prompt-end checkpoint. Follow-ups never carry the hint.

| Case | Request after opener | LCP | Restore hint-on | Restore hint-off |
|---|---|---:|---:|---:|
| C1 | exact repeat | 570 / 922 | 442 / 794 | 13 / 13 |
| C2 | changed last token | 569 / 921 | 442 / 794 | 13 |
| C3 | changed at target | 442 / 794 | 442 / 794 | 13 |
| C4 | changed at target-1 | 441 / 793 | 13 | 13 |
| C5 | changed at target-10 | 432 / 784 | 13 | 13 |
| C6 | changed framing token | 12 | 0 | 0 |
| C7 | immediate append | 570 / 922 | 442 / 794 | 570 / 922 |
| C8 | unrelated, framing only | 13 | 13 | 13 |
| C9 | unrelated, no framing | 0 | 0 | 0 |
| C10 | immediate repeat, 397 | 397 | 13 | 13 |
| C11 | immediate repeat, 398 | 398 | 270 | 13 |
| C12–C16 | inactive-hint eligibility | n/a | unasserted | unasserted |
| C19 | unrelated after opener, same slot | 13 | 13 | 13 |

Notes:

- C1 is an immediate exact repeat. Exact-tail rollback is disabled, and the
  prompt-end checkpoint at `len - 1` fails the strict position comparison, so
  hint-off restores 13 at both lengths. Hint-on restores its target 442/794.
  Immediate append (C7) permits exact-tail rollback, so hint-off restores the
  full opener length there.
- C2 and C3 are the critical boundary cases: hint-on may restore the target
  checkpoint, but never beyond the actual common prefix.
- C4 is the first case where the target checkpoint is no longer usable; both
  arms fall back to the user-boundary checkpoint at 13.
- C6 has no checkpoint at or below 12, so both arms restore 0.
- C8/C19 share only framing; no table token may be reused.
- For C10/C11, the opener is inactive at 397 and active at 398. Immediate
  repeat restores 13/13 at 397 and 270/13 at 398.
- For C12–C16, R94 asserts only that the opener boundary is inactive (`-1`).
  No restore length is predicted for these cases.
- Selected checkpoint/restore position is not `cache_n`; actual cache counts
  require live server evidence.
- C17 is a predicate-level case: a preexisting checkpoint at the target must
  not suppress prompt-end unless this request set `opener_saved`.

## 5. Multi-turn sequences

The offline model should run these sequences in both hint orders (AB and BA)
and in a fresh slot per sequence. A request that is not the opener leaves
`shared_prefix_opener` absent.

### 5.1 Changed then repeat

1. Opener (`P570` or `P922`) with hint on/off.
2. Changed request: same prefix, last token changed.
3. Repeat request: identical to step 2.

Expected restores:

- Hint-on: step 2 restores target (442/794); step 3 restores target.
- Hint-off: step 2 restores 13; step 3 restores 13.

### 5.2 Append after changed and repeat

1. Opener.
2. Changed request.
3. Repeat request.
4. Extension: step 3 plus one token.

Expected restores:

- Hint-on: step 4 restores the full prior prompt length.
- Hint-off: step 4 restores the full prior prompt length.

### 5.3 Immediate append

1. Opener.
2. Extension: opener plus one token.

Expected restores:

- Hint-on: target (442/794).
- Hint-off: full opener length (570/922).

This is the predeclared append tradeoff: the hint-on opener skips prompt-end,
so an immediate append cannot restore the full opener length.

### 5.4 Unrelated request in the same slot

1. Opener.
2. Unrelated request sharing only framing.

Expected restore: 13 in both arms. No table token may be restored.

### 5.5 Slot isolation

1. Opener in slot A.
2. Request in slot B.

Expected restore: 0 (or slot B's own checkpoint), never slot A's target.

## 6. Parity checks

Parity is a gate. A correctness failure stops that comparison; timing is never
traded against correctness.

### 6.1 Offline static parity

For every synthetic case and both hint orders:

1. `restore <= LCP` for every request.
2. `restore` equals the expected value in §4/§5 where asserted; inactive-hint
   cases assert only `opener_boundary = -1`.
3. No request restores tokens from a different slot.
4. No request restores a table token after an unrelated request.
5. `opener_saved` is true only for the request that actually saved the opener
   checkpoint.
6. A preexisting checkpoint at the target does not suppress prompt-end unless
   `opener_saved` is true.
7. `opener_boundary` is `-1` for media, SWA, pre-think, default-off, and
   one-checkpoint cases; 397 is inactive and 398 is active.
8. The same sequence produces the same LCP/restore when the hint-on/off order
   is reversed; no state leaks between sequences.
9. Prompt-end checkpoint behavior matches the `opener_saved` rule.
10. Selected checkpoint/restore position is recorded separately from
    `cache_n`.

### 6.2 Live parity (later execution)

For each request, compare against the frozen reference and the hint-off arm:

1. Visible-text hash matches the frozen reference.
2. Prompt SHA matches.
3. `prompt_n`, `cache_n`, `predicted_n` match the expected values; selected
   checkpoint/restore position is recorded separately from `cache_n`.
4. `finish` is `stop` or `length` as expected; `done` is true; stream is
   complete; exit is zero; process/mapped identity matches.
5. Answer text matches the hint-off arm for the same request.
6. Recorded restore position is `<= LCP`.
7. No cross-slot or cross-session contamination.
8. Pressure: unrounded memory PSI < 1% and I/O PSI < 2% on preflight, warmup,
   and every measured row; strict filter requires both arms of an original pair
   to pass. No retries or replacement launches.
9. Guards/attestation: `guards_ok` only on independently attested copies;
   pending or partial series rejected.

### 6.3 Timing parity

Per R87, report separately and never pool:

- Per-session total time (opener + changed + repeat) is primary.
- Changed, repeat, appended, and unrelated first-content times are secondary
  and reported per case.
- Opener's own cost is inside the session total.
- No cross-series subtraction; archived client-policy numbers are history only.

## 7. Later execution plan

1. **Offline static:** extend or complement `test_opener_policy.py` with the
   C1–C19 matrix and multi-turn sequences. No model or server.
2. **Live paired:** hint-on vs hint-off, both orders, fresh slot per session,
   two checkpoints, `cache_prompt=true` throughout. Use the same synthetic
   sequences as live text fixtures.
3. **Parity first:** run §6.2 before reading timings. Any failure invalidates
   the pair.
4. **Timing:** apply R87 decision rules. Session win requires lower per-session
   total in both orders with all exclusions passing; mixed/ties/missing arms
   are inconclusive.
5. **Append tradeoff:** report appended first-content separately; do not average
   it with changed/repeat.

## 8. Decision rules and exclusions

- Reject restores past the common prefix.
- Any parity failure invalidates that comparison.
- No retries, no replacement launches, no new pairs across launches.
- No claim for real prompts, cold decode, concurrent slots, or other builds.
- Synthetic cases establish fixture behavior only; live KV, output parity, and
  session wall time remain untested until the later execution.

## 9. Non-claims

- No execution, timing, or parity result is claimed here.
- No live `cache_n`, output parity, or restore-position result is claimed.
- No claim that R85's hint reproduces the archived client-policy numbers.
- No claim that a first-content win is a decode win.
- No general default change or sustained-throughput claim.
