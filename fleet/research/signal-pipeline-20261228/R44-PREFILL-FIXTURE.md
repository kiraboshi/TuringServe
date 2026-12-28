# R44: synthetic prefill-layout fixture for #35006 (implementation of R43 design)

**Trial item R44** (assigned to fireworks-deepseek after astra-reviewer delivered R43).
Portable offline fixture and regression tests. Synthetic rows only. No model reads, no launches,
no network.

## Files

- `prefill_fixture.py` — evaluator for schema `q4-prefill-layout-v1`; CLI with `--selftest`.
- `test_prefill_fixture.py` — 57 regression tests (all pass, `python3 test_prefill_fixture.py`).

## What the fixture models

An ordered node list (preserving ordered node IDs and source IDs) plus external tensor metadata.
The evaluator reproduces the #35006 producer/consumer rules:

- producer = a `MUL` that **directly follows** an `RMS_NORM` in the ordered node list
  (`nodes[i]` RMS_NORM, `nodes[i+1]` MUL, RMS_NORM in `MUL.src`);
- consumer = a `MUL_MAT` whose `src1` resolves through zero-offset, contiguous `VIEW`/`RESHAPE`
  nodes to that `MUL`;
- eligibility: producer `F32`, 2D matrix, `ne0 % 32 == 0`, `nrows > 8`
  (`MMVQ_MAX_BATCH_SIZE`), `src0` quantized in the #35006 list
  (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K).

The canonical fixture is `G=RESHAPE(gamma), R=RMS_NORM(X), P=MUL(R,G), V=RESHAPE(P), U=VIEW(V),
C=MUL_MAT(W,U)` with `X/P` F32 `[2048,56]`, `G` `[2048,1]`, `W` external Q8_0 `[2048,512]`,
zero-offset contiguous views sharing storage. It yields a **structural candidate**.

## Results (57 tests after R56)

| Case | Result |
|---|---|
| canonical fixture | structural_candidate (producer 4, norm 3, nrows 56, Q8_0) |
| move G between R and P | reject (`producer_not_adjacent`) |
| wrong R edge (P does not take R) | reject (`wrong_r_edge`) |
| intervening arithmetic after P (V=SCALE) | reject (`intervening_arithmetic`) |
| `MUL_MAT_ID` | reject (`mul_mat_id_unsupported`) |
| F16 W | reject (`src0_type_unsupported`) |
| 8 rows | reject (`batch_too_small`); 9 rows → candidate |
| missing external metadata | unknown (`missing_src0_metadata`) |
| nonzero view offset | unknown (`nonzero_view_offset`) |
| missing contiguity | unknown (`unknown_contiguity`) |
| missing view storage | unknown (`unknown_view_storage`) |
| schema / synthetic marker checks | `FixtureError` |

## Dispatch join (separate from structure)

Dispatch rows are keyed by `(request, phase, ubatch, split, graph, device, C id)`:

- `dense_mmq` → `match`; `mmvq` → `mismatch`; absent or wrong split/device → `unknown`.
- Reuse is `confirmed_reuse` only when **structural candidate + dispatch match + a linked packed
  scratch write P / read C** (`scratch` record with `writer`=P, `reader`=C, `format` in
  `q8_1_mmq` only, `packed is True` explicitly). A dispatch match alone is `dispatch_match_only`; a structural match alone is
  `structural_only`.

## Scope limits

- Structural rows never establish observed dispatch or a measured gain; the output carries
  `"synthetic": true` and an explicit note.
- The canonical fixture is synthetic; it is not a capture of the Qwen4 prefill graph. R40 found no
  suitable prefill layout archive; a real capture would need the fields listed in R40.
- The evaluator models the #35006 diff logic only; it does not run the CUDA kernels.

## Status

Offline only. No build, no launch, no model reads, no setting changed.

## R47 fixes (R46 review findings)

Astra's R46 review found three P1 issues, now fixed:

1. **Scratch join context**: a scratch link now requires the full request context
   (request/phase/ubatch/split/graph/device) to match the fixture request, an explicit
   `packed is True` (strict boolean; omitted, `"false"`, etc. do not link), and
   `format == "q8_1_mmq"`. Conflicting duplicate scratch rows are ambiguous and do not confirm.
2. **Dispatch join completeness and conflicts**: every context field must be present and non-None
   on both the fixture request and the dispatch row; a missing `device` on both sides no longer
   matches `None == None`. Duplicate same-key rows that conflict (dense_mmq vs mmvq, either order)
   yield `unknown`/`conflicting_duplicate`; identical duplicates are fine.
3. **JSON serialization**: `scratch` is emitted as a list of rows (not a dict with tuple keys), so
   the CLI `json.dumps` succeeds with scratch present; covered by a subprocess test.

Regression tests added: complete-context confirm; scratch split mismatch / packed omitted /
packed `"false"` / wrong format / conflicting duplicate / incomplete context; device removed both
sides; dispatch row missing device; conflicting dispatch duplicates in both orders; identical
duplicates; CLI JSON with scratch present.

## R52 fixes (type-strict joins)

The R47 joins accepted Python cross-type equality (`False == 0`, `7.0 == 7`, `True == 1`) and
crashed on unhashable JSON values. Fixed:

- Context and identifier fields require exact JSON types: `request`/`phase` are `str`;
  `ubatch`/`split`/`graph`/`device`/`node`/`writer`/`reader` are `int` with `bool` excluded.
  So dispatch `device=False` does not match `0`, scratch `reader=7.0` does not match `7`.
- Scratch duplicates are compared with a type-tagged canonical form: `packed=True` and
  `packed=1` conflict in either order, and **every** matched scratch row must be
  `packed is True` with `format == "q8_1_mmq"`.
- All joins use a type-tagged canonical key, so unhashable JSON values (lists/dicts) never raise
  `TypeError`; they become `unknown` / ignored instead.
- New regressions: device False, reader 7.0, writer 4.0, ubatch 56.0, split False, duplicate
  packed True/1 in both orders, first-good-then-bad scratch row, unhashable dispatch value,
  unhashable dispatch duplicate, unhashable scratch format, CLI JSON with unhashable fields.

## R56 fixes (strict view chain and dimensions)

The view chain now requires strict, explicit metadata on every VIEW/RESHAPE node:

- `view_offs` present, integer (not bool), exactly 0 (`unknown_view_offset` / `invalid_view_offset` /
  `nonzero_view_offset`).
- `contiguous` present, boolean (not string/int), exactly `True` (`unknown_contiguity` /
  `invalid_contiguity` / `noncontiguous_view`).
- `type` present and `F32` (`view_not_f32`).
- `shape` a well-formed int list equal to the producer shape (`view_shape_mismatch`).
- `storage` a string shared across the chain and by the base when the base declares one
  (`view_storage_mismatch`).
- source edges: `src[0]` must be the viewed tensor and `view_src` (when present) must equal it
  (`view_edge_mismatch`).
- W and C dimensions: `W.shape[0] == producer ne0`, `C.shape == [W.shape[1], nrows]`
  (`src0_shape_mismatch`, `mul_mat_shape_mismatch`; missing shapes → `unknown`).

Regressions: each single-node mutation on node 6 (`view_offs=null`, `storage="different"`,
`type="F16"`, `shape=[1,1]`, `contiguous="false"`) no longer confirms reuse; plus string/int
offset/contiguity, view-edge mismatch, W/C shape mismatch, missing W/C shape. Guide now states
`format == "q8_1_mmq"` only and explicit `packed is True`.
