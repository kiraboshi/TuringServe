# Prefill handoff

Branch `test/codex-prefill-staging`. Run commands from the repository root. The offline tools need no server or GPU.

## Ready offline

* [Print three lookup bodies](../../../scripts/q4/opener_example.py) with `python3 scripts/q4/opener_example.py lookups`. The [48-row example](opener-replay.md#opt-in-offline-example-for-48-rows) keeps reset and control separate. It assumes one exclusive slot and two checkpoints. Only the first lookup disables prompt reuse.
* [Reproduce the comparison](../../../scripts/q4/opener_replay.py) with `python3 scripts/q4/opener_replay.py docs/evaluation/q4-hybrid`. The [two archived orders](opener-replay.md#matched-policy-comparison) saved 858 evaluated tokens and 5.43–5.46 seconds of client wall time across two 48-row follow-ups versus always-on reuse. The [unrelated control](opener-replay.md#where-it-loses) slowed down. Keep this policy opt-in.
* [Cold batch evidence](prefill-review.md) separately favors physical batch 128 over 64 in four pressure-qualified pairs with one checkpoint. Keep that comparison separate from the two-checkpoint opener results.
* [Check an existing capture](staging-capture.md#offline-two-request-check) with the [two-request validator](../../../scripts/q4/validate_capture.py). Structural validity and pressure eligibility are separate checks. The old project2 archive lacks staging records and its warmup exceeded the memory pressure limit.

## Diagnostic build and open questions

The [trace switch](prefill-review.md#opt-in-staging-diagnostic-on-the-test-branch) defaults off. The [SM75 build check](prefill-review.md#sm75-compile-check) compiled one CUDA translation unit in both configurations. The [backend](prefill-review.md#isolated-sm75-backend-link) and [server links](prefill-review.md#isolated-server-link) passed in both configurations with reused objects. A clean full build, runtime capture and speed effects remain unverified. [Synthetic bounds](prefill-review.md#how-often-could-full-streaming-have-occurred) permit 0–13 full layers. [Gap counters](prefill-review.md#internal-gap-counters) cannot establish a speedup. Any future measurement needs the [capture protocol](staging-capture.md) and [benchmark review](benchmark-review.md).

## Offline tests

Run the [example](../../../scripts/q4/test_opener_example.py), [replay](../../../scripts/q4/test_opener_replay.py) and [capture](../../../scripts/q4/test_validate_capture.py) regressions with the full Python suite. Compile the [host counter test](../../../scripts/q4/test_stage_trace.cpp) separately.

```sh
python3 -m unittest discover -s scripts/q4 -p 'test_*.py'
(
  set -e
  tmp=$(mktemp -d)
  trap 'rm -f "$tmp/check" && rmdir "$tmp"' EXIT
  c++ -std=c++17 -Wall -Wextra -Werror -Iggml/src scripts/q4/test_stage_trace.cpp -o "$tmp/check"
  "$tmp/check"
)
```
