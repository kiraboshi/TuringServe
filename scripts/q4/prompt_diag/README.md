# Offline prompt diagnostic

Run with Python 3.10+ and the standard library from this directory.

```sh
python3 -B -m unittest -v
python3 -B parity.py | cmp - predicted.json
```

The schedule contains predicted events only. The five synthetic requests
in fixtures.json pin message content, answers, token digests and lengths.
Tokenization and common prefix lengths are frozen inputs. The portable
tests regenerate request and message hashes, event sequences and the
schedule byte for byte. Independent checks against original evidence
and rendered vectors stay outside this package. See [OVERHEAD.md](OVERHEAD.md)
for the optional monitoring gate. There is no server launcher.

Each comparison has four fixed blocks, each with four fresh processes.
ABBA and BAAB use XY. ABAB and BABA use YX. No adaptive extension.
Every process starts with the same 33-token warmup saving 29.
X is truth_unrelated (570 tokens). Y is truth_continue (596 tokens).
Both probes disable caching and must process every token. Safety gates
stay on throughout. A/B in the null indicates safety only versus added
diagnostics, with identical requests. No opener in this comparison.

In the primed comparison, hold instrumentation constant and use A/B
for opener flag absent/present. Repeat the 570-token cache-enabled opener
before EACH probe. Require identical opener messages and tokens, distinct
full request hashes and saves [13,570] versus [13,442]. Each probe must
invalidate both in order and save 442 for X or 592 for Y. Before the second
prime the previous save exceeds the common prefix (442 > 16 for X,
592 > 443 for Y). Require invalidation and no restore. Both primes must
independently demonstrate the intended action. No direct markers or disk
reuse. Match probes by full request, messages, tokens, position and length.
Repeated opener hashes are expected, so bind by arm and row index too.

The check function compares normalized fixture fields only. Actual task
ownership, log chronology, safety, telemetry, overhead and timing analysis
require separate auditing. No causal inference from the predicted events.

See [VALIDATION.md](VALIDATION.md) for offline evidence checks and their limits.

See [COUNTERS.md](COUNTERS.md) for the separate optional counter contract.

See [PRIMED.md](PRIMED.md) for descriptive probe comparisons after fresh priming.

See [REHEARSAL.md](REHEARSAL.md) for the synthetic end-to-end roster and review checks.

See [SYNTHETIC_SEALS.md](SYNTHETIC_SEALS.md) for the separate Linux retained-object prototype.
