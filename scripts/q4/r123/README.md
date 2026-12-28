# R123 synthetic mixed-session study

Run from this directory with Python 3.13. These commands work offline.

```sh
python3 -B verify.py
python3 -B -m unittest test_score test_fixtures test_chronology
python3 -B fixtures.py > requests.jsonl
```

The generator emits two request variants per session. The matrix contains
synthetic request hashes, expected answers, lengths and common prefixes.
Verification reconstructs these expectations without loading a tokenizer.
Each session has one warmup, seven to nine measured requests and an equal
number of cache-disabled truth requests. The 16 sessions share a script
and use distinct tables. No service traffic, raw logs or run results are
included.

Use one independent OFF ON ON OFF block per session in the fixed ORDER
from fixtures.py. The 32 comparisons are correlated. Controls and return
are timed. The four short sessions contribute observed reductions to the
median but cannot earn wins. Each order needs at least 12 wins and a 10%
median reduction. The combined gate requires 24 wins and a 10% median.
A control regression above 2% on a session sum or time-weighted pool
fails the corresponding gate. An individual flag or failed capped-short
sensitivity prevents clean advancement. A pass only supports pilot design.

The optional score.py accepts a JSON array of 64 independently audited arms.
See test_score.study for the synthetic schema and chronology.bind for the
raw-record checks. Verify all external audit gates and retain trusted
attestation digests separately. The scorer checks internal consistency and
cannot authenticate an auditor. Test values are invented for exercising
the decision rules.
