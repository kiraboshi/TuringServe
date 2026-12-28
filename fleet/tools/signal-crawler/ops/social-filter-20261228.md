# Social filter review, 28 December 2026

At 12:09:10 UTC a read-only count using the two live arms and eligibility
rules in [the ranking query](../queries/inference-leads.sql) found 2,558
eligible observations. The two feeds contributed 1,224 Bluesky and 1,334
Mastodon posts. An earlier count of 2,693 included 135 test observations.
The ranking query already excluded that test cohort.

Before filtering by linked artifact, 190 live observations matched the
standalone MoE pattern. Of these, 70 matched the technical context pattern
and 120 did not. The latter cannot qualify through MoE alone. Independent
topic terms can still qualify a post. These are lexical counts, with no
manual assessment of precision. The bit and bits alternatives require word
boundaries to avoid matches inside rabbit or habit.

The initial queue grew from 28 to 32 links after adding the technical MoE
rule. The four additions await primary-source assessment.

- [arXiv 2612.31103](https://arxiv.org/abs/2612.31103)
- [arXiv 2612.33424](https://arxiv.org/abs/2612.33424)
- [niko1221/strata](https://github.com/niko1221/strata)
- [tencent-hunyuan/hy4.1-flash](https://github.com/tencent-hunyuan/hy4.1-flash)

At 12:04:38 UTC the scheduled review service reported 32 continuing links
and zero entries or returns. The refresh script writes social-queue.json
on every successful run. It compares ranked snapshots independently of
topic priority and the earliest qualifying live observation. The earlier
social-new.json was an experimental snapshot and is no longer updated.
