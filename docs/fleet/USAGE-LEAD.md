# Lead DeepSeek token-usage stocktake

Generated 2026-12-27T23:29:17+11:00 by `tools/lead_usage.py` (root session plus its DeepSeek subagents).

- Provider/model: trymorse / deepseek/deepseek-v4.1-flash-1214 (all sessions).
- Quota: unlimited DeepSeek assignment per @kirakira; no cap/remaining quota is exposed in the session. No external-API calls were made by lead; all tokens are DSH session usage.
- Definitions: inputTokens = uncached input; cacheReadTokens = cached prompt tokens; outputTokens = model output; totalTokens = input + cacheRead + output. `calls` = assistant/model calls; `tools` = tool invocations.
- This includes the lead session (started 22:26 AEDT, before the task) and the 4 subagents launched for the task (all finished; no subagents running at the cutoff).

```
agent           id       calls  tools       input     cacheRead     output        total
bridge-dev      ed48be22   100    105     476,676    15,831,552    181,364   16,489,592
engine-audit    2905eb6f    99    138     599,516    18,726,912     96,678   19,423,106
fast-models     584bd1ed    40     93     573,561     5,938,432    101,725    6,613,718
lead root       session-   203    210     743,445    36,790,784    148,576   37,682,805
spec-data       52514081    66     73     388,216     8,976,384    108,891    9,473,491
TOTAL model_calls=508 tool_calls=619 inputTokens=2,781,414 cacheReadTokens=86,264,064 outputTokens=637,234 totalTokens=89,682,712
```

Subagent mapping: engine-audit=2905eb6f (fleet engine audit), bridge-dev=ed48be22 (XMPP bridge), spec-data=52514081 (DFlash data analysis), fast-models=584bd1ed (fallback model options).

To refresh in the morning: `cd fleet && python3 tools/lead_usage.py`. Token totals will grow with each scheduled check/status until the 1-minute loop ends (~07:54 AEDT).
