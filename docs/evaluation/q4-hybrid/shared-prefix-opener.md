# Shared-prefix opener experiment

Set `"shared_prefix_opener": true` only on the first cached chat request of a same-slot session where later questions edit the end of a long text prompt. Leave the field absent on follow-ups. Keep `cache_prompt` enabled throughout. The default is false.

With at least two checkpoints, a known user boundary and a non-SWA recurrent or full-rollback context, the server targets a second checkpoint at prompt length minus the smaller of batch and microbatch capacity. The target must clear the configured minimum spacing from the user boundary. Media and pre-think boundaries retain their existing policy. If the target checkpoint is absent, ordinary prompt-end handling still applies. The hint never authorizes reuse. Token matching and rollback rules remain unchanged.

For 570 and 922 input tokens with both capacities at 128, the candidate boundaries are 442 and 794. These are placement predictions. The opener can cost an extra prefill batch, and appended turns can lose prompt-end reuse.

Compare default and hinted openers in both orders on fresh slots with two checkpoints. Check actual saved and restored positions, visible output parity, first text and total opener-plus-follow-up latency. Include exact repeats, changed questions, edits immediately before and after the boundary, unrelated tables, short inputs and ordinary appended turns. Reject any restore past the common prefix. Compare with the existing uncached-opener policy separately.
