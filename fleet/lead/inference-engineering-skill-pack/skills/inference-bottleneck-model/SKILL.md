---
name: inference-bottleneck-model
description: "Build a first-principles performance ceiling model for local inference: bytes per token, storage/RAM/PCIe/VRAM bandwidth, compute, and non-executing ticks. Use before optimizing, when asked what the limit is, or when a speedup claim needs a mechanism."
---

# Inference Bottleneck Model

## When to use

Use when the team needs to know **what limits tokens/s** before choosing an optimization, or when a proposed change needs a mechanism and a predicted effect.

This skill produces a **conditional** ceiling. It is not a guarantee and not a benchmark result.

## Inputs

- Measured or estimated **bytes per token** for weights, experts, KV, activations, staging, and read amplification.
- Measured or documented **rates** for NVMe, RAM, PCIe, VRAM, GPU compute, and CPU.
- **Route/cache evidence:** expert hit/miss, KV size, page-cache hit rate, host-cache hit rate, per-step reads.
- **Non-executing time:** wait on SSD, page faults, PCIe, CPU, GPU, locks, tokenization, scheduling, Python overhead.
- A baseline run packet, so the model is anchored to a real workload.

## Procedure

1. **List the resources.** NVMe, RAM, PCIe, VRAM, GPU compute, CPU, network (if any), and synchronization points.
2. **Define bytes/token per resource.** Do not use one global "model size" number. Separate weight reads, expert misses, KV, activations, staging, duplicates, and retries.
3. **Compute the conditional ceiling** for each resource:

   `tokens/s ≤ resource_rate ÷ resource_bytes_per_token`

   Also write the inverse: to hit a target tokens/s, the required bytes/token or required rate.

4. **Add compute and non-executing limits.** A memory ceiling is not the only ceiling. Identify the slowest resource and the largest non-executing tick.
5. **Build the counterfactual.** What would perfect overlap, zero misses, or no swap imply? Compare that to the observed run. The gap is the optimization headroom, not a promise.
6. **Name the binding resource** and the top three experiments that would move it.
7. **Label every assumption.** Use "conditional on..." for projections; use "measured" only for measured values.

## Local example (verify before reuse)

For the current DeepSeek V4.1 Flash local work, the fleet has observed about **407.5 MB per decode token of block-device reads** (`/proc/self/io` `read_bytes`, after the page cache), and a **3.94 GB/s** one-way NVMe PCIe link after encoding. The logical expert traffic for the same run is **1,800.4 MB/token** (240 routed-expert accesses: six routed experts per layer across 40 layers, with layer-variable blocks—20 layers at 6,912,000 B, 14 at 7,649,280 B, and 6 at 9,123,840 B; mean 7,501,824 B). `read_bytes` is lower here because the page cache absorbs part of the traffic; read-ahead and page rounding can push `read_bytes` above logical, so the ratio is **not a hit rate**. These ceilings are conditional on actual link traffic matching the process read counter.

- At 407.5 MB of block-device reads/token, 1 GB/s buys at most **2.45 tok/s**.
- 5 tok/s at that traffic needs **2.04 GB/s**, or block-device reads must fall to **200 MB/token**.
- The 3.94 GB/s link caps the same traffic at **9.66 tok/s** before packet overhead.
- 50 tok/s at that traffic needs **79 MB/token** against the 3.94 GB/s link, about **81% less traffic**.

These are ceilings for the stated traffic and link, not forecasts or machine limits. If cache or reuse changes bytes/token, the ceiling moves. Actual results also depend on compute, non-executing ticks, read amplification, swap, page-cache state, and contention.

## Common failure modes

- Treating a ceiling as a guaranteed speed.
- Using model size instead of measured bytes/token.
- Ignoring read amplification, staging copies, swap, or retries.
- Counting overlap as free when the slowest resource still sets the rate.
- Comparing a projected ceiling to a run with different hardware or pressure.
- Quoting a vendor bandwidth without checking the negotiated link and actual traffic.

## Output

A table with: resource, rate, bytes/token, conditional ceiling, observed utilization, binding? Then a short list of experiments with expected effect and risk.

## When not to use

- You have not established a baseline or measured bytes/token. Start with [inference-baseline](../inference-baseline/SKILL.md).
- You need a quality decision, not a performance model. Use [inference-quality-gates](../inference-quality-gates/SKILL.md).
- You need to review an existing claim. Use [inference-change-review](../inference-change-review/SKILL.md).

## Related skills

- [inference-memory-hierarchy](../inference-memory-hierarchy/SKILL.md) for the tiering design.
- [inference-profiling-ledger](../inference-profiling-ledger/SKILL.md) for the measurements.
- [inference-change-review](../inference-change-review/SKILL.md) for testing a proposed mechanism.
