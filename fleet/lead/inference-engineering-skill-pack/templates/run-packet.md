# Run Packet Template

Copy this into the run directory. Keep it with the raw artifacts.

## 1. Identity

| Field | Value |
|---|---|
| Run ID | |
| Purpose | |
| Operator | |
| Start / end (UTC) | |
| Model / quantization | |
| Model path / shards / SHA-256 | |
| Tokenizer | |
| Runtime binary / SHA-256 | |
| Shared libraries / SHA-256 | |
| Commit / build flags | |
| Hardware | |
| Driver / CUDA | |
| Clocks / temperatures | |

## 2. Config and workload

| Field | Value |
|---|---|
| Env | |
| Flags | |
| Context length | |
| Batch / concurrency | |
| Cache settings | |
| Precision / rounding | |
| Prompt / seed | |
| Max tokens | |
| Warmup / repeats | |
| Quality cases | |

## 3. Window and safety

| Field | Value |
|---|---|
| GPU lock owner | |
| Process identity and start time | |
| Watchdog deadline and maximum observed sensor gap | |
| Exit, listener, GPU and credential cleanup evidence | |
| Resource release confirmed or reservation retained | |
| Preflight floor | |
| Services off | |
| Stop conditions | |
| Rollback required? | |
| Rollback command | |
| Post-rollback health check | |

## 4. Preflight

| Field | Value |
|---|---|
| Free VRAM (MiB) | |
| Compute apps | |
| PSI CPU / memory / IO | |
| `MemFree` / `MemAvailable` / `Cached` | |
| Swap used | |
| Disk free | |
| GPU temperature | |
| Load | |
| Lock present? | |

## 5. In-run telemetry

| Field | Min | Median | Max | Notes |
|---|---:|---:|---:|---|
| PSI CPU full | | | | |
| PSI memory full | | | | |
| PSI IO full | | | | |
| `MemFree` (GiB) | | | | |
| `Cached` (GiB) | | | | |
| Swap used (GiB) | | | | |
| `RssAnon` (GiB) | | | | |
| `RssFile` (GiB) | | | | |
| `RssShmem` (GiB) | | | | |
| `VmSwap` (GiB) | | | | |
| GPU utilization | | | | |
| GPU memory | | | | |
| GPU temperature | | | | |
| Disk read (MB/s) | | | | |

## 6. Exactness and quality

| Field | Reference | Candidate | Delta |
|---|---|---|---|
| Token IDs | | | |
| First divergence | | | |
| Teacher-forced NLL | | | |
| Task metric | | | |
| Tolerance | | | |
| Approximate replacement? | | | |

### Per-case parity

| Case | Arm | Hash | Hash input kind | Stop reason | Generated count | Cached prompt count | Reset policy | Verdict |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

Hash input kind is `raw_bytes`, `normalized_text`, or `token_ids`. Use
`exact_token_parity` only when token-ID hashes and the stop/count/cache/reset
fields all match. Label `text_only_agreement` explicitly; it is not token
parity and cannot support matched timing.

## 7. Performance

| Field | Value |
|---|---|
| Wall time (s) | |
| First token (s) | |
| Decode tokens/s | |
| MB/token | |
| Throughput tokens/s | |
| Repeats / variance | |

### Alternating cache tests, when applicable

- Server build and route probe, rendered byte and token ID digests, cold answers
- Process, slot, creation event, invalidations and restore source per return
- Planned and completed pairs by arm order and return visit
- First failed gate, interval and units, calls completed by type, cleanup evidence

## 8. Claims

List each claim and label it **measured**, **projected**, **self-reported**,
**vendor-reported**, or **independent**.

| Claim | Label | Evidence |
|---|---|---|
| | | |

## 9. Artifacts

| Artifact | Path | SHA-256 |
|---|---|---|
| Raw stdout | | |
| Raw stderr | | |
| Token IDs | | |
| NLL | | |
| Telemetry | | |
| GPU samples | | |
| Service logs | | |

## 10. Blockers and next step

- Blockers:
- Next skill/lane:
- Reviewer:
