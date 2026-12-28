# Alternating table lookups on the isolated SM75 build

**Stopped at the first comparison pressure gate.** Does opening item 17 with cache reuse disabled preserve a useful active-slot checkpoint through 34 → 17 → 34, and reduce first-visible latency on both returns? The [installed experiment](README.md) remains closed at zero generations after its 404. Keep all new records separate. The [renderer smoke](route-sm75.md) passed independent review of all six fixture pairs. It provides input pins only.

## Fixed budget and order

Use one exclusive session, six fresh processes, one slot chosen automatically and no explicit slot ID. Run serially in this order with no retries, substitutions or selective reruns.

| Process | Requests in order | Reuse |
| --- | --- | --- |
| Cold 17 | 17 | off |
| Cold 34 | 34 | off |
| Off 1 | warmup, reset, 17, 34, 17, 34 | off, off, off, on, on, on |
| On 1 | same | off, off, on, on, on, on |
| On 2 | same | off, off, on, on, on, on |
| Off 2 | same | off, off, off, on, on, on |

Compare Off 1 with On 1 and Off 2 with On 2. Warmup and reset both use the unrelated minutes question. Warmup is an explicit client request, with automatic server warmup disabled. Each generation gets exactly one preceding template and one tokenizer check outside the timer. Maximum 26 generations and 52 input checks, 78 authenticated POSTs total. Stop the series at the first failed gate.

## Process and input controls

* Repeat the [private smoke controls](route-sm75.md) for every process. Verify the reviewed executable, seven private libraries and both shards by hash. Use absolute paths, a fresh empty owner-only working directory, a clean allowlisted environment, controlled loader resolution and a separate ephemeral key. Check actual library and shard mappings by path, device and inode, listener ownership on 127.0.0.1 port 1248, authentication enabled and lab, UI and automatic warmup disabled. Use logs and sockets for readiness. No proxy, redirects, public endpoint or lab calls.
* Keep the smoke profile fixed with PROJECT=0, CPU expert offload, Jinja, reasoning off, 2048 context, batch and microbatch 128, two checkpoints, RAM cache zero, idle caching disabled, no snapshots or speculation. Record effective flags and allocation. Require equal expert slots, pool configuration, allocation size and pinned memory across processes. Reject unexpected tasks or truncation.
* Use the [default matrix payloads](../../../scripts/q4/renderer_parity.py) with one user message, temperature zero, seed 42, streaming and a 16-token cap. Send identical serialized bodies to /apply-template and /v1/chat/completions. Between them, send the returned string to /tokenize with add_special and parse_special true. Require HTTP 200, exact UTF-8 and ordered int32 little-endian SHA-256 pins and lengths 33/570/570. Record user-text hashes separately. The existing unauthenticated client cannot be used unchanged.
* Independently verify 1000 + 37 × item gives 1629 and 2258. Require fresh uncached references with zero cached tokens, 570 evaluated and five predicted, exact digits, visible hash, finish stop and complete stream terminator. Bind every table response to its own cold reference including counts and hashes. Require reset and warmup to return 120 with 33 evaluated, zero cached and four predicted. Reject wrong answers, incomplete streams, missing timing, invalid counts or hash drift. Cached plus evaluated must equal the pinned length.

## Attribution and decision

Retain ordered launch and release records keyed by process, slot and task. Match every comparison, creation, restore, capacity eviction, invalidation and clear to that timeline. Give each creation a distinct identity using its task and event ordinal plus position range and token count. Start each process empty. Remove entries when erased and invalidate lineage on any unaccounted reset. Verify the warmup snapshot is gone before attributing opener state. Require exactly one live matching creation for each restore, with logged n_past matching cache_n and evaluated tokens reconciling to the full input. A new creation at the same position starts a new lineage. Missing or ambiguous events preclude a survival claim.

Measure monotonic time from chat dispatch to first nonempty visible content and to stream completion. Report the opener, first switch, both returns and sum of the four table request durations separately. Exclude rendering, warmup, reset and process startup from that sum. For each of the four paired return comparisons require the off arm to restore the original opener's 442-token checkpoint (position 441), evaluate 128 tokens and beat its paired on arm on both replay count and first-visible time. Record actual on-arm restores without assuming 13. Report each difference individually. Mixed directions, pressure exclusions or uncertain lineage leave the benefit inconclusive. This tests a shared table prefix, with no claim about unrelated branches, installed-server behavior or production defaults.

## Guards and release

Hold the GPU lock throughout. Require AC, no other compute process, free GPU memory above 7000 MiB, CPU below 79 °C and GPU below 65 °C at startup. Monitor continuously and stop at CPU ≥94 °C, GPU ≥83 °C, throttle counter increase, thermal slowdown, AC loss, another compute process or 260 seconds per process. Require a clean five-second pressure window before each start and after readiness, and again after the explicit warmup settles for eight seconds. Use unrounded Linux PSI some deltas over every generation including references and controls. Require memory below 1% and I/O below 2% in every window. Save raw counter differences and elapsed times. No rounding into eligibility.

Always stop the owned process, verify clean exit, listener and compute PID release and remove its key before any next start. Release the lock on every series exit. Keep private logs local. Publish only reviewed aggregate outcomes and guard evidence.

## Partial result under protocol ca3b04d

Both fresh references passed their input pins, exact visible answers, stream checks and pressure gates. Each evaluated 570 tokens, reused zero and predicted five. The two processes each allocated 11,100 expert slots. These isolated cold starts do not estimate an opener effect.

| Reference | Answer | Memory PSI some | I/O PSI some |
| --- | ---: | ---: | ---: |
| Item 17 | 1629 | 0.1963% | 0.9102% |
| Item 34 | 2258 | 0.7264% | 0.8368% |

Off 1 passed its pre-start window. After readiness, 5.000362582 seconds contained 1,167 microseconds of memory stalls and 215,025 microseconds of I/O stalls. I/O pressure reached 4.300188%, above the strict 2% gate. The series stopped before the first Off 1 request. Two generations and four input checks ran in total. No comparison turns or retries ran. The three processes exited with status zero and released their keys, listeners and compute resources. The exclusive lock was removed.

The [lineage checker](../../../scripts/q4/alternating_lineage.py) reconciled 62 launches across two historical opener logs. Offline tests covered deletion, recreation at equal positions, capacity eviction and KV resets. These checks do not establish survival in this experiment. No paired latency, checkpoint survival or policy conclusion is available.

### Recheck a partial series offline

Run `python3 scripts/q4/audit_alternating.py /path/to/series` from the repository root. Supply the directory containing the original per-process subdirectories and their private `audit.jsonl` files. The checker reads only those files and prints an aggregate JSON record. It makes no server requests.

The audit requires a consecutive prefix of the frozen order and checks recorded guards, request order, status, input pins, cold comparisons and cleanup for started processes. It applies strict limits directly to microsecond deltas and elapsed seconds before rounding. A documented pressure stop is a valid audit outcome. Missing evidence, unexplained truncation and further calls or arms after a failed gate produce an error. A pre-start pressure failure occurs before process creation and has no server cleanup event.

The recorded series returned `pressure_stop` at `off1/post_ready` for I/O, two accepted cold references, four pin checks and zero comparison table turns. The checker counts observed generations including any pressure-failing request. It leaves latency unassessed even for a complete sequence. It checks event structure without independently authenticating artifacts, proving lock release or reconstructing checkpoint provenance from server logs.

The audit is specific to the reviewed build. It compares all ten recorded SHA-256 values to the build and shard manifests, requires 14 named positive inode entries and compares mappings across checks and processes. The cold tasks must each record one creation at position 441 with 442 tokens and no restore. The original files contain 40, 46 and 28 guard samples respectively. Startup and post-cleanup samples are checked separately. For retrospective coverage, require runtime samples on both sides of readiness with gaps at most 3.5 seconds from preflight completion through the last monitored event. The largest observed runtime gap was 2.951 seconds. This audit tolerance excludes the roughly six-second preflight interval and is shorter than either observed cold request. Sampling cannot exclude excursions between readings.
