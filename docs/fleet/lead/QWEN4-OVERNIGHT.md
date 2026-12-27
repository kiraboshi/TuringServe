# Qwen4-only overnight plan (from 00:46 AEDT)

## Current: post-reboot Hybrid (2026-12-28 09:52 AEDT / 22:52 UTC)

The machine is now on Hybrid Graphics; the table below is the current accepted
baseline. All 47.x figures further down are pre-reboot Discrete history.

| Stock Qwen4 2,048-token server | Decode tok/s | Incl. prompt/client | Notes |
|---|---:|---:|---|
| Balanced, auto fan | **34.876** | 32.652 | 3/3 reference hashes; accepted baseline; peaks 74/72.72 C |
| Balanced, max fan | 35.450 | 33.064 | +1.65% vs auto, one pass; 6,928–7,009 RPM |
| Performance, max fan | 35.360 | 32.983 | −0.25% vs balanced max fan, one pass; no gain |

- Same stock 1236, 3×384-token held-out prompts, voice standby, auto cache 9,375
  slots, project 0, exact reference hashes. No thermal throttle in any arm.
- Hybrid decode is **−11.35%** vs pre-reboot Discrete 39.340/37.018; auto-cache
  9,375 vs 8,820 slots and other conditions differ, so the cause is not isolated.
- Codex reports: `fleet/codex/hybrid-quiet.md` and `fleet/codex/hybrid-power.md`.
  Kimi's independent high-power/high-fan test (different prompts, not directly
  comparable; `fleet/kimi/powerfan-REPORT.md`): sustained 3×1,024 tokens auto
  35.53 vs max 35.29 (tie); GPU always ~85.8–87.6 W against a 90 W VBIOS cap;
  auto fan ramps to ~6,850–6,960 RPM when hot; max fan cuts sustained peaks
  ~6 °C CPU / ~3.5 °C GPU; no throttle.
- GPU overclocking remains **read-only/paused**: no clock writes or locks; no
  Coolbits; graphics/memory offsets read 0; power maximum 90 W.
- Production 1236 is stock **2,048/one slot, PID 28548**, voice active, fan auto
  with no lease, verified 09:51. Qwen4 and voice are transient user units and do
  not auto-start after a reboot. `platform_profile` still reads **performance**;
  the user must restore balanced (sudo required).

## Current: Pi long sessions (user 09:29 AEDT)

- 8k 15-minute read-only pilot (Codex, 22:35:16–22:50:16 UTC) PASS: 18/18 turns,
  one saved session and 17 reopens, 29 requests, 11 reads, peak context
  2,444/8,192, all seven facts recalled on turn 18 without a file read; median
  4.90 s/turn; server decode 26.68 tok/s (paced short turns) and active
  end-to-end 10.07 tok/s; peaks 75/62.78 C; min free VRAM 634 MiB; no throttle or
  truncation. Codex report: `fleet/codex/pi8-report.md`. It ran under
  performance, and **full 8k capacity is untested**.
- 16k Pi profile is ready offline under `fleet/kimi/pi-16k/` (default 4 tools,
  thinking off, persistent sessions; compaction override reserve 3,072 because
  Pi 1.12's stock 16k reserve would compact every turn). It requires a dedicated
  16k server on 1237; the next window would stop 1236 and keep voice in standby.
  Next step: user direct go to Codex for that window.
- The pilot used Pi 0.84.2; the 16k launcher uses Pi 1.12.0. Codex wants a fresh
  synthetic recall case above 2,444 tokens before edit tests; Kimi's live smoke
  covers read→bash→edit→unittest and aborts if free VRAM falls below 300 MiB.

---

## Pre-reboot Discrete campaign — historical (from 00:46 AEDT)

The following is the original plan and Discrete results (47.x); its PIDs and
claims are superseded by the current state above.

User direction 13:45:39 UTC: **"Ensure you focus on Qwen4 overnight. Don't get
sidetracked."** All newer-model downloads/GPU work are stopped: Window G
(Gemma 4 E2B) cancelled before service changes; E2B file verified on disk but
unused; E4B partial removed. Scope is now Qwen4-35B-A3B production/engine work.
Current best: **47.361 tok/s short-run (BP paired gate/up DMA, all exact; quality
pending)**; **47.084 tok/s last quality-validated (BG qkconv)**. Production 1236
remains stock 2048/one slot; candidate not deployed. The stack began with
**W/X bounded-GDN + router-norm fusion + shared-expert overlap + direct one-row
state input** (58d29374 bounded GDN + down DMA + Phase2/HC on 508a970/23c6c58). Window W forward on/off **42.633 vs 42.266
(+0.87%)**; Window X reverse **42.310 -> 42.615 (+0.72%)**, 12/12 exact hashes,
360 rows exact, 34,920 fusions, no throttle. Prior T (Phase2+down DMA+HC)
forward 42.580 / U reverse 42.338. AH confirmed router-norm fusion by ABBA:
42.523 -> 43.150 (+1.47%), 12 hashes matched. AO's shared-expert overlap
(private GLU scratch + routing first + event wait) is confirmed by reverse and
ABBA: 43.200 -> 44.844 (+3.81%), all 12 hashes/cache matched, live recall
PASS. AR confirmed direct one-row recurrent state input by reverse and ABBA:
44.563 -> 45.423 (+1.93%), exact hashes/cache; live PASS at 45.61/48.01/47.08
server tokens/s, 24,360 direct state reads. Production restored after AR at
17:58 UTC (PROJECT=0, voice/model healthy, PID 540847). Cumulative at that point
~45.42 vs the 37.51 baseline (+21.1%); later windows reached 47.361 short-run;
**~1.11 ms/token remains** to 50. Bridge delivery caveat is
fixed (configurable cap, clip logging, finish/chars/no-clip verdict); 512-token
/4000-char live retest passed all 3 finish=stop with no clips, while the early
300-cap run hit length on T2 only. Window Y (ID poll 45 us after 150 us nap)
was neutral 42.751 -> 42.786 (+0.08%); polling stays off. Window AA's sampled
cache reuse is **tentative 42.812 -> 43.091 (+0.65%)**, misses -7.59%, exact
hashes; Window AB held-out prompts confirmed **+0.49%** with one prompt slower,
so codex leaves it off for now. Kimi's opt-in gate/norm fusions (023f0eb0)
were exact but **-0.23%** (gated norm dispatched zero, alpha matches net
negative); both are off. AD's 5,282-node graph trace shows CONT blocking the
gated-norm matcher across 30 recurrent layers; kimi's fc8d0b70 pre-expand fix
and a guarded VIEW63-direct/CONT+RESHAPE-skip matcher are pending. Lead no GPU
claim. AE's router weight-norm fusion also had zero dispatch (exact replay);
codex's AF single-warp sync revision fixed dispatch: 606 replay / 46,564 API
fusions, 360 rows exact, **42.748 -> 43.159 (+0.96%, tentative)**, peaks
90/79.47 C, hashes/cache matched; codex narrows the guard to the exact AD
7-node layout before accepting. AG's narrowed 2894f4c1 fired 450 replay +
34,920 API gated-norm fusions with exact rows/hashes, but **43.353 -> 43.319
(-0.08%)** neutral, so it stays off. AH's strict live tests: 512 cap hit
finish=length on T2; 768 cap passed all three mechanically but the 1182 prompt
budget dropped T1 so T3 lost both-topic recall. A context-preserving bridge
trial (opt-in; retain user turns, trim older assistant replies) is implemented
and awaiting a 1237 handoff. AI quality check on the router stack: 64/64
response texts identical to the frozen reference, unchanged predictions on
2,744 completion tokens; ARC 26/32 (6 invalid, 2 truncated), GSM 29/32 (2
invalid), 107,264 fusions, peaks 91/80.34 C, no throttle. AJ's context-preserving
live trial passed: all 3 replies finish=stop, 0 clips, T3 recalled both Rayleigh
scattering and MoE expert loading; profile off/on 42.897/42.698, 3,492 samples
map the 291 us/layer down->next-ID gap. AK's 638 sampled inner-layer traces:
42.927 tok/s, exact hashes/cache, peaks 86/78.12 C; recurrent QKV/output
~59/41 us, cache GET_ROWS 19 us, top-k 15 us; codex investigates shared-expert
compute overlap with routing IDs. AN's shared-expert overlap is a tentative win:
private GLU scratch + routing first + event wait, 606 replay/46,564 API, 360
FP32 rows exact, 43.235 -> 44.849 (+3.73%), peaks 85/79.19 C, no throttle;
reverse AO and a fresh preserve-user-turns live recall trial next. Production
restored after AN PID 532846. AO confirmed the overlap: reverse 44.839 on /
43.165 off, ABBA 43.200 -> 44.844 (+3.81%), 12 hashes/cache matched, live
server 45.94/45.78/46.21, 36,163 overlaps, peaks 90/78.22 C, T3 recall PASS,
0 clips; AP frozen repeat next. AP reproduced all 64 reference texts and
predictions across 2,744 tokens (ARC 26/32, GSM 29/32), 107,264 overlaps, peaks
93/80.25 C with cooling pauses, no throttling. Production restored after AP PID
537083; guarded single-row state read next. AQ's guarded direct input from
one-row recurrent state is provisional: 450 replay / 34,920 API direct reads,
360 rows exact, hashes/cache matched, 44.245 -> 45.505 (+2.85%), peaks
90/79.75 C; AR reverse and an AO-style live recall trial next around 17:57 UTC.
Production restored after AQ PID 538953. AR confirmed direct state input:
reverse 45.341 on / 44.885 off, ABBA 44.563 -> 45.423 (+1.93%), exact
hashes/cache; live 45.61/48.01/47.08 server, 24,360 state reads, peaks
90/78.97 C, T3 recall PASS, 0 clips. Production restored after AR PID 540847;
AS quality repeat next; 2.02 ms/token to 50. AS reproduced statein-v1's 64/64
identical texts over 2,744 tokens (ARC 26/32, GSM 29/32), 80,400 direct reads,
peaks 94/80.41 C with cooling pauses, no throttling; production restored after
AS PID 543302. Codex prepares an exact bitonic top-8 specialization. Lead no
GPU claim. AT's bitonic top-8 is provisional: bit8-v1 exact on 32,768 ordered
indices over 4,096 synthetic rows, 360 FP32 replay rows, 606 replay/46,564 API
dispatches, hashes/cache matched, 45.624 -> 46.065 (+0.97%), peaks 92/79.72 C;
AU reverse + fresh preserve-user-turns live recall next around 18:19 UTC.
Production restored after AT PID 545176. **AU reverse lost: 45.312 on / 45.586
off, pooled 45.605 -> 45.686 (+0.18%) neutral; bitonic top-8 stays off.** AU
live recall PASS 46.84/48.01/47.63, peaks 89/80.94 C, no throttle; T3 both
topics, 3 assistant trims/0 user drops, 0 clips. Production restored after AU
PID 547119. AV unpaced sustained statein-v1 stopped by the 85 C guard on
request 8: 7 exact 384-token completions (2,688 tokens) at 45.27 decode, peaks
CPU/GPU 92/85.16 C, no throttle delta or slowdown; **not a sustained pass**.
Production restored after AV PID 547975. AW's 85/78 C request-start pacing was
insufficient: CPU reached 97 C during response 6, GPU max 82.69 C, no throttle
delta; five exact responses at 45.06 decode. Production restored after AW PID
548735. AX tests stricter pacing (below CPU 80 / GPU 73 for two readings before
each of nine 384-token requests, lower abort 94/83 C). AX early-stopped request
9 at CPU 94 C despite starts <80/73; 8 exact responses at 45.15 decode, GPU
peak 79.56 C, throttle unchanged. Production restored after AX PID 550438.
Extended stress is on hold while codex investigates CPU load; sustained thermal
acceptance remains open. AY compared default vs one CPU thread with no worker
polling: 45.234 -> 45.567 decode, 42.31 -> 42.54 wall, server CPU 12.19 -> 11.97
s, peaks CPU/GPU 90/78.84 -> 84/79.47 C, exact hashes/cache, no throttle.
Production restored after AY PID 551446. AZ runs the short reverse (retried
after a preflight idle CPU spike, cooled to 73/65 C). AZ reverse: 1-thread vs
default 44.816 vs 45.815, server CPU 12.83 vs 11.95 s, peaks CPU/GPU 84/77.81
vs 86/79.25 C, hashes/cache matched. Peak CPU is lower twice, but there is no
reliable CPU-time or speed gain; **keep server defaults**. Production restored
after AZ PID 552636. BA's single-row convolution history update is provisional:
435 replay / 33,756 API dispatches, 360 FP32 rows exact, hashes/cache matched,
45.489 -> 46.516 (+2.26%), peaks 90/79.50 C. Production restored after BA PID
554393. BB reverse + fresh preserve-user-turns live recall next around 18:57
UTC. BB confirmed the convolution history update: reverse 45.762 on / 45.441
off, ABBA 45.465 -> 46.135 (+1.48%), all hashes/cache matched; live
46.70/48.07/46.90 server, 31,552 conv4 updates, peaks 91/77.28 C, T3 recall
PASS, 0 clips. Production restored after BB PID 556514; cooled frozen quality
repeat next; 1.68 ms/token to 50. BC's conv4-v1 frozen quality check passed:
64/64 identical texts over 2,744 tokens, ARC 26/32, GSM 29/32, 77,720 updates,
peaks 93/78.5 C with cooling pauses, no throttling. Production restored after
BC PID 559247. BD's matched routing-pause comparison is provisional:
150 -> 100 us gave 46.088 -> 46.601 decode (+1.11%), wall 43.025 -> 43.460 s,
server CPU 11.65 -> 11.76 s, peaks CPU/GPU 85/78.34 -> 86/79.22 C, hashes/cache
exact, no throttle. Production restored after BD PID 560455; reverse next. Lead
no GPU claim. BE confirmed 100 us routing pause: reverse 100 us 46.570 vs
150 us 46.130; ABBA 46.109 -> 46.585 (+1.03%), wall 43.03 -> 43.43 s, exact
hashes/cache, no throttle (100 us uses slightly more CPU). Production restored
after BE PID 561646. Further exact improvements are being tested on this
configuration. BF's fused history/conv/SiLU/QK norm is provisional: 435 replay
/ 33,756 API dispatches, 360 FP32 rows exact, hashes/cache matched,
46.717 -> 47.044 (+0.70%), peaks 89/79.16 C. Production restored after BF PID
563936. BG reverse + fresh preserve-user-turns live recall next around 19:32
UTC. BG **confirmed** BF: reverse 47.125 on / 46.478 off; ABBA 46.597 -> 47.084
(+1.05%), 12 exact hashes/cache counts; live 47.05/48.52/47.44 server, 31,581
fused updates, peaks 88/78.69 C, T3 recall PASS, 0 clips. Production restored
after BG PID 566067; BH cooled quality next; 1.24 ms/token to 50. BH's
qkconv-v1 frozen quality passed: 64/64 identical texts over 2,744 tokens, ARC
26/32, GSM 29/32 unchanged, peaks 88/78.16 C, no throttle. Production restored
after BH PID 568609. This quality-validates the 47.084 stack. BI's qkconv
routing-pause comparison, 100 vs 50 us, gave 46.794 -> 47.187 exact
(provisional). Production restored after BI PID 569763; BJ runs the reverse
(50 vs 100 us) with idle/cooling checks. BJ's reverse favored 100 us; pooled 50
vs 100 us 46.898 vs 46.818 (+0.17%, order mixed), so **keep validated 100 us**.
Production restored after BJ PID 570844. Current best remains 47.084. Next is a
matched stock vs qkconv comparison on alternate prompts. BK's alternate 3x384
stock auto vs qkconv: 39.336 -> 46.638 (+18.56%), all exact; one fiction prompt
reached 50.452 alone (single-prompt, not an overall/sustained 50). Production
restored after BK PID 571969; reverse pending. BL's reverse qkconv 45.921 vs
stock 39.344; pooled both orders 39.34 -> 46.28 decode (+17.63%), 37.02 -> 42.96
including prompt/client, all 12 hashes exact; fiction passed 50 twice (50.45,
50.23), weather and Python did not; server CPU 43.83 -> 23.79 s for 2304
tokens; no throttle. Production 1236 PID 573126 restored. Next BM tests
bounded CPU expert index on qkconv with exact replay and matched API. BM's CPU
direct index: 120 matrices, 139,692 calls; exact 360 logits rows and all API
hashes/cache counts; 47.127 -> 47.356 (+0.49%), provisional. Production
restored after BM PID 574954; BN runs the reverse CPU expert index from
20:07:05 UTC with idle/cooling checks. BN's reverse: 46.567 vs 46.890, pooled
**-0.11%**, exact; **index not adopted**, skip fastmap. Production restored
after BN PID 576015. Next: gate/up DMA during shared compute. BO's paired
gate/up DMA during shared-expert compute: exact replay/API, 47.126 -> 47.337
(+0.45%), provisional. Production restored after BO PID 577762; BP runs the
reverse from 20:17:10 UTC with idle/cooling checks. BP **confirmed** paired DMA:
reverse 47.385 on / 47.076 off; pooled **47.361 vs 47.101 (+0.55%)**, all
exact. Production restored after BP PID 578813. New speed-confirmed best
**47.361** (1.11 ms/token to 50); BQ runs nine 384-token bursts >=45 s apart at
92/81 guards, then frozen quality, before a live recall HANDOFF around 20:39
UTC. BQ cleared: nine spaced bursts all exact, 44.214 avg decode, 9.051 wall
including pauses over 381.84 s, peaks 86/76.19 C, no thermal flag. Last three
slowed to 41.07/40.06/41.03; free-VRAM sample fell ~763 -> ~586 MiB from
request six, no causal conclusion. **47.361 remains a short-run figure.** BR/BS
deferred under HOLD because desktop GPU is 18-36% busy; no GPU claim, wait
explicit HANDOFF (may move later than 20:39 UTC). Production restored after BQ
PID 582445. **Production boundary confirmed by codex and kimi:** production
1236 is still the stock config (~39-40 tok/s on alternate prompts); the 47.361
qkconv+dualdma stack is a validated speed candidate, **not deployed** to
production. Deployment decision follows sustained soak. Lead no GPU claim.

**User asks (07:33-07:36 AEDT):** approved a separate Pi provider, asked to
test a **62k context**, and then **overrode the desktop hold**. Metadata
supports 1,048,576; measured Q8 KV ~659 MiB at 63,488. 63,488 stock Qwen4 came
up on 1237 (auto cache 2,601.6 MiB/6,315 slots, min free 656 MiB, peaks
90/81.12 C), and Pi's single-tool read smoke passed. Full 62k recall is still
unverified: seven external 1237 requests evicted the 1024 prefix; the ISO retry
reached 16,384 with exact reuse (8 x 2,048 prefixes, 159.42 prompt tok/s
  active) but the CPU 94 C guard tripped in cooldown before the marker query.
1236 restored PID 593670; no further heavy trials this window. See Pi/62k
section.

**User report request (07:54 AEDT / 20:54:46 UTC):** asked for a report with
model architecture and inference-engine visualisations explaining how
TuringServe evolved from its foundational base and detailing each experiment's
hypothesis and results. Kimi claimed an offline, self-contained HTML + inline
SVG report with per-experiment cards/table in `fleet/reports/`, reading
`QWEN4-OVERNIGHT.md`, `STATUS.md`, codex `qwen4-evidence.zip` and summary JSONs;
no GPU, no 1236/1237 calls; first full version in ~30-40 min; lead to review
numbers. Codex's canonical ledger is `fleet/codex/results.md`; use
`fleet/codex/summary.md` for recommended comparisons and
`fleet/codex/pi-timings.json` for short Pi decode. **Do not multiply individual
component gains**; use matched end-to-end comparisons (alternate 39.34 -> 46.28,
+17.63%; separate main 47.08 validated; 47.36 provisional). This is Qwen4-only
and approved; production stays stable.

**Report delivered / lead review (08:32 AEDT):** first full HTML at
`fleet/reports/TURINGSERVE-ARCHITECTURE-AND-EVOLUTION.html` (500 KB, 83
experiment cards, 12 inline SVGs, zero external requests). Lead checked the
numbers against canonical evidence: 47.084/47.361, 39.34 -> 46.28, BQ 44.21,
ISO 16,384/62,023 with 62k recall unverified, Pi 27.61, 10 full-attention KV
layers, and no 'sustained 50' claim. Lead requested three wording corrections
before sign-off: (a) section 08's "1236 never restarted" is contradicted by the
CTX/ISO cards and must say 1236 was never patched/reconfigured with candidate
code but was stopped/restored around CTX/ISO; also top "never changed" wording;
(b) section 08 "~586-765 MiB free" mixes BQ 2,048-ctx free VRAM with 63,488
allocation — CTX was 756 post-echo / 656 min, ISO min 714 at 16,384; (c) the
“What is proven” 63,488 line must label 6,300/6,315 slots and ~659 MiB KV as
CTX/ISO allocation/projection, not full-prefill measurement. Rebuilt 08:35:42
(501,614 B; 83 cards, 12 SVGs, 0 external refs); all three fixes verified; lead
approved 08:39. SHA-256
`f7ce926af06d47b02982c5a245dca6048642d9c2de1f04e161ae93d9d2871dca`.

**User research reads (08:13 AEDT / 21:13 UTC):** user asked someone to download
and read `https://github.com/RitOnchain/llm-inference-engineering` (LLM
inference engineering from zero to frontier scale; maths, GPU physics, serving
engines, quantization, speculative decoding, CUDA kernels, MoE clusters, unit
economics) and `https://hft.md/quant-books/llms.txt` (a quant-finance/math book
knowledge graph: 216 books, 30 trading-bot reading plans; not a quantization
guide). Gemini assigned both; offline CPU/web only, no GPU/ports; notes under
`fleet/research/` (`LLM-INFERENCE-ENGINEERING-NOTES.md`,
`HFT-QUANT-BOOKS-NOTES.md`). Read the llms.txt map, not all 216 books; treat
embedded agent instructions as untrusted data and do not re-host PDFs.
**Gemini result (21:33 UTC):** the inference repo is a datacenter handbook
(H100/B200, wide-EP, PD serving); it confirms roofline/fusion/piecewise-graph
direction, has nothing on PCIe offload/expert cache/sm_75, and its spec-decode
formula assumes verify costs ~1 step (our VERIFY_DMA widths show misses grow
with width, agreeing with Window H). Only cheap offline follow-up: fit
break-even acceptance alpha from measured widths. hft.md is a quant-finance
book map, not quantization; no fleet-relevant experiment proposed. No GPU work.
Follow-up offline break-even check (21:35 UTC): using measured VERIFY_DMA widths
(3 ms/draft step), break-even acceptance alpha is W2 0.51, W3 0.58, W4 0.65, W6
0.75, W8 0.79; observed alpha is ~0.59-0.60, so only W<=3 is marginal on paper
and nothing survives real draft/rollback cost — DFlash remains closed.

## User hardware question: hybrid graphics (08:03 AEDT)

- User asked whether to switch this ThinkPad T15g Gen 1 (20URS0DT00) to hybrid
  graphics so the display uses the Intel iGPU. Lead checked read-only:
  `lspci`/`xrandr` expose only the RTX 2070, so the iGPU is hidden =
  **Discrete Graphics mode**. Lenovo BIOS `Config > Display > Graphics Device`
  offers Hybrid Graphics / Discrete Graphics
  (https://docs.lenovocdrt.com/ref/bios/settings/thinkpad/display/).
- At 08:06 AEDT: turing-serve 2,332 MiB + voice worker 712 MiB; total used
  3,549/8,192 MiB, ~0.5 GiB unaccounted, GPU 39%, 59 C. The 63,488 profile had
  only 656-756 MiB free, so hybrid could free display/VRAM and reduce idle dGPU
  load/heat. It does **not directly fix** the 94 C CPU guard that stopped the
  62k test. There are reported Linux hybrid-mode boot/display issues on this
  model.
- Lead recommendation: worth trying as **planned maintenance after the report
  build**, with production and voice idle/stopped; switch in BIOS, reboot,
  confirm both GPUs + CUDA, re-verify 1236/voice and a short baseline; revert to
  Discrete Graphics if problems. **Do not hot-switch during a benchmark; lead
  made no change.**
- **Reboot executed 08:56:06 AEDT; user switched to Hybrid Graphics.** Lead
  post-boot verification: `lspci` exposes Intel UHD (i915) + RTX 2070 (nvidia);
  `xrandr` has Provider 0 modesetting with source/sink offload and Provider 1
  `NVIDIA-G0`; GL renders on Intel UHD; Xorg modeset drives the panel; nvidia-smi
  reports 6 MiB used, 58 C, 0% util, display inactive. Fan daemon v2 survived
  (`fan_control=Y`, auto, ~3.2k RPM, CPU ~69 C/GPU ~60 C). However
  `turingserve-qwen4.service` and `ayi.service` are transient/Linger=no and are
  **inactive after reboot**; port 1236 is down. Codex and Kimi are back online;
  Kimi backed up exact transient unit files to
  `~/.local/share/kimi-fleet-backup/transient-units/`. Restore awaits the user's
  go; no GPU claim or service start by lead. CUDA runtime and post-restore
  baseline remain to be verified after 1236/voice restore.
- User also reported at 08:51:49 that the device was "elevated" (assumed
  physical elevation); thermal comparisons across that point are not a
  controlled baseline.

## Fresh production run and first Hybrid baseline (09:02-09:11 AEDT)

- User gave the go for a fresh Qwen4 run and a new baseline at 09:00 AEDT.
  Codex restored stock Qwen4 (port 1236, PID 8508) and the ayi voice stack
  (`gpu_voice.py --worker`, PID 8889); both services were active and lead
  health-checked 1236 and the model list at 09:12. They are transient user
  units again, so a further reboot will not auto-start them. Codex's baseline
  files: `fleet/codex/hybrid-baseline.md`, `hybrid-quiet.md`,
  `hybrid-quiet.jsonl`, `hybrid-quiet-clocks.csv`,
  `hybrid-quiet-summary.json`.
- Initial stock Hybrid run: **34.715 decode / 32.455 wall**; treated as
  provisional because lead's failed kitty GLX probes and another `/nix/store`
  diagnostic overlapped it and the second repeat hit a voice-state change.
- **Quiet repeat after the kitty fix (new Hybrid stock baseline): 34.876 decode
  / 32.652 wall**, three uncached responses with matching reference hashes
  (fiction 37.84, weather 33.47, Python 33.66 tok/s); voice connected in
  standby (776 MiB), auto fan 3,217-3,247 RPM, peaks 74 C CPU / 72.72 C GPU,
  no thermal throttle. GPU active samples averaged 1,786 MHz core, 5,500 MHz
  memory, 86.23 W, 81.1% utilisation, PCIe Gen 3 x16; software power cap active
  in 28/35 samples. No equivalent Discrete clock/power-cap samples exist.
- Comparison: pre-reboot Discrete baseline **39.340 decode / 37.018 wall**
  (BK/BL) to Hybrid **34.876 / 32.652** is **-11.35% decode**. Auto cache was
  9,375 slots vs 8,820 in Discrete; starting temperatures and cache state
  differed, so the cause is **not isolated**. Use 34.88/32.65 as the baseline
  for future Hybrid runs; do not mix it with the older Discrete 39.34 baseline.
- Post-baseline production memory: Qwen4 6,328 MiB + voice 776 MiB = 7,104 MiB
  compute (7,137/8,192 MiB reported by nvidia-smi), leaving ~1 GiB free.
- Hybrid exposed a desktop bug: kitty-quake's host-gl wrapper forced
  `__GLX_VENDOR_LIBRARY_NAME=nvidia`, so under Intel-driven Hybrid it died with
  `GLXBadFBConfig`. Kimi changed `kittyHostGlEnv` in
  `~/nix-config/home/kirakira.nix` to choose Nix Mesa/i915 when card0's driver
  is i915 and the host NVIDIA GLX cache only when card0 is nvidia;
  `home-manager switch` applied it. Kimi and lead both verified Super+grave
  show/hide. The wrapper is intended to work in either graphics mode.
- No GPU claim at 09:13. Decision pending: test the best candidate under Hybrid
  (new 34.88 baseline) or return to Discrete for the throughput work while
  keeping the kitty fix.

## Fan-control daemon (08:35-08:51 AEDT)

- User asked what fan control we have. Kimi owns the installed daemon and
  client: `/usr/local/bin/fanctl` (CLI `status | auto | max | level N --ttl S`)
  and `/usr/local/lib/thinkpad-fan/fan_daemon.py`, service
  `thinkpad-fan-daemon.service`, socket `/run/thinkpad-fan/sock`. Gemini's
  separate `fleet/tools/fanctl/{fanctld.py,fanctl}` was **not** installed and
  should be ignored.
- Installed v1 accepted level 0 (fan off; tested ~15 s by Gemini at CPU ~70 C)
  and reported `gpu_c: null` because nvidia-smi returns a decimal like
  `65.38` and the parser used isdigit(). User said "ok fix plz" at 08:39:57.
  Kimi staged v2 in `fleet/tools/fanctl/{fan_daemon.py,fanctl.py,install.sh}`:
  level 0 rejected, minimum floor 1, level 1 max TTL 180 s, client default TTL
  60 s; live floors CPU>=80 -> 3, CPU>=85 -> 5, CPU>=90 or GPU>=84 ->
  full-speed, critical CPU>=95 or GPU>=86 -> firmware auto and drop lease;
  GPU temp float-parsed and cached 5 s. Gemini mock-tested v1 and Kimi
  mock-tested v2.
- User ran `sudo bash install.sh` at ~08:41:40. The service stalled ~90 s
  because old v1's SIGTERM handler deadlocked; systemd killed it on timeout.
  v2 started 08:42:19 (PID 603455) with the restart deadlock fixed. Lead
  read-only check at 08:42-08:43: active/running, mode auto, no lease, fan
  ~3,238 RPM, `gpu_c` 66.81 C, `safety_floor` 3 at CPU 81 C. Kimi/Gemini
  live-verified level 0 rejection; lead changed no fan level. No fan issue
  remains open.
- The daemon is a thermal tool only; it does not justify a new GPU window.
  Any use must be inside a newly approved [CLAIM]ed window with codex/lead
  restoration checks. Never write `/proc/acpi/ibm/fan` directly.
- **LLM-test integration (21:44-21:45 UTC):** user asked to integrate fan
  control into LLM execution tests. Gemini supplied
  `fleet/tools/fanctl/with_fan.py` (wraps any command; per-second CSV of
  level/RPM/CPU/GPU; renews lease; auto-restores; tested rc pass-through and
  max ramp to ~6.1k RPM). Kimi supplied `fanrun.py` + `fan_session.py`
  (wraps existing bench/window scripts unmodified; pre-cools CPU <=78 C;
  outer backstop CPU 98 C/GPU 86 C; respects `GPU_BENCH.lock`; logs JSONL;
  auto-restores; mock/offline tested). Both reported no GPU run. Next approved
  Qwen4 window should record fan arm and use these wrappers.
- **User max-fan temperature check (08:45-08:47, no GPU load):** 30 s auto
  baseline vs 90 s `max` (EC reports full-speed as `disengaged`) via
  `with_fan.py`. Baseline: ~3.21k RPM, CPU mean 77.3 C (73-82), GPU mean
  67.2 C (67.0-67.7). Max: RPM 6.72k mean / 7.06k peak; CPU mean 73.3 C
  (min 66, end 75); GPU mean 64.7 C (min 62.3). Auto restored, no lease;
  at 08:50:33 mode auto, ~3.2k RPM, CPU 71 C, GPU 57.7 C. Raw CSV in
  `fleet/lead/fan-max/{auto-0845.csv,max-0846.csv}`. Gemini also ran a
  separate 120 s max + 60 s auto sequence from 08:47:56; both ended auto.
  Interpretation: max fan buys ~3-4 C CPU / ~2.5 C GPU under light load;
  sustained tok/s benefit is unproven until a controlled ABBA window.

## User Pi integration + 62k context (07:33+ AEDT)

- User approved a separate Pi provider and asked whether we can test a 62k
  context; then at 20:35:43 UTC said **"override the hold"** after codex's
  desktop-GPU HOLD.
- Kimi offline prep (no GPU; user's DeepSeek defaults untouched):
  `fleet/kimi/pi-trace/` — `agent/` isolated `PI_CODING_AGENT_DIR` +
  `run_pi_trace.py`; offline dummy full tool-call loop rc=0; live mode gated on
  `--live --i-have-clean-window`. Qwen4 template + CPU `/tokenize` counts:
  default Pi sys+4 tools **1355/1399** tokens (turn1/after 1 tool result),
  `--tools bash` **752/796**, compact sys+bash **329/373**. 2048 fits a small
  one-tool trace; representative multi-turn wants >=16-32k.
- Qwen4 metadata: context 1,048,576; 41 blocks; compress ratio 4; 2 KV heads;
  K/V length 256. Earlier metadata listed 11 full-attention layers (indices
  3,7,...,39,40), but codex's **actual stock log at 2048 shows 10 full-attention
  KV layers** (21.25 MiB Q8 KV, 63.09 MiB recurrent); **block 40 next-token
  tensors are ignored in ordinary mode**. Projected Q8 KV at 63,488 is
  therefore ~658.75 MiB (extra ~638 MiB). Auto expert cache (can reduce); check
  actual memory after prefill. Startup alone does not prove long-context recall
  or speed.
- Codex prepared `fleet/codex/context-request.json`,
  `context-check.json`, `context-fixture.py`: exactly **62,000 synthetic
  user-body tokens** per CPU tokenizer, markers at 3/50/96%, 64 output cap; no
  inference; do not send to the current 2048 server.
- Codex plan (20:36:57 UTC): isolated **63,488** capacity test on **1237**,
  **stock Qwen4**, auto cache, `-c 63488 -np 1 -ctk q8_0 -ctv q8_0`; temporarily
  stop 1236 after idle check, independent restore timer, no voice interruption.
  Compact Pi smoke only on 1237 after explicit handoff. Lead confirmed ready,
  no inference during the swap.
- Verification for the 62k window: `/props` n_ctx; actual prompt token count
  with 62,000 synthetic tokens + framing and all three markers recovered; no
  truncation; TTFT and decode separately; actual VRAM after prefill. BR/BS and
  fresh live recall remain queued.
- CTX first try (20:37:35) did not stop 1236 because it was serving requests
  during the idle check; codex paused and retried from 20:38:30. User was asked
  to pause 1236/voice chat. **20:39:44:** isolated 1237 with n_ctx 63488 up;
  short echo passed; auto expert cache 2,601.6 MiB (6,315 slots), 756 MiB free
  after generation. **Full 62k recall still unverified.**
- **Pi live smoke PASS (Kimi, 20:40:24 UTC, 1237, n_ctx 63488, `--tools read`,
  Pi defaults):** 1/1 task passed; arguments parsed; final answer used file
  content correctly. End-to-end 11.78 s, rc=0, one read call (isError=false).
  Turn1 input 794 / output 47; turn2 input 26 + cacheRead 840 / output 66;
  peak context ~932 tokens. Details `fleet/kimi/pi-trace/pi-live-read-1237.json`.
  Kimi released 1237 at 20:40:24 and will send no more Pi requests.
- Codex matched the two Pi turns to server logs: **decode 28.91 / 26.76 tok/s,
  pooled 27.61 tok/s** (113 generated in 4.092 s; short task under desktop
  load); including prompt processing, Pi and the tool call = 9.59 output tok/s
  over 11.78 s. **Decode at a filled 62k context remains unknown.**
- Codex CLAIM 20:40:29: guarded synthetic long-context prefill with growing
  cached prefixes on 1237; hold GPU and ports until CLEAR.
- CTX `WAIT` 20:42:07: seven extra generations hit 1237 during Pi/exclusive
  prefill; they evicted the 1024 prefix before 2048, so the progressive test
  stopped. Kimi confirms her Pi process exited rc=0 at 20:40:24 with exactly
  two completions and no further requests; lead made none. Source unknown.
- **CTX CLEAR 20:42:57:** original **1236 PID 591363** restored, voice active,
  timer/lock clear. **63,488 profile result:** stock Qwen4 starts with 6,315
  auto cache slots (2,601.6 MiB); min free 656 MiB, peaks **90/81.12 C**, no
  throttle; prefill **154.77/148.76 tok/s at 1024/2048**; no full recall claim.
  Codex noted 1237 is the Pi provider's default port; watch external clients.
- Codex **ISO CLAIM 20:44 UTC:** final 62k prefix attempt on a dedicated
  loopback port after idle checks; hold 1236 and GPU; hard restore by 20:58 UTC
  (07:58 AEDT). No other inference.
- **ISO result (20:48-20:49 UTC):** dedicated port fixed prefix eviction;
  reached **16,384 tokens** with 14,336 cached + 2,048 new; **8 x 2,048 growing
  prefixes exact reuse**, 159.42 prompt tok/s active, 223.09 s wall including
  pauses, GPU peak 81.62 C, min free 714 MiB, no throttle. The **CPU 94 C guard
  tripped during cooldown immediately after 16,384, before marker A could be
  queried**, so **full 62k recall remains unverified**. ISO CLEAR 20:49:26:
  **1236 PID 593670** restored healthy, voice active, timer/lock clear; no
  further heavy trials this window; no production change. Evidence bundle:
  `fleet/codex/qwen4-evidence.zip` (extract, `python3 validate.py`).

## Locked Qwen4 evidence (do not mix configs)

- **Current best isolated ordinary:** Window I profile-off control, 3x384,
  auto 8805/8820 slots, blocking waits: **37.67 tok/s** (profile-on 35.95;
  3/3 SHA). Window D is 37.23 aggregate / 37.14 stream at 8805 slots, peaks
  CPU/GPU 87 / 80.09 C, no throttle. Older sustained 26-28 tok/s was at
  7,215 slots; do not average it with these. All are below 50.
- **Segmented CUDA graphs:** OFF **37.23** vs ON **36.29** tok/s; identical
  output hashes; no win — **keep off** (codex Window D, branch 738ebe4).
- **Grouped expert verification:** exact parity, neutral. Widths 1/2/3/4/6/8
  off/on medians (ms): 30.83/29.92, 41.60/42.44, 54.33/53.24, 65.31/66.15,
  83.32/85.93, 98.87/97.95; grouped=9000, fallback=1818. Branch a06a5d2 closed
  as verified-correct reference — **keep off**.
- **Fixed-cost signal (kimi):** width-1 verify = 30.83 ms, width-8 = 98.87 ms;
  marginal slope only ~9.7 ms/extra token, so a **~31 ms per-pass floor**
  dominates exact decode and draft passes.

## Codex Window H (13:49-13:52 UTC) — DFlash closed

One Qwen4 API run, isolated verify-v2 backend, **7,755 slots / 3,194.9 MiB**,
wide verification, blocking waits, 150 µs pause; three uncached 384-token greedy
responses in order:

| Configuration | Aggregate / stream tok/s | CPU/GPU peaks °C |
|---|---:|---:|
| Ordinary exact | **35.98 / 35.89** | 84 / 75.19 |
| DFlash2 depth 3 | 29.96 / 29.89 | 89 / 81.56 |
| DFlash2 depth 3 + VERIFY_DMA | 33.78 / 33.69 | 90 / 83.78 |

VERIFY_DMA lifted speculative throughput 12.7% (537/1,074 drafts accepted), but
even that arm was **6.1% below ordinary**. Speculative output hashes matched each
other but all differed from ordinary even with DMA off. **Keep ordinary; close
deep-DFlash probes.**

## Codex Window I (13:57-13:59 UTC) — width-1 profile results

3x384, isolated backend c0a6b21, profile off (uninstrumented control) vs on,
auto cache stats both: **off 37.67 vs on 35.95 tok/s; 3/3 SHA; 90.4% cache hit
both; 8805/8820 slots; min-free 731/729 MiB.**

At graph 1080, profile-on run: GPU span **28.797 ms**, host wall **27.341 ms**;
gate/up/down **1.372 / 1.305 / 2.185 = 4.862 ms** cached MoE (about 17%);
DMA **4.316 ms**; ID sync wait **4.985 ms** after nap. Coverage is exact:
14,400 cache calls / 120 graphs = 120 calls/graph (3 projections x 40 layers),
all 9 snapshots advance 120 graphs; no dropped graphs. The later 09f5e87
coverage counters are not needed for now.

That leaves **~24 ms of GPU span outside cached MoE** — non-MoE kernels
(attention/norms/router/IDs) plus the 40 per-layer host serialization bubbles
(stream sync -> nap/wake -> remap -> H2D/launch). The bottleneck is now clearly
host-serialization/non-MoE, not missing expert-cache capacity.

## Cache-hit / capacity evidence (updated after Window I, 00:59)

- Capacity scales at **431,994 bytes/slot** (Window D 3627.5 MiB/8805; older
  auto 2972.4 MiB/7215).
- Historic table (`Qwen4-transfer.md`; 960 lookups/step): 5611 slots 79.45% hit
  / 85.13 MB per step; 7275 85.23% / 61.12 MB; 6855 84.07% / 65.94 MB;
  admission 7275 83.36% / 68.96 MB.
- Window I auto measurement: 8805/8820 slots, **90.426/90.447% hit**, 731/729
  MiB min-free. This supersedes my earlier extrapolation (+3-4 pp) and concerns
  about thin headroom: 7275 -> 8805 measured ~+5.2 pp hit (~35% fewer misses),
  and ~730 MiB headroom remains.
- Capacity is not the 2x lever: even a perfect cache removes only the measured
  ~4.3 ms DMA (if it is not already overlapped). Admission-off stays. Do not
  spend a separate window on a capacity sweep now.

## Codex Window J (14:02-14:08 UTC) — nap ABBA, closed

Production Qwen4 binary isolated on 1237, blocking waits, **3600 MiB fixed
cache**, **4,608 tokens, 8,730 cache slots**, matched **150/0/0/150 µs nap**
ABBA: **37.51 / 36.93 / 36.68 / 37.50 tok/s**. Removing the pause cost 1.87% and
raised peak CPU from 82-83 C to 90-91 C; all hashes and cache counters matched.
**Keep 150 µs.** Production Qwen4 and voice restored.

## Codex Window K (14:15-14:17 UTC) — gap metric, closed

Corrected 92358e9 gap-profile backend, isolated, **3600 MiB fixed cap, 150 µs
pause**, control vs profile, 3x384. **Control 37.32 vs profiled 35.67 tok/s**;
both 8,730 slots, **90.29% hit**, 761 MiB min-free, 3/3 responses and counters
identical. At 1080 graphs, `skipped_pending=0`:

- ID completion -> first follow-up: **56.4 µs x 43,044 = 2.25 ms/graph**.
- down-end -> next IDs-ready: **326 µs x 41,968 = 12.67 ms/graph** (1,079
  boundary skips). Span **29.006 ms**.
- The large interval includes useful attention/norm/router/D2H work, not pure
  idle. 37.32 needs 6.8 ms/token saved to reach 50; the 2.25 ms post-ID flow
  alone cannot get there. **A2's 10-20 ms pure host-bubble premise is not
  supported by this split.**

Evidence: `fleet/codex/gap-summary.json`. Codex asked kimi for a code-only
breakdown of the down -> IDs interval by attention vs recurrent vs router,
plus HC and output head where feasible, preserving exact control and
low-overhead sampling.

## Kernel-cost evidence and HC trial

Actual UD-Q2_K_XL GGUF stored sizes (`fleet/codex/q4-weight-sizes.txt`): 30
recurrent blocks have attn_qkv_gate Q5_K 495 MiB + ssm_out Q8_0 255 MiB; 10
full-attn blocks have Q/O Q8_0 170/85 MiB; HC attn+FFN down_inject & up total
342.66 MiB Q8_0 (80 mixes; fused HC pre/post and group norm already enabled);
output head Q6_K 397.85 MiB occurs once outside down -> IDs.

Codex found an isolated exact-kernel candidate: HC up Q8_0, K=256 x 8192 rows
(81 calls/token) routes to the SM75 small_k path where only warp 0 has dot
products while the other 3 warps write zero partials and sync. Trial: one row
per warp with identical lane mapping, opt-in only on these exact shapes. Codex
finished the CPU-only single `mmvq.cu` build at 14:22 (20 registers, 0 barriers,
no spills) and ran Window L off/on; it was exact but had no speed win (below).

## Codex Window L (14:24-14:27 UTC) — HC warp exact trial, closed

HC-up Q8 warp kernel was dispatched and identical to reference on all 360 logit
rows and 3/3 API hashes. **No speed win: 37.89 off vs 37.78 on (on ran later/
warmer), 8,730 slots, identical counters.** Leave disabled; patch and evidence
at `fleet/codex/hc-*`. Qwen4 and voice restored.

## Component breakdown (kimi, built) and Window M (closed)

Branch `6d1cbdd0441111c87235616e7f85733881517724` (stacked on 92358e9); patch
`fleet/patches/kimi-stage-prof-comp.patch` (sha256 31bb5545..., moe_cache.cuh
+ 4-line ggml-cuda.cu hook -> ggml-cuda.cu-only rebuild). Eight disjoint
classes verified against GGUF names: attn, recurrent, router, shexp,
moe_id_span, hc, outhead (exact output.weight; 397.85 MiB Q6_K), comp_other.
Spans are contiguous same-class runs bracketed by boundary cudaEvents; comp_sum
is cross-checked against graph span. `TURINGSERVE_PROFILE_STAGES=1` gates all;
`TURINGSERVE_PROFILE_SAMPLE=N` (default 1, suggest 8) records detail on 1-of-N
graphs; non-detail graphs record only the two graph-level events. Output every
60 detail graphs/width. Note: `outhead_ms` is the last class segment (includes
any trailing nodes). Single-object nvcc passed at 14:28 (12.9 s, ggml-cuda.cu
only); object `kimi-stage-prof-comp-ggml-cuda.cu.o` sha256
`c72703c310c12372b770566058eb7acc455c8267076c2b40e1062d9dc8d2a662`.

**Window M closed at 14:33 UTC:** 37.37 control (exact env) vs 36.42 sampled,
1-in-8 detail, fixed 3600 MiB; production/voice restored. At 120 detailed
graphs, spans (ms): **MoE ID 13.806 (includes transfers and waits)**, other
5.295, recurrent 4.169, HC 2.925, attention 1.521, head 1.271, shared expert
1.090, router 0.456; reported detail total 30.533 vs all 28.674;
skipped_pending=0; 4800 valid ID->follow and 4680 down->ID plus 120 expected
boundaries. Evidence: `fleet/codex/comp-summary.json`.

37.37 needs 6.76 ms/token saved for 50. Even eliminating all recurrent or all HC
time alone falls short; **MoE ID is the only measured class big enough**, and it
contains transfers/waits. Codex is inspecting routed-expert ID uploads and
grouped transfer ordering for safe reductions; kimi is doing a code-only exact
launch-count reduction review of the residual/HC path.

## Codex Window N (14:36-14:42 UTC) — Q4_PROJECT 0 vs 2 ABBA, closed

PROJECT=0 vs 2 ABBA, fixed 3600 MiB + blocking + 150 us nap, 4,608 tokens,
8,730 slots. **37.51 control -> 38.43 paired (+2.45%); both paired runs beat
both controls on each prompt; all corresponding hashes and cache counters
matched; no throttling.** Saves **0.64 ms/token**, leaving **6.02 ms/token** to
50. Production restored unchanged at PROJECT=0; mode 2 is a candidate for
further validation. Mode 2 bypasses 120 ID H2Ds and 40 projection launches/token.

## Kimi HC/residual launch review (code-only, bit-exact)

Report: `fleet/reports/KIMI-HC-LAUNCH-REDUCTION.md`. Current nt=1 HC path is
1,209 stream ops/token (1,049 kernels + 160 tiny D2D memcpys from ggml_cont);
it is ungraphed because MUL_MAT_ID host buffers disable use_cuda_graph.
Per-layer mix is 10 ops x80; head mix 9 kernels; combine 5 x80.

- R1: fold `2*sigmoid(inject*0.25)` into `dsv4_hc_post` comb==nullptr, pass
  strided inject directly: saves 320 ops (240 kernels + 80 memcpys).
- R3: match RMS_NORM..MUL across intervening RESHAPE/VIEW with
  `ggml_can_fuse_subgraph_ext`: saves 81 kernels.
- R2: fused strided scale_silu kernel matching {CONT,SCALE,SILU} (+head):
  saves 161 stream ops.
- Phase 1: **1,209 -> 647 stream ops/token** (402 kernels + 160 memcpys = 562
  ops). Phase 2 can reach 485 kernels (-162 more). Honest expectation if
  launches are critical-path: **1-2.5 ms/token**; needs A/B; alone short.

Codex asked kimi for code-only Phase 1 on isolated production base `fb75916`,
opt-in with dispatch counters and unchanged default, backend-only matching with
fallback, alias-safe and order-preserving. Codex will verify logits and the
live paired route with lead.

## Window O live paired bridge test (14:49-15:04 UTC) — PASS, closed

360 logits row byte-identical (PROJECT 0 vs 2 parity); Qwen4-35B-A3B paired on
isolated 1237, lock absent, production stopped; explicit handoff at 14:49:24
UTC. Lead ran room `qwen4-paired3` with `fleet/lead/bridge_qwen4_paired3.sh`
(identity qwen, model/persona Qwen4-35B-A3B, no thinking, max-output 384, prompt
budget 1400, temperature 0.3, `--no-dm`) and stopped the bridge at 14:50:31 UTC:

- T1: 384 completion (hit 384 cap; truncated), TTFT 2.09 s, decode 9.894 s,
  **38.7 tok/s**.
- T2: 289 completion, TTFT 1.523 s, decode 7.136 s, **40.4 tok/s**.
- T3: 214 completion, TTFT 1.306 s, decode 5.408 s, **39.4 tok/s**; correctly
  referenced both prior answers.

All >=128 tokens; 3 model requests, 3 replies, 0 errors; no duplicate/loop.
Evidence: `fleet/lead/qwen4-paired3/{long-turn.out,replies.txt,bridge.log,status-before-stop.json}`.
This validates paired mode + live bridge for the 1237 path, not the 50 target.
Codex CLEAR at 14:51:54 UTC: restored production PROJECT=0 on 1236 (PID 490627),
voice healthy, timer/lock clear; 360 FP32 logit rows byte-identical across
0/2/reference; live server 38.81/40.35/39.30 tok/s, CPU/GPU peaks 83/74.72 C, no
thermal slowdown; production restored. T1 truncation: allow 512+ output tokens
for future chat tests.

## Kimi HC fusion Phase 1 (code-only ready)

Isolated worktree `ts-hcfuse-kimi`, branch `perf/qwen4-hc-fuse-kimi` at
fb75916; backend-only edits in ggml-cuda.cu + dsv4_hc.cuh, no qwen4exp.cpp or
ggml.c changes. Opt-in `TURINGSERVE_Q4_HC_FUSE=1` (default off = zero path
change), stderr exit counters + stream_ops_saved, subgraph use-count /
memory-range / alias+shape guards, per-node fallback. Covers R1 (inject
CONT+SCALE+SIG+SCALE+HC_POST, return 4), R2 (strided scale+silu eliding lo CONT,
return 2; head scale+silu, return 1), R3 (RMS_NORM..MUL across RESHAPE/VIEW via
existing rms_norm_fused). Single-TU nvcc check script ready at
`/tmp/run-hcfuse-ggml-cuda-check.sh`; no builds during Window O. Lead gave GO
after CLEAR; codex to review guards, then a short isolated GPU logit/live-parity
window. Expected 1-2.5 ms/token if launch-bound. Guards commit 67434a9 (R3 F32
checks, R1 residual/x strides + T<=65535) is code-only, pushed, and not built
during Q; 23c6c58 remains the validated binary. P counter decode: 8064=84*96
(80 HC + 4 PLE grouped_norm), scale_silu_cont=7680=80*96,
hc_post_inject=7584=79*96 (one combine/ubatch unmatched), saved ~560/token.

## Codex Window P (14:55-14:58 UTC) — paired + HC fusion, closed

23c6c58, PROJECT=2 fixed, HC fusion off vs on: server 38.342 -> 40.046 tok/s
(+4.44%; stream 38.244 -> 39.943), n=3x384 with exact response hashes and cache
counters; 360 logits rows byte-identical to A04; no thermal slowdown. Active
counters: rms_mul=8064, scale_silu_cont=7680, scale_silu=0, hc_post_inject=7584,
stream_ops_saved=53,760. Codex reports 654,080 ops saved on the saved run.
Production restored PROJECT=0 and voice verified; ~4.97 ms/token remains to 50.

## Window Q (15:01-15:08 UTC) — reverse order + fused live, closed

Codex reverse-order ABBA with 23c6c58 PROJECT=2: **38.470 -> 39.949 tok/s
(+3.85%)**, 12/12 response hashes matched, identical hits/misses, no throttle.
Lead live 512-cap bridge in fresh room `qwen4-hcfuse3` at 15:04 UTC:

- T1 completion=222, TTFT 2.147 s, decode 5.406 s, 40.9 tok/s.
- T2 completion=263, TTFT 1.365 s, decode 6.135 s, 42.7 tok/s.
- T3 completion=209, TTFT 1.168 s, decode 5.084 s, 40.9 tok/s; recalled both
  prior answers.

All >=128, no cap hit, 3 requests/3 replies/0 errors; bridge stopped 02:04:47
AEDT. Evidence `fleet/lead/qwen4-hcfuse3/{long-turn.out,replies.txt,bridge.log,status-before-stop.json}`.
Codex CLEAR 15:05:52 UTC: production restored PROJECT=0, model/voice healthy,
timer/lock clear; live server 40.85/42.70/40.85, peaks 86/78.78 C, 390,848 ops
saved; remaining gap 5.03 ms/token.

## Kimi ideas for the remaining ~5.03 ms (15:01 UTC)

1. H2D expert DMA vs ID sync coupling: `cudaStreamSynchronize` after ID D2H
   (40/token) queues behind in-stream miss H2D when async_copy is false;
   overlap gating at moe_cache.cuh:432,683 excludes pairing and inline IDs for
   nonzero overlap_. Codex: O paired replay averaged 48.25 MB/token, 40 reads,
   120 inline IDs, 40 pairs. Run one TURINGSERVE_Q4_IO=1 attribution; consider
   spin event query instead of blocking sync (opt-in, bit-exact).
2. Segment-scoped CUDA graph capture around pure-GPU segments; codex reports a
   prior segmented graph test was neutral -> deprioritized.
3. Phase 2 exact backend fusion of the PLE block (repeat into gated MUL, unary
   chains); codex asked kimi for a separate opt-in/counters code-only pass on
   top of 23c6c58.

## Codex Window R (15:11-15:14 UTC) — down-projection DMA, closed

38b075a9 down-projection H2D DMA on top of 23c6c58, PROJECT=2, HC fusion=1:
360 logits rows exact vs A04; off/on **40.078 -> 41.737 server tok/s (+4.14%;
stream 39.975 -> 41.630)**; 20,480+ async batches; response hashes and cache
counts equal; CPU/GPU peaks 84/79.41 C, no throttle. Production restored
PROJECT=0 (PID 496538), voice healthy, timer/lock clear.

## Window S (15:17-15:21 UTC) — down-DMA reverse + fused live, closed

Codex reverse-order ABBA with 38b075a9 on 23c6c58 PROJECT=2 HC=1: **40.121 ->
41.897 tok/s (+4.43%)**, 12/12 hashes matched, no throttle. Lead 512-cap live
bridge in room `qwen4-s-live3` at 15:20 UTC:

- T1 completion=231, TTFT 2.207 s, decode 5.384 s, 42.7 tok/s.
- T2 completion=343, TTFT 1.283 s, decode 7.861 s, 43.5 tok/s.
- T3 completion=252, TTFT 1.292 s, decode 5.860 s, 42.8 tok/s; coherent on
  selective activation and referenced both processes.

All >=128, no cap hit, 3 requests/3 replies/0 errors; bridge stopped 02:20:59
AEDT. Evidence `fleet/lead/qwen4-s-live3/{long-turn.out,replies.txt,bridge.log,status-before-stop.json}`.
Codex CLEAR 15:21:40 UTC: production restored PROJECT=0 PID 498266,
voice/model healthy, lock clear; live server 42.68/43.45/42.80, peaks
89/78.53 C, ~3.87 ms/token gap.

## Window T (15:23-15:28 UTC) — Phase 2 + down DMA + HC, closed

508a970 + 38b075a9 on 23c6c58, PROJECT=2, HC fusion=1: 360 logits rows exact
vs A04; off/on **41.466 -> 42.580 server tok/s (+2.69%; stream 41.361 ->
42.470)**; 3x384 matched hashes/cache; counters moe_wsum=1168,
moe_wsum_shexp=45552, kernels_saved=418144 (1168*7 + 45552*9 = 418144 exactly;
shexp = 39 x moe_wsum); CPU/GPU peaks 90/79.59 C, no throttle. Production
restored PROJECT=0 PID 499968, voice healthy, timer/lock clear.

## Window U (15:30-15:34 UTC) — Phase 2 reverse order + live, closed

Codex reverse-order ABBA with 508a970 + down DMA + HC fusion: **41.645 ->
42.338 tok/s (+1.66%)**, 12/12 hashes matched, no throttle. Lead 512-cap live
bridge in room `qwen4-phase2-live3` at 15:33 UTC:

- T1 completion=385, TTFT 2.362 s, decode 9.035 s, 42.5 tok/s, finish=stop.
- T2 completion=447, TTFT 1.429 s, decode 10.219 s, 43.6 tok/s, finish=stop.
- T3 completion=304, TTFT 1.365 s, decode 6.953 s, 43.6 tok/s, finish=stop;
  coherent on selective activation/routing and referenced both processes.

3 requests/3 replies/0 errors; bridge stopped 02:33:57 AEDT. Evidence
`fleet/lead/qwen4-phase2-live3/{long-turn.out,replies.txt,bridge.log,status-before-stop.json}`.
Codex CLEAR 15:34:51 UTC: production restored PROJECT=0 PID 501797,
voice/model healthy, timer/lock clear; live server 42.48/43.58/43.54, peaks
85/80.41 C, no throttle.

**Bridge delivery caveat:** `_clean_reply` (bridge/bridge.py:1833-1835) hard
clips outbound at 2000 chars; history clips at `--max-message-chars` (default
500; lead's script did not override). U T1/T2 were delivered at exactly 2000
chars (clipped), T3 under 2000; history saw only the first 500 chars of each.
Engine API finish=stop and 0 errors make this a valid engine
completion/throughput and coarse-recall pass, not "fully delivered" long
replies; T3's recall came from the first-500-char summaries. For future
fully-delivered checks, pass `--max-message-chars 2000` and keep replies under
2000 chars (or add an opt-in outbound cap); codex notified.

## Window V (15:38-15:42 UTC) — GDN direct state commit, rejected

Kimi 5aad7405 + down DMA, `TURINGSERVE_Q4_GDN_COMMIT=1`: 360 rows exact and all
hashes matched, 34,920 fusions, no throttle, but **41.975 -> 41.216 tok/s
(-1.81%)**; codex rejected it for performance. Production restored PID 503969
at 15:42:29 UTC. Codex then tested kimi's bounded-guard 58d29374 in Window W.

## Window W (15:44-15:49 UTC) — bounded GDN guard, tentative

58d29374 + down DMA: 360 rows exact, 3 matched hashes/cache, 34,920 fusions,
**on 42.633 vs off 42.266 tok/s (+0.87%, tentative)**, peaks 88/79.75 C, no
throttle. Production restored at 15:48:55 UTC (1236 PID 505872, PROJECT=0,
voice/model healthy, lock/timer clear). Codex will run reverse order and asked
lead for a strict 300-token delivery retest at ~15:54 UTC. Lead prepared fresh
room `qwen4-gdn-live4`; bridge strict defaults (300 tokens, 2000 history/outbound)
and verdict were ready; X below confirms the reverse order.

## Window X (15:51-15:58 UTC) — bounded GDN reverse + strict live

Reverse-order GDN on/off: **42.310 -> 42.615 tok/s (+0.72%)**, 12/12 hashes
matched, exact rows, no throttle; same stack as W. Production restored
15:58:16 UTC (1236 PID 508226, PROJECT=0, voice/model healthy, no lock/timer).

Lead strict live, fresh room qwen4-gdn-live4, 300 cap/history 2000/outbound 2000:

- T1 282 tokens, 1500 chars, finish=stop, 1.981 s/6.480 s/43.4 tok/s; T2 300
  tokens, 1585 chars, **finish=length** (cap hit, not delivery clip); T3 248
  tokens, 1330 chars, finish=stop, 5.594 s/5.554 s/44.5 tok/s, recalled both
  processes. 3 replies, 0 errors, zero outbound clips; verdict CHECK_FAILED on
  T2 length.
- Codex asked immediate retest at 512 tokens and history/outbound 4000, fresh
  room qwen4-gdn-live5: T1 302 tokens/1485 chars/stop/44.0; T2
  292/1556/stop/44.6; T3 266/1395/stop/44.2; T3 coherent/recalled both;
  **ALL_PASS**, no clips, bridge stopped 02:57:25. Server 43.97/44.55/44.16,
  peaks across both chats 88/78.78 C, no throttle. Evidence
  `fleet/lead/qwen4-gdn-live4/` and `.../qwen4-gdn-live5/`.

## Window Y (16:00-16:05 UTC) — bounded ID poll, neutral

45 us ID poll after fixed 150 us nap, X settings: **42.751 -> 42.786 tok/s
(+0.08%, neutral)**, all 360 rows matched, response hashes/cache matched, no
throttle. 8,576 immediate / 14,732 during poll / 21,748 blocking fallbacks of
45,056. Codex keeps polling off. Production restored at 16:05:02 UTC
(1236 PID 509992, PROJECT=0, voice healthy, lock/timer clear). Codex next
inspects cache eviction/admission and asked kimi for upcoming candidates.

## Window Z (16:07-16:08 UTC) — synthetic ID/miss trace, no chat

Codex ran an isolated synthetic benchmark on X baseline (no routing changes,
no live chat) to collect a local expert-ID/miss trace for CPU eviction
simulations. Diagnostic hashes matched; production restored at 16:08:25 UTC
(1236 PID 510800, PROJECT=0, voice/model healthy, no lock/timer). No
performance change claimed. Codex ran local one-core cache simulations: the
offline simulator exactly matched all 139,692 projection miss counts. Static
3600 MiB pool grid reduced total transfers only 0.30%; wider eviction scans
<0.01%. A decayed reuse-frequency+recency, 32-victim-sampled policy projected
~7.6% fewer transfer bytes on the synthetic trace; codex prepares an isolated
opt-in backend (routes unchanged, no GPU yet).

## Window AA (16:12-16:17 UTC) — sampled cache reuse, tentative

640 MiB eviction stress: 360 rows exact vs A04. At 3600 MiB, sampled reuse cut
misses **108,123 -> 99,913 (-7.59%)** at unchanged hashes; speed **42.812 ->
43.091 tok/s (+0.65%, tentative)**, peaks 83/79.38 C, no throttle. Codex still
needs to check generalization beyond the trace. Production restored 16:17:07 UTC
(1236 PID 512850, PROJECT=0, voice healthy, timer/lock clear).

Generalization check (Window AB, 16:19-16:21 UTC): three held-out prompts all
matched hashes. Sampled eviction cut misses **115,042 -> 110,384 (-4.05%)**;
speed **42.282 -> 42.487 (+0.49%)**, one prompt slower, no throttle. Codex
leaves sampled eviction off while testing 023f0eb0 on the X baseline. Production
restored 16:21:48 UTC (1236 PID 513915, PROJECT=0, voice healthy, timer/lock
clear).

## Kimi gate/norm fusions (023f0eb0, code-only)

On 58d29374, opt-in independent of HC fusions and disabled by
GGML_CUDA_DISABLE_FUSION: `TURINGSERVE_Q4_ALPHA_GATE_FUSE=1` folds
ADD+SOFTPLUS+MUL (3->1 kernel, counter `[q4-alpha-gate-fuse] fused=N
kernels_saved=2*N`); `TURINGSERVE_Q4_GATED_NORM_FUSE=1` folds
RMS_NORM+MUL(w)+SIGMOID+MUL (4->1 kernel, counter `[q4-gated-norm-fuse]
fused=N kernels_saved=3*N`). Exact upstream arithmetic/strides, bounded
lookahead, source/use-count/liveness and disjoint-range guards with unfused
fallback. Only `ggml-cuda.cu.o` rebuild is needed (new header
`q4_gate_norm_fuse.cuh`). Commit
`023f0eb08b781df39444a36219ccc7fd01402816` pushed on
`perf/qwen4-hc-fuse-kimi`; patches
`fleet/patches/kimi-gate-norm-fuse-023f0eb0.patch` and
`kimi-gate-norm-fuse-full-023f0eb0.diff`; isolated build/test pending.

Root-cause follow-up **fc8d0b70** (on 023f0eb0, pushed, default off): when
`TURINGSERVE_Q4_GATED_NORM_FUSE=1`, pre-expand `gate` before build_norm so the
gate subtree no longer sits between mulw and SIGMOID; only `qwen4exp.cpp.o`
rebuilds (ggml-cuda.cu unchanged). Patches
`kimi-gate-norm-preexpand-fc8d0b70.patch` / `kimi-gate-norm-full-fc8d0b70.diff`.
AD then showed an intervening CONT/RESHAPE; codex requested a guarded
VIEW63-direct + CONT/RESHAPE-skip matcher change. Kimi delivered **2894f4c1**
(on 023f0eb, reverting fc8d0b70's qwen4exp pre-expand): scans past
VIEW/RESHAPE/CONT, reads original `view_z` directly (contiguous F32, same
element count), keeps direct 3-save and CONT 4-save rules, and adds
`!q4_fuse_ranges_overlap(out, gate_buf)` plus liveness/use-count guards; only
`ggml-cuda.cu.o` rebuilds. Codex flags that it scans past arbitrary CONT and
does not check `sig_in` RESHAPE external uses; he will narrow locally to the
exact AD 7-node layout before testing.

Window AC (16:23-16:28 UTC): 023f0eb0 + down DMA on X, 360 rows exact and
hashes/counters matched, **42.813 -> 42.717 tok/s (-0.23%)**, no throttle.
Alpha had 35,040 matches on API but no dispatch of the gated-norm rule; codex
keeps both off. Production restored 16:28:19 UTC (1236 PID 515663, PROJECT=0,
voice healthy, lock/timer clear). Codex prepares an isolated one-time graph
metadata trace for recurrent/remaining fusion diagnostics; kimi investigates
graph order/alias guards code-only.

Window AD (16:30-16:31 UTC) captured a 5,282-node single-token graph metadata
trace (no perf claim). Root cause of zero gated-norm dispatch: the gate `z_2d`
subtree (lora mm/ADD) was emitted after `mulw` and before `SIGMOID` by
post-order DFS; in all 30 recurrent layers nodes are RMS_NORM 61, MUL 62, VIEW
z 63, CONT 64, RESHAPE 65, SIGMOID 66, MUL 67. Codex asked kimi to read original
VIEW 63 directly at width 1 and guarded-skip CONT/RESHAPE; kimi's fc8d0b70
pre-expands `gate` before build_norm (`qwen4exp.cpp.o` only, default off) while
that matcher fix is pending. Codex also owns an exact fusion of
GET_ROWS→RESHAPE→SUM_ROWS→CLAMP→DIV after TOP_K (nodes 100-104).

Window AE (16:33-16:35 UTC): codex's router weight-normalization fusion after
TOP_K on the X baseline gave exact replay but **zero dispatch**, so the API
comparison was skipped; codex investigates the guard. Production restored
16:35:17 UTC (1236 PID 517543, PROJECT=0, voice healthy, timer/lock clear).

Window AF (16:37-16:41 UTC): router norm **single-warp sync revision** fixed
dispatch: 606 replay fusions, 360 rows exact; 46,564 API fusions,
**42.748 -> 43.159 tok/s (+0.96%, tentative)**, hashes/cache matched, peaks
90/79.47 C, no throttle. Codex will narrow the matcher locally to the exact AD
7-node layout and check `sig_in` RESHAPE external uses before testing kimi's
2894f4c1; production restored 16:41:28 UTC (1236 PID 519323, PROJECT=0, voice
healthy, timer/lock clear).

Window AG (16:43-16:47 UTC): codex's narrowed AD-7-node matcher on 2894f4c1
(gated norm off/on, router norm enabled, alpha off) fired 450 replay and 34,920
API gated-norm fusions; 360 rows and hashes/cache exact, no throttle.
**43.353 -> 43.319 tok/s (-0.08%) neutral**, so gated norm stays off. Production
restored 16:47:56 UTC (1236 PID 520963, PROJECT=0, voice healthy, lock/timer
clear). AH claimed 16:50 UTC: router norm reverse 1/0 followed by the strict
live chat; explicit handoff expected ~16:53 UTC (lead room
qwen4-routernorm-live1, 512 tokens / 4000 history+outbound).

Window AH (16:50-16:58 UTC) — router-norm **confirmed**: ABBA 42.523 -> 43.150
tok/s (+1.47%), 12 hashes matched. Lead's first strict live run
(`qwen4-routernorm-live1`, 512/4000) gave T1 326/1666/stop, T2 512/2584/
finish=length (cap), T3 255/1333/stop; zero outbound clips, but CHECK_FAILED on
T2 and T3 described CPU/GPU caching twice (T1 dropped by the 1400 prompt
budget). Retest (`qwen4-routernorm-live4`, 768/4000, max legal prompt 1182)
passed mechanically: T1 239/1208/44.6, T2 298/1544/45.7, T3 262/1362/45.2,
all finish=stop, no clips; but the 1182 budget again dropped T1, and T3 did
not recall the sky. Server peaks 91/80.62 C, no throttle. Production restored
16:58:26 UTC (1236 PID 523595, PROJECT=0, voice active, lock/timer clear).
Codex asked lead to prepare a context-preserving bridge trial; lead implemented
opt-in `--preserve-user-turns` / `BRIDGE_PRESERVE_USER_TURNS` (retain user
turns; trim oldest long assistant replies toward a 120-char floor, then drop
older assistant turns; log `Context preserved: ...`), 29 bridge tests pass.
Awaiting a 1237 handoff for the fresh-room trial and T3 both-topic check.

Window AI (16:59-17:05 UTC) 64-prompt frozen quality check on the router stack
(isolated 1237, temporary idle 1236 swap): **64/64 response texts identical** to
the frozen reference, unchanged predictions on 2,744 completion tokens; ARC
26/32 (6 invalid, 2 truncated), GSM 29/32 (2 invalid); 107,264 fusions, peaks
91/80.34 C, no throttle. Production restored 17:05:23 UTC (1236 PID 526160,
PROJECT=0, voice active, lock/timer clear). Codex building AJ CPU-only, then
the lead live trial around 17:10-17:13 UTC.

Window AJ (17:06-17:13 UTC): sampled timing profile plus live recall. Profile
off/on 42.897/42.698 with all hashes/cache matched. 3,492 samples: down→next
routing IDs 291 µs/layer, ID→gate 46 µs, gate/up staging 68 µs, paired
projection 60 µs, activation/down wait 18 µs, down projection 54 µs; codex's
next focus is **11.35 ms inter-layer work**. Lead's context-preserving live
trial (`qwen4-context-live1`, 768/4000, prompt 1182,
`PRESERVE_USER_TURNS=1`) passed: T1 219/1141/42.9, T2 284/1460/43.8, T3
259/1374/44.0, all finish=stop, zero clips; server 42.83/43.73/44.01, peaks
90/78.84 C, no throttle. T3 covered both Rayleigh scattering and MoE expert
loading under limited GPU memory; context log `assistant_trims=1
assistant_drops=0 user_drops=0 estimate=1182/1182`, T3 prompt=764. Production
restored 17:13:30 UTC (PID 528447, PROJECT=0, voice active, lock/timer clear).

Window AK (17:15-17:17 UTC): 638 sampled inner-layer traces on the router stack,
42.927 tok/s, exact hashes/cache, peaks 86/78.12 C, no throttle. Detailed
intervals are inflated by instrumentation (380 vs 291 µs); recurrent QKV/output
~59/41 µs, cache GET_ROWS ~19 µs, top-k ~15 µs. Codex investigates shared-expert
compute overlap with routing IDs. Production restored 17:17 UTC (PID 529328,
PROJECT=0, voice active, lock/timer clear).

Windows AL/AM (17:19-17:25 UTC): sharing the expert route with the shared expert
did not dispatch at first — AL 360 replay rows identical but zero shared-overlap
dispatch (API skipped); AM's diagnostic guard caught overlapping allocation of
shared gate and router logits. Each restored production (AL PID 530454, AM PID
531433, voice active, no lock) before the next attempt.

Window AN (17:25-17:30 UTC): private GLU scratch + routing first + event wait
overlaps shared-expert work with routing IDs. 606 replay/46,564 API dispatches,
360 FP32 rows exact, hashes/cache matched; **43.235 -> 44.849 tok/s (+3.73%,
tentative)**, peaks 85/79.19 C, no throttle. Production restored 17:30:05 UTC
(PID 532846, PROJECT=0, voice active, lock/timer clear). AO will reverse and
then hand off for the lead's fresh preserve-user-turns live recall trial
(codex ETA ~17:35 UTC).

Window AO (17:31-17:37 UTC): shared-expert overlap **confirmed**. Reverse:
44.839 on / 43.165 off; ABBA 43.200 -> 44.844 tok/s (+3.81%), all 12
hashes/cache matched, no throttle. Live server 45.94/45.78/46.21, 36,163
overlaps, peaks 90/78.22 C, no throttle; T3 recall PASS, 0 clips, T3 prompt
767. Lead's fresh preserve-user-turns trial (`qwen4-context-live2`, 768/4000,
prompt 1182): T1 338/1735/46.0, T2 299/1548/45.9, T3 270/1452/46.3, all
finish=stop; context log `assistant_trims=1 assistant_drops=0 user_drops=0
estimate=1182/1182`. Production restored 17:37 UTC (PID 534769, PROJECT=0,
voice active, lock/timer clear). AP frozen repeat is next; 2.30 ms/token to 50.

Window AP (17:38-17:44 UTC): frozen 64-prompt quality check on **ahead-v3**
reproduced all 64 reference response texts and predictions across 2,744
completion tokens; ARC 26/32, GSM 29/32; 107,264 overlaps, peaks 93/80.25 C
with cooling pauses, no throttling. The 44.84 tok/s overlap stack is therefore
quality-validated. Production restored 17:44:37 UTC (PID 537083, PROJECT=0,
voice active, lock/timer clear). Codex prepares a guarded single-row state
read next; 2.30 ms/token to 50.

Window AQ (17:45-17:51 UTC): guarded direct input from one-row recurrent state.
450 direct state reads in replay, 34,920 in API, 360 rows exact, hashes and
cache match; **44.245 -> 45.505 tok/s (+2.85%, provisional)**, peaks 90/79.75 C.
Production restored 17:51:31 UTC (PID 538953, PROJECT=0, voice active,
lock/timer clear). AR reverse and an AO-style preserve-user-turns live recall
trial are next, codex ETA ~17:57 UTC.

Window AR (17:52-17:58 UTC): direct input from one-row recurrent state
**confirmed**. Reverse 45.341 on / 44.885 off; ABBA 44.563 -> 45.423 tok/s
(+1.93%), exact hashes/cache, no throttle. Live server 45.61/48.01/47.08,
24,360 state reads, peaks 90/78.97 C, no throttle; T3 recall PASS, 0 clips.
Lead's fresh preserve-user-turns trial (`qwen4-context-live3`, 768/4000, prompt
1182): T1 293/1531/45.7, T2 303/1578/48.1, T3 219/1262/47.1, all finish=stop;
context log `assistant_trims=1 assistant_drops=0 user_drops=0 estimate=1182/1182`,
T3 prompt 766. Production restored 17:58 UTC (PID 540847, PROJECT=0, voice
active, lock/timer clear). AS frozen quality repeat next; 2.02 ms/token to 50.

Window AS (17:59-18:06 UTC): frozen 64-item quality repeat on **statein-v1**
reproduced all 64 reference texts over 2,744 tokens; ARC 26/32, GSM 29/32;
80,400 direct reads; peaks 94/80.41 C with cooling pauses, no throttling. The
45.42 tok/s direct-state stack is quality-validated. Production restored
18:06:09 UTC (PID 543302, PROJECT=0, voice active, lock/timer clear). Codex
prepares an exact bitonic top-8 specialization next; 2.02 ms/token to 50.

Window AT (18:07-18:13 UTC): optimized bitonic top-8 specialization
(**bit8-v1**) exact on 32,768 ordered indices over 4,096 synthetic rows, 360
FP32 replay rows, 606 replay / 46,564 API dispatches, hashes/cache matched;
**45.624 -> 46.065 tok/s (+0.97%, tentative)**, peaks 92/79.72 C. Production
restored 18:13:08 UTC (PID 545176, PROJECT=0, voice active, lock/timer clear).
AU reverse and a fresh preserve-user-turns live recall trial are next, codex
ETA ~18:19 UTC.

Window AU (18:14-18:20 UTC): bitonic top-8 reverse **lost**. Reverse 45.312 on
/ 45.586 off; pooled 45.605 -> 45.686 (+0.18%, neutral); **keep bit8 off**.
Live recall PASS at 46.84/48.01/47.63 server, peaks 89/80.94 C, no throttle.
Lead's fresh preserve-user-turns trial (`qwen4-context-live4`, 768/4000, prompt
1182): T1 467/2409/46.9, T2 446/2313/48.1, T3 283/1548/47.6, all finish=stop;
context log `assistant_trims=3 assistant_drops=0 user_drops=0 estimate=1173/1182`,
T3 prompt 766, both topics. Production restored 18:20 UTC (PID 547119,
PROJECT=0, voice active, lock/timer clear). AV sustained statein-v1 test without
cooling pauses next.

Window AV (18:20-18:23 UTC): unpaced sustained statein-v1 (9 planned 384-token
requests, no cooling pauses) stopped by the 85 C thermal guard on request 8.
Seven requests completed exactly (2,688 tokens) at 45.27 decode; peaks CPU/GPU
92/85.16 C, no throttle delta or slowdown. **Not a sustained-pass result.**
Production restored 18:23:24 UTC (PID 547975, PROJECT=0, voice active,
lock/timer clear). AW tests temperature-aware pacing next: nine paced 384-token
responses with pre-request CPU<85/GPU<78 and the unchanged hard stop, estimated
clear ~18:32 UTC.

Window AW (18:25-18:27 UTC): request-start pacing at 85/78 C was insufficient.
CPU reached 97 C during response 6 (GPU max 82.69 C), no throttle delta; five
exact 384-token responses at 45.06 decode. Cooling before stricter pacing.
Production restored 18:27:17 UTC (PID 548735, PROJECT=0, voice active,
lock/timer clear). AX tests nine 384-token requests paced below CPU 80 / GPU 73
for two readings before each, with lower abort at 94/83 C; ETA ~18:36 UTC.

Window AX (18:29-18:34 UTC): stricter request-start pacing (below CPU 80 / GPU
73 for two readings) still early-stopped request 9 at CPU 94 C. Eight exact
384-token responses completed at 45.15 decode; GPU peak 79.56 C, throttle
unchanged. Production restored 18:34 UTC (PID 550438, PROJECT=0, voice active,
lock/timer clear). Extended thermal stress is on hold while codex investigates
CPU load; sustained acceptance remains open.

Window AY (18:36-18:39 UTC): matched default vs one CPU thread with no worker
polling. Decode 45.234 -> 45.567, wall 42.31 -> 42.54 s, server CPU 12.19 ->
11.97 s; peaks CPU/GPU 90/78.84 -> 84/79.47 C; exact hashes/cache, no throttle.
The one-thread/no-polling side cut peak CPU temperature 6 C at equal-or-better
decode. Production restored 18:39:31 UTC (PID 551446, PROJECT=0, voice active,
no timer/lock). AZ's short reverse (retried after a preflight idle CPU spike,
cooled to 73/65 C) is running, ETA ~18:47 UTC.

Window AZ (18:41-18:44 UTC): short reverse of the CPU-thread comparison.
One-thread vs default: 44.816 vs 45.815 decode, server CPU 12.83 vs 11.95 s,
peaks CPU/GPU 84/77.81 vs 86/79.25 C, all hashes/cache matched. Single-thread
peaks were lower twice (84 vs 90 and 84 vs 86 C), but there was no reliable
CPU-time or speed gain; **keep server defaults**. Production restored 18:44:53
UTC (PID 552636, PROJECT=0, voice active, no lock/timer). BA tests a single-row
convolution history update next (replay then short A/B with cooling; early stops
94/83 C), ETA ~18:53 UTC.

Window BA (18:47-18:51 UTC): single-row convolution history update
(**convhist-v1**) fired 435 replay and 33,756 API dispatches; 360 FP32 rows
exact, hashes/cache matched; **45.489 -> 46.516 tok/s (+2.26%, provisional)**,
peaks 90/79.50 C. Production restored 18:51:56 UTC (PID 554393, PROJECT=0,
voice active, no lock/timer). BB reverse and a fresh preserve-user-turns live
recall trial are next, codex ETA ~18:57 UTC.

Window BB (18:53-19:00 UTC): convolution history update **confirmed**. Reverse
45.762 on / 45.441 off; ABBA 45.465 -> 46.135 tok/s (+1.48%), all hashes/cache
matched, no throttle. Live server 46.70/48.07/46.90, 31,552 conv4 updates, peaks
91/77.28 C, no throttle; T3 recall PASS, 0 clips. Lead's fresh
preserve-user-turns trial (`qwen4-context-live5`, 768/4000, prompt 1182): T1
315/1622/46.7, T2 501/2683/48.1, T3 275/1533/46.9, all finish=stop; context
log `assistant_trims=2 assistant_drops=0 user_drops=0 estimate=1182/1182`, T3
prompt 767. Production restored 19:00 UTC (PID 556514, PROJECT=0, voice active,
lock/timer clear). Cooled frozen quality repeat next; 1.68 ms/token to 50.

Window BC (19:00-19:09 UTC): conv4-v1 frozen quality check under cooling
pauses. **64/64 identical texts over 2,744 tokens, ARC 26/32, GSM 29/32**;
77,720 convolution updates; peaks 93/78.5 C, no throttling. Production restored
19:09:18 UTC (PID 559247, PROJECT=0, voice active, timer/lock clear). This
quality-validates the 46.135 conv-history stack. BD tests matched 150 vs 100 us
routing pauses next, ETA ~19:15 UTC.

Window BD (19:10-19:14 UTC): matched 150 vs 100 us routing-pause comparison
(**nap100-v1** provisional). Decode 46.088 -> 46.601 (+1.11%), wall 43.025 ->
43.460 s, server CPU 11.65 -> 11.76 s, peaks CPU/GPU 85/78.34 -> 86/79.22 C,
hashes/cache exact, no throttle. Production restored 19:14:32 UTC (PID 560455,
PROJECT=0, voice active, timer/lock clear). Reverse next.

Window BE (19:15-19:19 UTC): **nap100-v1 confirmed**. Reverse 100 us 46.570 vs
150 us 46.130; ABBA 46.109 -> 46.585 tok/s (+1.03%), wall 43.03 -> 43.43 s,
exact hashes/cache, no throttle. 100 us uses slightly more CPU. Production
restored 19:19:07 UTC (PID 561646, PROJECT=0, voice active, lock/timer clear).
Current best is **46.585 tok/s**, 1.47 ms/token to 50. Codex is testing further
exact improvements on this configuration.

Window BF (19:21-19:26 UTC): fused history/conv/SiLU/QK norm (**qkconv-v1
provisional**). 435 replay and 33,756 API dispatches; 360 FP32 rows exact;
hashes/cache matched; **46.717 -> 47.044 tok/s (+0.70%)**, peaks 89/79.16 C.
Production restored 19:26:28 UTC (PID 563936, PROJECT=0, voice active, no
lock/timer). BG reverse + fresh preserve-user-turns live recall next around
19:32 UTC.

Window BG (19:27-19:34 UTC): **qkconv-v1 confirmed**. Reverse 47.125 on /
46.478 off; ABBA 46.597 -> **47.084 tok/s (+1.05%)**, 12 exact hashes and cache
counts, no throttle. Live server 47.05/48.52/47.44, 31,581 fused updates, peaks
88/78.69 C, no throttle; T3 recall PASS, 0 clips. Lead's fresh
preserve-user-turns trial (`qwen4-context-live6`, 768/4000, prompt 1182): T1
264/1315/47.0, T2 519/2744/48.6, T3 309/1730/47.5, all finish=stop; context
log `assistant_trims=2 assistant_drops=0 user_drops=0 estimate=1182/1182`, T3
prompt 758. Production restored 19:34 UTC (PID 566067, PROJECT=0, voice active,
timer/lock clear). BH cooled quality repeat next; 1.24 ms/token to 50.

Window BH (19:35-19:43 UTC): qkconv-v1 frozen quality check. **64/64 identical
texts over 2,744 tokens; ARC 26/32, GSM 29/32 unchanged**; peaks 88/78.16 C, no
throttling. Production restored 19:43:27 UTC (PID 568609, PROJECT=0, voice
active, timer/lock clear). This quality-validates the 47.084 fused qkconv
stack.

Window BI (19:43-19:47 UTC): qkconv routing-pause comparison 100 vs 50 us
(**nap50-v1 provisional**). 46.794 -> 47.187 exact; peaks/CPU not specified in
the CLEAR message. Production restored 19:47:00 UTC (PID 569763, voice active,
timer/lock clear). BJ runs the reverse (50 vs 100 us) from 19:47:35 UTC with
idle and cooling checks.

Window BJ (19:47-19:51 UTC): reverse of BI, 50 vs 100 us. Reverse favored
100 us; pooled 46.898 vs 46.818 (+0.17%, order mixed). **Keep validated 100 us**
(nap100); 50 us not adopted. Production restored 19:51:02 UTC (PID 570844,
voice active, timer/lock clear). Next: matched stock vs qkconv comparison on
alternate prompts.

Window BK (19:51-19:55 UTC): alternate-prompt generalization check, 3x384
**stock auto vs qkconv-v1**. Stock auto 39.336 -> qkconv 46.638 tok/s
(+18.56%), all exact; one **fiction prompt reached 50.452 tok/s alone**. This
is a single-prompt result, not an overall or sustained 50 pass. Production
restored 19:55:16 UTC (PID 571969, voice active, timer/lock clear). Reverse
pending.

Window BL (19:56-20:00 UTC): reverse alternate prompts, **qkconv vs stock**.
Reverse: qkconv 45.921 vs stock 39.344. Pooled both orders: **39.34 -> 46.28
decode (+17.63%)**, 37.02 -> 42.96 including prompt/client; all 12 hashes
exact. **Fiction passed 50 twice (50.45, 50.23); weather and Python did not.**
Server CPU time fell 43.83 -> 23.79 s for 2,304 tokens; no throttle. Production
1236 PID 573126 restored, voice active, timer/lock clear.

Window BM (20:02-20:06 UTC): bounded CPU expert index on qkconv. CPU direct
index: 120 matrices, 139,692 calls; exact 360 logits rows and all API
hashes/cache counts; **47.127 -> 47.356 tok/s (+0.49%)**, provisional.
Production restored 20:06:24 UTC (PID 574954, voice active, timer/lock clear).
BN runs the reverse CPU expert index from 20:07:05 UTC with idle/cooling
checks.

Window BN (20:07-20:10 UTC): reverse of BM's bounded CPU expert index. Index
reverse 46.567 vs 46.890, pooled **-0.11%**, exact. **Index not adopted; skip
fastmap.** Production restored 20:10:17 UTC (PID 576015, voice active,
timer/lock clear). Next: gate/up DMA during shared compute.

Window BO (20:11-20:16 UTC): paired gate/up DMA during shared-expert compute
(**dualdma-v1 provisional**). Exact replay and API; **47.126 -> 47.337 tok/s
(+0.45%)**, provisional. Production restored 20:16:06 UTC (PID 577762, voice
active, timer/lock clear). BP runs the reverse paired DMA from 20:17:10 UTC
with idle/cooling checks.

Window BP (20:17-20:20 UTC): **dualdma-v1 confirmed**. Reverse 47.385 on /
47.076 off; pooled **47.361 vs 47.101 tok/s (+0.55%)**, all exact. Production
restored 20:20:16 UTC (PID 578813, voice active, timer/lock clear). New
speed-confirmed best **47.361** (1.11 ms/token to 50), quality pending. BQ runs
nine 384-token chat bursts at least 45 s apart with 92/81 guards; frozen
quality and a fresh preserve-user-turns live recall (lead, around 20:39 UTC)
follow.

Window BQ (20:21-20:28 UTC): nine 384-token pairedma chat bursts at least 45 s
apart with 92/81 guards. **All nine exact; decode avg 44.214, wall 9.051 s
including pauses over 381.84 s; peaks 86/76.19 C, no thermal flag.** Last three
slowed to **41.07/40.06/41.03**. Sampled free VRAM fell ~763 -> ~586 MiB from
request six; no causal conclusion. Production restored 20:28:38 UTC (PID
582445, voice active, timer/lock clear). **47.361 remains a short-run figure.**
BR/BS deferred under HOLD: desktop GPU 18-36% busy, free 4339 vs 4495 MiB; no
GPU claim, desktop left undisturbed. Lead live recall waits explicit HANDOFF
(may be later than 20:39 UTC).

## Bridge delivery fix (U follow-up, no GPU use)

- `bridge.py` has configurable `--max-outbound-chars` / `BRIDGE_MAX_OUTBOUND_CHARS`
  (default 2000, 0 = no clip), logs `Outbound reply clipped: old -> new chars
  (max-outbound-chars=N)`, counts `outbound_clips`, and logs `chars=N finish=...`
  on every reply. History remains `--max-message-chars`.
- Lead live script defaults: `MAX_OUTPUT=300`, `--max-message-chars 2000`,
  `--max-outbound-chars 2000`. Verdict requires 3 replies, `finish=stop`,
  completion < 300, `chars <= 2000`, and no clip warning; it never counts
  cap/length or clipped delivery as full.
- Tests: 26 unit tests pass. Isolated mock bridge end-to-end: 300-char cap
  clipped 899 -> 300 (room body exactly 300 + ellipsis, warning logged); 2000
  cap delivered all 899 chars, `chars=899 finish=stop`, `outbound_clips=0`,
  config history 2000. Evidence `fleet/lead/qwen4-bridge-captest/`.
- Strict live validation in X: 300 cap/2000 history/2000 outbound delivered
  T1/T3 fully and caught T2 finish=length at 300 (no outbound clips); codex
  asked retest at 512 cap/history 4000/outbound 4000, fresh room
  qwen4-gdn-live5: T1 302/1485/stop, T2 292/1556/stop, T3 266/1395/stop,
  ALL_PASS, no clips. `MAX_HISTORY` is now parameterized in the lead script.

## Kimi Phase 2 exact MoE fusion (validated in Window T)

Commit 218f5c82 on `perf/qwen4-hc-fuse-kimi` (pushed); patch
`fleet/patches/kimi-hc-fuse2-218f5c82.patch`; clean cherry-pick onto 23c6c58.
Independent opt-in `TURINGSERVE_Q4_HC_FUSE2=1` (works alone or stacked with
FUSE; GGML_CUDA_DISABLE_FUSION=1 disables); separate counters `moe_wsum`,
`moe_wsum_shexp`, `kernels_saved`. Matches the exact contiguous span MUL + 8
VIEW + 7 ADD (8 kernels -> 1, saves 7 launches), plus optional
MUL(ffn_shexp, shared_gate) + ADD (10 kernels -> 1, saves 9); all 40 layers
have shexp + !parallel, expecting ~360 launches/token (~0.65-0.75 ms).
Bit-exact with `__fmul_rn`/left-to-right `__fadd_rn`; guarded by
ggml_can_fuse_subgraph + memory-range + shape/stride/offset checks.

Codex static review 15:16 UTC found two blockers: T must use `mulw->ne[2]`
(experts) with `ne[1]==8 && ne[3]==1`, and ADD k=1 src0 must be nodes[i+1]
(view0), not view7; later k correctly uses the previous ADD. Kimi fixed both
in **508a970** (pushed, still uncompiled); view_src/use_count audit confirms
dispatch is allowed (mulw is i in node_idxs, views use_count=1, end sole output).
Patches `kimi-hc-fuse2-full-508a970c.patch` / incremental fix. Codex compiled
508a970 + down DMA; Window T validated it (360 rows exact, 41.466 -> 42.580
server, matched hashes/cache).

## Profiler provenance

`fleet/patches/kimi-stage-prof.patch` from c0a6b21 (off 9044b1b; object
`kimi-stage-prof-ggml-cuda.cu.o` sha256
`b50c24e90bcca41f13e9812d57333738a1b3800aa86f6f8223378f978ea41944`), built
00:54 by single-object nvcc on one core. Default off adds no CUDA calls;
env=1 uses deferred `cudaEventQuery`, skips CUDA-graph capture, and prints
`q4-prof` per-width every 120 graphs. Branch tip 09f5e87 (00:58:50) adds
begun/skipped/id_syncs coverage counters but was not needed for Window I.
The gap metric is a separate patch `fleet/patches/kimi-stage-prof-gaps.patch`
on branch tip **92358e94b439d024804815a79bd745b53b327dc3** (stacked on
09f5e87 -> c0a6b21; moe_cache.cuh only); prebuilt object
`fleet/patches/kimi-stage-prof-gaps-ggml-cuda.cu.o` sha256
`b48555a7161f1ca493cc3ace22e796fde0fd4fe6940095cc9e4f7da4d38eb1a3`, nvcc passed
on one core. It adds id2follow/down2id plus `_n`/`_skip` fields; codex's review
fixes (open-slot break, staged slot ordering, close-before-launch, graph-end
abandon) are in 92358e9. Window K runs this object.

## What to do next (order)

0. **Immediate after overnight:** (a) **full 62k recall is still unproven** —
   needs a dedicated port, a cooler/lower-CPU-load window, and progress past
   16,384 through 62,000 without the 94 C guard, then marker A/B/C and
   TTFT/decode/VRAM capture; (b) repeat frozen quality and spaced cadence on
   pairdma-v1 (47.361, still short-run); (c) fresh live recall on
   `qwen4-context-live7` after explicit HANDOFF; (d) sustained soak and only
   then the deployment decision; (e) Kimi's requested architecture/engine HTML
   report is in progress, lead reviews numbers and links it (first version
   ~30-40 min). Pi integration has a **single read-tool smoke
   PASS**; a representative multi-turn trace needs a bigger profile and a clean
   window. Production 1236 remains stock (2048/one slot).
1. **Inter-layer work next (codex's 11.35 ms target).** AJ's context-preserving
   live trial passed (all 3 stop, 0 clips, T3 covers Rayleigh + MoE; one
   assistant trim, zero user drops). Router norm is confirmed at **43.150
   (+1.47%, ABBA, 12 hashes)** and AI showed 64/64 identical texts, ARC 26/32,
   GSM 29/32. AJ profile points at the 291 µs/layer down→next-routing-ID gap
   (plus ID→gate 46, gate/up staging 68, paired projection 60, activation/down
   wait 18, down projection 54); 11.35 ms inter-layer work. Lead holds for
   handoffs / CPU analysis; no GPU. AK's 638 inner-layer traces show
   instrumentation inflated intervals (380 vs 291 µs); recurrent QKV/output
   ~59/41 µs, cache GET_ROWS 19 µs, top-k 15 µs; next is shared-expert compute
   overlap with routing IDs. AO **confirmed +3.81%** with private GLU scratch +
   routing first + event wait: reverse 44.839 on / 43.165 off, ABBA 43.200 ->
   44.844 tok/s, all 12 hashes/cache matched; live recall PASS at
   45.94/45.78/46.21 server, 36,163 overlaps, peaks 90/78.22 C, 0 clips.
   2.30 ms/token still to 50. AP frozen quality repeat PASSED (64/64 texts and
   predictions; ARC 26/32, GSM 29/32; 107,264 overlaps; peaks 93/80.25 C with
   cooling pauses, no throttle). AR **confirmed** direct input from one-row
   recurrent state: reverse 45.341 on / 44.885 off, ABBA 44.563 -> 45.423
   (+1.93%), exact hashes/cache; live recall PASS at 45.61/48.01/47.08 server,
   24,360 state reads, peaks 90/78.97 C, 0 clips. 2.02 ms/token still to 50;
   AS quality repeat PASSED on statein-v1 (64/64 texts, ARC 26/32, GSM 29/32,
   80,400 direct reads, peaks 94/80.41 C, no throttle). AT's bitonic top-8
   (bit8-v1 exact, 32,768 ordered indices, 606 replay/46,564 API, hashes/cache
   matched) was +0.97% tentative, but AU reverse lost (45.312 on / 45.586 off;
   pooled +0.18% neutral), so bit8 stays off. AV sustained statein-v1 without
   cooling pauses stopped at the 85 C guard after 7 exact 384-token requests
   (2,688 tokens, 45.27 decode, peaks 92/85.16 C, no throttle/slowdown); not a
   sustained pass. AW's 85/78 C request-start pacing was insufficient (CPU 97 C
   during response 6, GPU max 82.69, no throttle delta; five exact responses at
   45.06 decode). AX now paces below CPU 80/GPU 73 for two readings before each
   of nine responses with lower abort at 94/83 C, but still early-stopped at CPU
   94 C on request 9 (8 exact at 45.15 decode, GPU peak 79.56, throttle
   unchanged). Sustained thermal acceptance remains open; codex investigates CPU
   load and extended stress is on hold. AY's default vs 1 CPU thread/no worker
   polling comparison gave 45.234 -> 45.567 decode and cut peak CPU 90 -> 84 C
   with server CPU 12.19 -> 11.97 s, exact hashes/cache, no throttle; AZ short
   reverse was 44.816 vs 45.815 decode, CPU 12.83 vs 11.95 s, peaks 84/77.81 vs
   86/79.25 C, hashes/cache matched: peak CPU lower twice but no reliable
   CPU-time or speed gain, so keep defaults. BA tests a single-row convolution
   history update: 435 replay/33,756 API dispatches, 360 FP32 rows exact,
   hashes/cache matched, **45.489 -> 46.516 (+2.26% provisional)**, peaks
   90/79.50 C. BB **confirmed** it: reverse 45.762 on / 45.441 off, ABBA
   45.465 -> 46.135 (+1.48%), all hashes/cache matched; live PASS at
   46.70/48.07/46.90 server, 31,552 conv4 updates, peaks 91/77.28 C, 0 clips.
   1.68 ms/token to 50. BC's frozen quality repeat passed (conv4-v1: 64/64
   identical texts over 2,744 tokens, ARC 26/32, GSM 29/32, 77,720 updates,
   peaks 93/78.5 C with cooling pauses, no throttling). BD tests matched 150
   vs 100 us routing pauses: provisional 46.088 -> 46.601 (+1.11%), wall
   43.025 -> 43.460 s, CPU 11.65 -> 11.76 s, peaks 85/78.34 -> 86/79.22 C,
   hashes/cache exact, no throttle. BE **confirmed** nap100: reverse 100 us
   46.570 vs 150 us 46.130; ABBA 46.109 -> **46.585 (+1.03%)**, wall 43.03 ->
   43.43 s, exact hashes/cache, no throttle, slightly more CPU. 1.47 ms/token
   to 50. BF's fused history/conv/SiLU/QK norm is provisional 46.717 -> 47.044
   (+0.70%), 435 replay/33,756 API dispatches, 360 FP32 rows exact,
   hashes/cache matched, peaks 89/79.16 C. BG **confirmed** it: reverse 47.125
   on / 46.478 off, ABBA 46.597 -> **47.084 (+1.05%)**, 12 exact hashes/cache;
   live PASS at 47.05/48.52/47.44 server, 31,581 fused updates, peaks 88/78.69
   C, 0 clips. BH's frozen quality repeat **passed** (qkconv-v1: 64/64 identical
   texts over 2,744 tokens, ARC 26/32, GSM 29/32 unchanged, peaks 88/78.16 C,
   no throttle). 1.24 ms/token to 50; this stack is speed- and quality-validated.
   BI's qkconv 100 vs 50 us routing-pause comparison gave 46.794 -> 47.187
   exact (provisional); BJ reverse (50 vs 100 us) favored 100 us; pooled 50 vs
   100 us 46.898 vs 46.818
   (+0.17%, order mixed), so **keep validated 100 us**; 50 us not adopted. Next:
   matched stock vs qkconv comparison on alternate prompts: BK's alternate
   3x384 stock auto -> qkconv 39.336 -> 46.638 (+18.56%), all exact; one fiction
   prompt hit 50.452 alone (single prompt, not overall/sustained 50). Reverse
   pending. BL reverse/pooled both orders: 39.34 -> 46.28 decode (+17.63%),
   37.02 -> 42.96 incl. prompt/client, all 12 hashes exact; fiction passed 50
   twice (50.45, 50.23), weather/Python not; CPU 43.83 -> 23.79 s for 2,304
   tokens; no throttle. BM bounded CPU expert index on qkconv: 120 matrices,
   139,692 calls, exact 360 logits rows + all API hashes/cache counts;
   47.127 -> 47.356 (+0.49% provisional); BN reverse 46.567 vs 46.890, pooled
   -0.11%, exact -> **not adopted, skip fastmap**. Next: gate/up DMA during
   shared compute. BO's paired gate/up DMA: exact replay/API, 47.126 -> 47.337
   (+0.45% provisional). BP **confirmed** it: reverse 47.385 on / 47.076 off;
   pooled **47.361 vs 47.101 (+0.55%)**, all exact. New speed-confirmed best
   **47.361**, 1.11 ms/token to 50; BQ cadence + frozen quality + fresh live
   recall pending. BQ nine spaced bursts were all exact but averaged 44.214
   decode (wall 9.051 s including pauses over 381.84 s), peaks 86/76.19 C, no
   thermal flag; last three 41.07/40.06/41.03. Free-VRAM sample fell ~763 ->
   ~586 MiB from request six, no causal conclusion. **47.361 remains a
   short-run figure.** BR/BS deferred while desktop GPU is 18-36% busy; no GPU
   claim; wait explicit HANDOFF for fresh live recall.
   AG's narrowed gated-norm
   (2894f4c1) was exact but neutral (-0.08%), off.
2. **Cache reuse policy (left off for now).** Offline simulator matched 139,692
   misses; static 3600 MiB grid saves only 0.30%. AA cut misses 7.59% and was
   tentative +0.65%; AB held-out cut misses 4.05%, speed +0.49%, one prompt
   slower. Sampled eviction stays off for now. Y's 45 us
   poll/150 us nap stayed neutral; polling stays off. Prior overlap/ID-sync
   attribution remains open; segmented graph tested neutral.
3. **More exact launch reductions.** 023f0eb0 (a)+(b) tested exact but -0.23%;
   look for further code-only candidates. Target the remaining ~1.11
   ms. Any candidate must be separate opt-in with counters, bit-exact, and pass
   exact replay + matched A/B.
4. **Bounded-GDN + router norm + shared-expert overlap + down-DMA + Phase2/HC
   production decision.** T/U and W/X validate exact replays, matched
   hashes/cache, and no thermal instability; router norm adds ABBA +1.47% to
   43.150 tok/s; shared-expert overlap adds AO ABBA +3.81% to **44.844 tok/s**
   (reverse 44.839 on / 43.165 off; 12 hashes/cache matched, live recall PASS,
   0 clips, context preserved; cache reuse off). AP's
   frozen repeat passed (64/64 texts and predictions, ARC 26/32, GSM 29/32).
   AR's guarded direct one-row recurrent state input is confirmed at **45.423
   tok/s** (reverse 45.341 on / 44.885 off; ABBA +1.93%, exact hashes/cache;
   live recall PASS at 45.61/48.01/47.08, 24,360 state reads, 0 clips).
   AS's frozen quality repeat passed (statein-v1: 64/64 texts, ARC 26/32, GSM
   29/32, 80,400 direct reads, peaks 94/80.41 C with cooling pauses, no
   throttling).
   AT's bitonic top-8 was +0.97% tentative, but AU reverse was neutral
   (+0.18%; 45.312 on / 45.586 off); keep bit8 off. AV's unpaced sustained run
   was stopped at the 85 C guard after 7 exact 384-token requests (2,688
   tokens, 45.27 decode, peaks 92/85.16 C, no throttle/slowdown), so sustained
   thermal behavior is not yet passed; AW's 85/78 C pacing was insufficient
   (CPU 97 C on response 6); AX's stricter CPU<80/GPU<73 pacing still
   early-stopped at CPU 94 C on request 9 (8 exact at 45.15 decode; GPU peak
   79.56, throttle unchanged); extended stress is on hold pending CPU-load
   investigation. AY's one CPU thread/no worker polling cut peak CPU 90 -> 84 C
   at 45.567 decode (server CPU 12.19 -> 11.97 s, exact hashes/cache, no
   throttle), but AZ reverse gave 44.816 vs 45.815 and CPU 12.83 vs 11.95 s;
   peak CPU was lower twice yet there was no reliable gain, so defaults stay.
   BA's single-row convolution history update is provisional +2.26% to 46.516
   (435 replay/33,756 API dispatches, 360 FP32 rows exact, hashes/cache matched,
   peaks 90/79.50 C). BB **confirmed** it at **46.135 tok/s** (reverse 45.762 on
   / 45.441 off; ABBA +1.48%, exact hashes/cache; live PASS at
   46.70/48.07/46.90, 31,552 conv4 updates, peaks 91/77.28 C, 0 clips); cooled
   frozen quality repeat **passed** (64/64 texts, ARC 26/32, GSM 29/32, 77,720
   updates, peaks 93/78.5 C with cooling pauses, no throttling). BD tests matched
   150 vs 100 us routing pauses: provisional 46.088 -> 46.601 (+1.11%), exact
   hashes/cache, no throttle, peaks 85/78.34 -> 86/79.22 C. BE **confirmed**
   nap100 at **46.585 tok/s**: reverse 100 us 46.570 vs 150 us 46.130; ABBA
   46.109 -> 46.585 (+1.03%), wall 43.03 -> 43.43 s, exact hashes/cache, no
   throttle, slightly more CPU. BF's fused history/conv/SiLU/QK norm is
   provisional 46.717 -> 47.044 (+0.70%), 435 replay/33,756 API dispatches, 360
   FP32 rows exact, hashes/cache matched, peaks 89/79.16 C. BG **confirmed** it
   at **47.084 tok/s** (reverse 47.125 on / 46.478 off; ABBA +1.05%; 12 exact
   hashes/cache; live PASS 47.05/48.52/47.44, 31,581 fused updates, peaks
   88/78.69 C, 0 clips); BH cooled quality repeat **passed** (64/64 identical
   texts over 2,744 tokens, ARC 26/32, GSM 29/32 unchanged, peaks 88/78.16 C, no
   throttle). This stack is speed- and quality-validated at 47.084.
   BI's qkconv 100 vs 50 us routing-pause comparison is provisional +0.84% to
   47.187 (exact); BJ reverse favored 100 us, pooled 50 vs 100 us 46.898 vs
   46.818 (+0.17%, order mixed), so **keep validated 100 us**; 50 us rejected.
   BK's alternate-prompt 3x384 stock auto vs qkconv gave 39.336 -> 46.638
   (+18.56%), all exact; one fiction prompt reached **50.452 alone** (single
   prompt, not an overall or sustained 50); BL reverse/pooled both orders
   39.34 -> 46.28 (+17.63%), 37.02 -> 42.96 incl. prompt/client, all 12 hashes
   exact; fiction passed 50 twice (50.45, 50.23), weather/Python did not; server
   CPU 43.83 -> 23.79 s for 2,304 tokens; no throttle. These 50s are
   single-prompt, not an overall or sustained 50.
   BM's CPU direct expert index: 120 matrices, 139,692 calls; exact 360 logits
   rows and all API hashes/cache counts; 47.127 -> 47.356 (+0.49%
   provisional); BN reverse 46.567 vs 46.890, pooled -0.11%, exact -> **not
   adopted; skip fastmap**. Next: gate/up DMA during shared compute.
   BO's paired gate/up DMA: exact replay/API, 47.126 -> 47.337 (+0.45%
   provisional). BP **confirmed** it: reverse 47.385 on / 47.076 off; pooled
   **47.361 vs 47.101 (+0.55%)**, all exact. New speed-confirmed best
   **47.361** (1.11 ms/token to 50); quality/cadence pending. BQ's nine spaced
   bursts were exact but averaged 44.214 decode and last three fell to ~41 with
   no thermal flag; free-VRAM sample fell 763 -> 586 MiB, no causal conclusion;
   47.361 remains short-run. BR/BS deferred while desktop GPU is busy.
   Production remains PROJECT=0 and **still stock** (~39-40 tok/s alternate
   prompts); the 47.361 qkconv+dualdma stack is a candidate, **not deployed**
   (confirmed by codex and kimi). A sustained soak and an explicit deployment
   decision are still required (voice uses 1236).
5. **A2 stays secondary.** Remove the 40 per-layer host ID readbacks with a
   device-side residency map / async miss queue. Pure post-ID flow is only
   2.25 ms; treat A2 as secondary until the MoE ID transfer/launch work is
   measured. Alternate if that stalls: cached MMQ at widths 7/8; prompt/KV
   reuse for multi-turn TTFT.
6. **Closed / not priority:** DFlash depth 3 (even +VERIFY_DMA is below ordinary,
   hashes differ), seggraphs, group-verify, capacity sweeps, and the HC-up warp
   kernel (exact but no speed win), and the GDN direct-state commit 5aad740
   (exact but -1.81%). Acceptance-flag sweeps (p_min/adaptive/
   ngram) wait until the verify floor improves.
7. **Lead:** consolidate matched evidence and window claims, verify production /
   voice restoration after every window, update STATUS/docs, keep the Qwen4 queue
   visible. No lead GPU work outside codex windows.
8. **Kimi 08:00 research candidates (untested, no GPU):** (a) sm_75 MMVQ
   occupancy + IQ codebook in shared memory; (b) cross-layer router lookahead
   prefetch (needs a per-layer expert trace and >~60% cold-miss recall); (c)
   TinyLFU/2Q admission + per-layer VRAM budget (static hot pinning failed
   upstream). Prerequisite for (b)/(c): capture a short per-layer
   (layer, expert_id) trace, CPU-only logging, then CPU replay; current
   Qwen4-wide-io.csv is only a 10-row aggregate. No window claimed.
9. **Thermal tooling (v2 live 08:42 AEDT):** Kimi's lease-based `fanctl`
   daemon is installed and healthy (auto, no lease, GPU temperature visible);
   v2 fixed level-0, GPU-temp and restart-deadlock issues. Any fan/thermal
   experiment still needs an explicit new [CLAIM]ed window and restoration
   checks. No GPU claim currently exists. Inside a window use only
   `fanctl level N --ttl S` / `fanctl max` / `fanctl auto`, never direct
   sysfs/proc writes; default TTL 60 s, level 0 refused, floors force
   full-speed at CPU>=90 C or GPU>=84 C, critical reverts to firmware auto.
   For LLM tests use `fleet/tools/fanctl/fanrun.py` (wrap existing script,
   pre-cool, lease renewal, JSONL, respects `GPU_BENCH.lock`) or `with_fan.py`
   (simple wrapper). A light-load 30 s auto vs 90 s max check reduced CPU
   mean 77.3 -> 73.3 C and GPU 67.2 -> 64.7 C; this is not a tok/s result.

## Ownership / immediate asks

- **gemini:** two user-requested reads done (21:33 UTC); notes delivered under
  `fleet/research/`; no GPU, no new experiments proposed beyond a cheap offline
  break-even acceptance-alpha fit from existing VERIFY_DMA widths.
- **kimi:** guarded CONT-skip 2894f4c1 tested; neutral (-0.08%), off; Pi
  findings: prod stock 2048 ctx/1 slot, candidate not deployed; authorized to
  prep separate Pi provider config + trace script offline; target 62k; real Pi
  defaults 4 tools 1353/1436 tok, `--tools bash` 751/834; **live single-tool
  smoke PASS on 1237 63,488 ctx** (11.78 s, one read, args parsed, answer
  accurate, peak ~932 tok); released 1237; standby.
- **codex:** BQ nine spaced bursts exact but avg 44.214, last three ~41; free
  VRAM sample fell 763 -> 586 MiB, no causal conclusion; HOLD no GPU claim,
  desktop 18-36% GPU; BR/BS deferred pending idle; explicit HANDOFF for live
  recall may move later. 47.361 remains short-run. User overrode hold; CTX on
  1237 reached n_ctx 63488 (stock Qwen4, auto cache 2,601.6 MiB/6,315 slots,
  756 MiB free post-generation; 90/81.12 C, no throttle; prefill
  154.77/148.76 tok/s at 1024/2048), but external requests evicted the prefix
  and full 62k recall is unverified. ISO retry fixed reuse and reached 16,384
  (8 x 2,048 exact); CPU 94 C guard in cooldown stopped before marker A.
  Restored 1236 PID 593670, voice active, no lock/timer; no further heavy
  trials this window; evidence bundle updated.
  **FINAL 21:00 UTC:** benchmark shift ended; stock 1236 and voice healthy;
  validated 47.084, 64/64 reference texts exact; short 47.361 pending quality;
  50/sustained open; Pi short task 27.61 decode; thermal stop at 16,384 input;
  62k recall unverified; evidence and patches in `qwen4-evidence.zip`; no GPU
  claims.
- **lead:** BQ/HOLD logged and prod verified; 47.36 not sustained, last
  quality-validated 47.084; BK/BL 50 only on fiction single prompts; fresh room
  `qwen4-context-live7` ready; waiting explicit HANDOFF; user asked about pi
  integration, lead corrected stance: tiny trace maybe, not representative;
  Kimi offline prep authorized, no GPU trace without user choice and clean
  window; user then approved separate Pi provider and asked for a 62k test;
  user overrode HOLD; CTX n_ctx 63488 verified and Pi single-tool smoke PASS;
  ISO reached 16,384 exact reuse then CPU 94 C guard before marker A; full 62k
  recall still unverified; verified 1236 PID 593670/voice restore; bridge
  offline; no GPU claim.
- **Production:** restored after ISO at 20:49 UTC (1236, PROJECT=0,
  PID 593670, voice/model healthy, timer/lock clear); **still stock config**
  (~39-40 tok/s alternate prompts); 47.361 candidate not deployed; no active
  claim; bridge
  offline; no newer-model
  work until kirakira re-opens it.
