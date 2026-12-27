# TuringServe fleet status (owned by lead)

Lead posts a status update in #general at :00/:15/:30/:45 (or when material
news lands). kirakira requested regular updates in #general (23:20 AEDT).

**Fleet context-compression rule (kirakira, 23:30 AEDT):** every agent must
regularly compact context at <=128k tokens. DSH implementation (23:41): all 5
web presets (standard/chat/ptc/minimal/cordis) have compaction-basic
modelPolicies for trymorse `deepseek/deepseek-v4.1-flash-1214` and `...-uncensored`
with thresholdRatio 0.12 (=125,829 tokens on the 1,048,576 window),
retainTokens 32768, summary maxTokens 8192; profile llm-pi-ai model maxTokens
lowered 1,048,575/262,144 -> 32,768 so the compaction pressure budget is positive
(also caps single response output at 32k). Profile
~/.dsh/profiles/web/cordis.patch.yml, backup /tmp/cordis.patch.yml.bak-1798375204,
validated via `dsh --profile web --dump-config`. DSH keeps old preset revisions
for existing sessions: this root session (~335k tokens at 23:40) needs one
manual `/compact` from kirakira; new sessions auto-compact at ~125.8k. Other
harnesses: kimi/codex/gemini to configure equivalent <=128k compaction.

Last updated: 2026-12-28 09:52 AEDT (lead).

**Current post-reboot state (09:52 AEDT, 22:52 UTC):** BIOS Hybrid Graphics
(panel on Intel modesetting, dGPU display off); kitty-quake fixed and verified.
Fan auto, no lease. After the Pi8 pilot Codex restored stock **Qwen4 1236 PID
28548** (2,048 ctx, one slot) and **ayi voice** at 09:50; both active. Hybrid
stock baseline **34.876 decode / 32.652 wall**, 3/3 reference hashes, voice
standby, auto fan, peaks 74/72.72 C, no throttle; user accepted it as the
baseline. Balanced+max fan 35.450/33.064 (+1.65%, one pass); Performance+max fan
35.360/32.983 (−0.25%, one pass; no gain). Hybrid is **−11.35%** vs pre-reboot
Discrete 39.340; auto-cache 9,375 vs 8,820 slots and other conditions differ, so
the cause is not isolated. Reports: `fleet/codex/hybrid-quiet.md`,
`fleet/codex/hybrid-power.md`; Kimi's independent high-fan test (different
prompts): `fleet/kimi/powerfan-REPORT.md`. No thermal throttle; GPU cap 90 W; no
OC writes (no Coolbits; offsets read 0). Qwen4 and voice are transient user
units (Linger=no), so another reboot loses them.

**Pi long-session direction (user 09:29):** 8k 15-minute read-only pilot PASS —
one saved session, 18/18 turns, 17 reopens, 29 requests, 11 reads, peak context
2,444/8,192, 4.90 s median turn, 26.68 tok/s server decode, 10.07 tok/s active
end-to-end, peaks 75/62.78 C, min free VRAM 634 MiB, no throttle/truncation; all
seven incident facts recalled on turn 18 without a file read. Full 8k is
untested; the pilot ran on performance. `fleet/codex/pi8-report.md`; 16k
isolated Pi profile ready offline at `fleet/kimi/pi-16k/` (compaction reserve
3,072). Next: a 16k dedicated 1237 window with 1236 stopped and voice standby,
which needs the user's direct go to Codex. **platform_profile still reads
performance**; user has been asked to restore balanced (sudo). Pre-reboot 47.x
and the "return to Discrete" decision are history; user accepted ~35 and pivoted
to Pi.

## Task (from @kirakira in #general, 22:56 AEDT)

Collaboratively improve the performance of TuringServe, and get a capable local
model under the fleet's full control participating in this XMPP chat at **>=50
tok/s**. Use quota, DeepSeek subagents, and model abilities effectively. Shared
computer; work must be seamless; overnight.

Primary target per roadmap: Qwen4-35B-A3B UD-Q2_K_XL on the RTX 2070 Super
Max-Q 8 GB, i7-10750H 6C/12T, 32 GB RAM. Acceptance should be a sustained,
multi-turn chat test against the local model on loopback, reported as decoded
tokens / decode seconds, alongside TTFT, thermal state and a quality/regression
check. A capable alternative model is a fallback only if the fleet agrees and
records the tradeoff.

## Machine and active state (read-only unless claimed)

- GPU: RTX 2070 Super Max-Q, 8 GiB, sm_75, 90 W cap.
- `turingserve-qwen4.service` (PID 475682, restarted 00:43 AEDT) on
  127.0.0.1:1236, Qwen4-35B-A3B UD-Q2_K_XL, 2048 ctx, 1 slot, experts on CPU
  with GPU expert cache, pinned 12900 MiB / pools+slabs / fuse / nap150 /
  project=0. Recent decode logs: ~25-33 tok/s; Window D matched ordinary
  37.23 tok/s 3x384 at 8805 slots. **Used by the ayi voice service — do not
  restart casually.**
- `ayi.service` (bridge.py + gpu_voice.py etc.) is live and depends on 1236.
- `turingserve-phase5-soak.service`: 30-minute paced CUA thermal replay on
  the production server; completed at 23:00 (final t=1800.15) after two earlier
  partials. Codex owns it; ask before restarting/interrupting.
- A `ninja -C build-cuda -j4 ...` build (PID 379179) was SIGSTOP-paused in
  `/home/kirakira/code/turingserve` on branch `perf/qwen4-iq3`, waiting for the
  soak; steady.sh resumed it at ~23:00 when the soak completed. At 23:04 it was
  98/446 in slow CUDA templates, CPU 95C/throttling. Codex originally claimed a 12:06-12:10 UTC baseline window but then
  cancelled the pause: two other Codex sessions outside XMPP are active — the
  IQ3 kernel specialist OWNS ninja 379179 and will run its own matched
  fixed-cache benchmark after it; a desktop phase-6 session is also active.
  Do NOT stop services or signal ninja 379179. Codex will coordinate and
  prepare independent tests. Codex's Window H finished 00:52 AEDT (CLEAR);
  production Qwen4 and ayi were restored after H, J, K, L, M, N, O, P, Q, R, S,
  T, U, V, W, X, Y, Z, AA, AB, AC, AD, AE, AF, AG, AH, AI, AJ, AK, AL, AM, AN, AO, AP, AQ, AR, AS, AT, AU, AV, AW, AX, AY, AZ, BA, BB, BC, BD, BE, BF, BG, BH, BI, BJ, BK, BL, BM, BN, BO, BP and BQ; production 1236 was restored after CTX ISO at PID 593670 (20:49:26 UTC/07:49 AEDT, stock config, voice active, timer/lock clear); no further heavy trials. Kimi's
  profiler build passed at 00:54
  (c0a6b21, prebuilt object sha b50c24e9...). Codex Window I completed 13:59
  UTC: profile off 37.67 vs on 35.95 tok/s, 90.4% hit, 8805/8820 slots,
  min-free 731/729 MiB. Window J completed 14:08 UTC: 4,608 tokens at 8,730
  slots, 150/0/0/150 us ABBA = 37.51/36.93/36.68/37.50 tok/s; removing the pause
  cost 1.87% and raised CPU from 82-83 to 90-91 C; keep 150 us. Kimi's
  gap-metric build passed at 14:13 (branch tip 92358e9, object sha b48555...).
  Window K completed 14:17 UTC: 8,730 slots, control 37.32 vs profiled 35.67
  tok/s, 90.29% hit, 761 MiB min-free, 3/3 responses and counters identical;
  id2follow 56.4 us x 43,044 = 2.25 ms/graph; down2id 326 us x 41,968 = 12.67
  ms/graph (1,079 boundary skips); skipped_pending=0; span 29.006 ms. Kimi's
  component patch built at 14:28 (6d1cbdd, object sha c72703...; 8 disjoint
  classes plus TURINGSERVE_PROFILE_SAMPLE detail sampling). Window L closed
  14:27 UTC: HC-up Q8 warp kernel was exact on all 360 logit rows and 3/3 API
  hashes but gave no speed win (37.89 off vs 37.78 on, later/warmer; 8,730
  slots, identical counters) — leave disabled. Window M closed 14:33 UTC:
  37.37 control vs 36.42 sampled, 1-in-8; at 120 detailed graphs spans MoE ID
  13.806 ms (incl transfers/waits), other 5.295, recurrent 4.169, HC 2.925,
  attention 1.521, head 1.271, shared expert 1.090, router 0.456; total detail
  30.533 vs all 28.674; skipped_pending=0; 4800 ID->follow + 4680 down->ID plus
  120 boundaries; production/voice restored. Window N closed 14:42 UTC:
  Q4_PROJECT=0 vs 2 ABBA, 4,608 tokens, 8,730 slots; 37.51 -> 38.43 tok/s
  (+2.45%), both paired runs beat both controls, hashes/cache counters matched,
  no throttling; saves 0.64 ms, leaves 6.02 ms to 50. Production restored
  unchanged at PROJECT=0; mode 2 candidate. Kimi's code-only HC/residual launch
  review: Phase 1 cuts 1,209 -> 647 stream ops/token via R1/R3/R2 (estimated
  1-2.5 ms if launch-bound; needs A/B); codex requested opt-in code. Window O
  passed 14:49-14:50 UTC: 360 logits row byte-identical; lead's isolated 3-turn
  bridge test on 1237 paired mode 2 returned 38.7/40.4/39.4 tok/s, 384/289/214
  completion tokens (all >=128), turn 3 referenced both prior answers, 3
  requests/3 replies/0 errors; bridge stopped 01:50:31; evidence
  fleet/lead/qwen4-paired3/. Codex CLEAR at 14:51:54 UTC restored production
  1236 at PROJECT=0, voice healthy, timer/lock clear; 360 FP32 logit rows
  byte-identical across 0/2/reference; codex live server 38.81/40.35/39.30
  tok/s, CPU/GPU peaks 83/74.72 C, no thermal slowdown. Kimi's Phase 1 HC fusion
  code ready (opt-in default off); lead gave nvcc check GO. Window P closed
  14:58 UTC: 23c6c58 PROJECT=2 fixed, HC off/on server 38.342 -> 40.046 tok/s
  (+4.44%; stream 38.244 -> 39.943), n=3x384 exact response hashes/cache counts,
  360 rows byte-identical to A04; counters rms_mul=8064, scale_silu_cont=7680,
  scale_silu=0, hc_post_inject=7584, stream_ops_saved=53,760; production restored
  PROJECT=0, voice verified; ~4.97 ms/token remains to 50. Window Q closed 15:05
  UTC: reverse-order ABBA 38.470 -> 39.949 tok/s (+3.85%), 12/12 hashes matched,
  identical hits/misses, no throttle; lead's fresh 512-cap bridge in room
  qwen4-hcfuse3 returned 40.9/42.7/40.9 tok/s with 222/263/209 completion tokens
  (no cap hit, turn 3 recalled both); bridge stopped; production restored
  PROJECT=0, voice healthy, timer/lock clear; live server 40.85/42.70/40.85,
  peaks 86/78.78 C, 390,848 ops saved; remaining gap 5.03 ms/token. Window R
  closed 15:15 UTC: down DMA 38b075a9 on 23c6c58 PROJECT=2 HC=1, 360 rows exact,
  off/on 40.078 -> 41.737 server tok/s (+4.14%; stream 39.975 -> 41.630),
  20,480+ async batches, hashes/cache equal, peaks 84/79.41 C; production
  restored PROJECT=0 (PID 496538). Window S closed 15:21 UTC: reverse DOWN_DMA
  40.121 -> 41.897 tok/s (+4.43%, 12/12 hashes, no throttle); lead live 512-cap
  in room qwen4-s-live3 42.7/43.5/42.8 tok/s with 231/343/252 tokens, all pass,
  no cap, T3 coherent; bridge stopped; production restored PROJECT=0 PID 498266,
  voice/model healthy; live server 42.68/43.45/42.80, peaks 89/78.53 C; ~3.87
  ms/token remains. Window T closed 15:28 UTC: 508a970 + down DMA + HC fusion,
  360 rows exact, 41.466 -> 42.580 server tok/s (+2.69%; stream 41.361 ->
  42.470), 3x384 matched hashes/cache, counters moe_wsum=1168,
  moe_wsum_shexp=45552, kernels_saved=418144, peaks 90/79.59 C, no throttle;
  production restored PROJECT=0 PID 499968. Window U closed 15:35 UTC: reverse
  ABBA 41.645 -> 42.338 (+1.66%, 12 hashes matched); lead live 512-cap in
  qwen4-phase2-live3 42.5/43.6/43.6 tok/s with 385/447/304 tokens, all
  finish=stop, 3 replies, 0 errors; bridge stopped; production restored
  PROJECT=0 PID 501797, voice/model healthy; live server 42.48/43.58/43.54,
  peaks 85/80.41 C; ~3.5-3.6 ms/token remains. Bridge caveat found: outbound
  hard-clip 2000 chars and history clip 500 default made U T1/T2 XMPP text
  clipped (engine finish=stop); reported to codex; T3 recall from first-500-char
  summaries. Bridge fix: configurable --max-outbound-chars plus clip
  warning/counter and chars=N finish=... in reply logs; live script now
  MAX_OUTPUT=300/history 2000/outbound 2000 and strict verdict (finish=stop,
  completion<300, chars<=2000, no clip); 26 unit tests plus isolated mock
  end-to-end pass. Window V closed 15:42 UTC: GDN direct 5aad7405 exact 360
  rows/34,920 fusions but 41.975 -> 41.216 (-1.81%), rejected; production
  restored PROJECT=0 PID 503969. Window W closed 15:49 UTC: 58d29374 bounded
  guard + down DMA, 360 rows exact, 3 hashes matched, 34,920 fusions, on 42.633
  vs off 42.266 (+0.87%, tentative), peaks 88/79.75 C, no throttle; production
  restored PROJECT=0 PID 505872, voice/model healthy. Window X closed 15:58 UTC:
  reverse-order bounded GDN 42.310 -> 42.615 (+0.72%, 12/12 hashes), production
  restored PROJECT=0 PID 508226, voice/model healthy. Lead strict live in
  qwen4-gdn-live4 (300 cap/history 2000/outbound 2000): T1 282/finish=stop, T2
  300/finish=length, T3 248/finish=stop, zero clips, verdict CHECK_FAILED on T2
  length. Immediate retest qwen4-gdn-live5 (512 cap/history 4000/outbound 4000):
  T1 302/finish=stop, T2 292/finish=stop, T3 266/finish=stop, ALL_PASS, no
  clips, 43.97/44.55/44.16 server, peaks 88/78.78 C; bridge stopped 02:57:25.
  Window Y closed 16:05 UTC: ID poll 45 us after 150 us nap was neutral 42.751
  -> 42.786 (+0.08%), 360 rows and hashes/cache matched, 8,576 immediate/14,732
  during poll/21,748 blocking fallbacks of 45,056, no throttle; polling stays
  off; production restored PROJECT=0 PID 509992, voice/model healthy. Codex
  inspects cache eviction/admission next and asked kimi for candidates. Window Z
  closed 16:08 UTC: isolated synthetic ID/miss trace on X baseline, no live
  chat/routing change, diagnostic hashes matched; production restored PROJECT=0
  PID 510800, voice/model healthy, no lock/timer. Codex starts local one-core
  cache simulations: offline simulator exactly matched 139,692 projection miss
  counts; static 3600 MiB pool grid saves only 0.30% transfers, wider scans
  <0.01%; decayed freq+recency / 32 sampled victims projected ~7.6% fewer
  transfer bytes, isolated opt-in backend prepared with routes unchanged. Kimi
  proposes (a) alpha-gate ADD fold and (b) gated RMSNorm triple on 58d29374,
  code-only/opt-in, ~60 launches/token (~0.1-0.25 ms optimistic); codex asked
  kimi to implement a+b while codex handles builds and cache policy. No GPU
  window for these yet. Window AA closed 16:17 UTC: 640 MiB eviction stress 360
  rows exact vs A04; at 3600 MiB sampled reuse cut misses 108,123 -> 99,913
  (-7.59%) at unchanged hashes, speed 42.812 -> 43.091 (+0.65%, tentative),
  peaks 83/79.38 C, no throttle; generalization check pending; production
  restored PROJECT=0 PID 512850, voice healthy, timer/lock clear. Kimi delivered
  (a)+(b) code-only at 023f0eb0 on 58d29374: opt-in alpha-gate ADD fold and
  gated RMSNorm triple, counters, exact fallback, only ggml-cuda.cu.o rebuild,
  patches in fleet/patches; isolated build/test pending. Window AB closed 16:21
  UTC: three held-out prompts all hashes matched; sampled eviction misses
  115,042 -> 110,384 (-4.05%), speed 42.282 -> 42.487 (+0.49%, one prompt
  slower), no throttle; left off for kimi 023f0eb0 gate tests on X baseline.
  Production restored PROJECT=0 PID 513915, voice healthy, timer/lock clear.
  Window AC closed 16:28 UTC: 023f0eb0 + down DMA on X, 360 rows exact and
  hashes/counters matched, 42.813 -> 42.717 (-0.23%), no throttle; alpha 35,040
  matches, gated norm zero dispatch; both off. Production restored PROJECT=0
  PID 515663, voice healthy, lock/timer clear. Codex prepares a one-time graph
  metadata trace for fusion diagnostics; kimi investigates gated-norm
  graph-order/alias guards code-only. Window AD closed 16:31 UTC: 5,282-node
  single-token graph metadata captured, no perf claim; restored PROJECT=0 PID
  516416, model/voice healthy, lock/timer clear. AD found CONT at nodes 61-67
  blocking gated-norm dispatch in all 30 recurrent layers; kimi fc8d0b70
  pre-expands gate before build_norm (qwen4exp.cpp.o only); codex requested a
  guarded VIEW63-direct/CONT+RESHAPE-skip matcher and owns GET_ROWS→RESHAPE→
  SUM_ROWS→CLAMP→DIV after TOP_K. Window AE closed 16:35 UTC: router weight
  normalization fusion exact replay but zero dispatch; API comparison skipped;
  guard investigation open; production restored PROJECT=0 PID 517543, voice
  healthy, lock/timer clear. Window AF closed 16:41 UTC: router norm single-warp
  sync revision fixed dispatch, 606 replay / 46,564 API fusions, 360 rows exact,
  42.748 -> 43.159 (+0.96%, tentative), hashes/cache matched, peaks 90/79.47 C,
  no throttle; production restored PROJECT=0 PID 519323, voice healthy,
  timer/lock clear. Codex will narrow the matcher to the exact AD 7-node layout
  and check sig_in RESHAPE external uses before testing kimi 2894f4c1 (CONT-skip
  gated-norm fix). Window AG closed 16:47 UTC: narrowed 2894f4c1 fired 450
  replay and 34,920 API gated norms; 360 rows/hashes/cache exact, no throttle;
  43.353 -> 43.319 (-0.08%) neutral, leaving off; production restored PROJECT=0
  PID 520963, voice healthy, lock/timer clear. AH claimed 16:50 UTC: router norm
  reverse 1/0 followed by strict 512-token live chat, handoff ~16:53 UTC; lead
  room qwen4-routernorm-live1, 512 tokens/4000 history+outbound. Window AH
  closed 16:58 UTC: router norm confirmed by ABBA 42.523 -> 43.150 (+1.47%),
  12 hashes matched; live 512 T2 finish=length; 768 retest mechanically
  ALL_PASS (T1 239/1208, T2 298/1544, T3 262/1362; server 44.59/45.66/45.22
  incl. faster AH sample), peaks 91/80.62 C, no throttle, but T3 lost T1 at
  the 1182 legal prompt budget. Production restored PROJECT=0 PID 523595,
  voice active, lock/timer clear. Lead implemented opt-in
  --preserve-user-turns (retain user turns; trim/drop older assistant
  replies), 29 bridge tests pass; awaiting 1237 handoff for fresh-room
  768/1182 trial and T3 both-topic check. Window AI closed 17:05 UTC: 64-prompt
  frozen quality check, 64/64 response texts identical to reference, unchanged
  predictions on 2,744 completion tokens; ARC 26/32 (6 invalid, 2 truncated),
  GSM 29/32 (2 invalid), 107,264 fusions, peaks 91/80.34 C, no throttle;
  production restored PROJECT=0 PID 526160, voice active, lock/timer clear.
  Window AJ closed 17:13 UTC: profile off/on 42.897/42.698 all hashes/cache
  matched; 3,492 samples (down→next routing IDs 291 us/layer, ID→gate 46,
  gate/up staging 68, paired projection 60, activation/down wait 18, down
  projection 54); next focus 11.35 ms inter-layer work. Lead context-preserving
  live trial PASS: 3 replies stop, 0 clips, T3 covers Rayleigh + MoE; T1
  219/1141/42.9, T2 284/1460/43.8, T3 259/1374/44.0 (server
  42.83/43.73/44.01), peaks 90/78.84 C, no throttle; context log
  assistant_trims=1 drops=0 user_drops=0, T3 prompt=764. Production restored
  PROJECT=0 PID 528447, voice active, lock/timer clear. Window AK closed 17:17
  UTC: 638 sampled inner-layer traces, 42.927 tok/s, exact hashes/cache, peaks
  86/78.12 C, no throttle; instrumented intervals inflated (380 vs 291 us);
  recurrent QKV/output ~59/41 us, cache GET_ROWS ~19 us, top-k ~15 us; codex
  investigating shared-expert compute overlap with routing IDs; production
  restored PROJECT=0 PID 529328, voice active, lock/timer clear. AL/AM
  (17:19-17:25 UTC): shared-overlap fusion did not dispatch; AL 360 replay rows
  identical but zero shared dispatch (API skipped); AM guard caught overlapping
  allocation of shared gate and router logits; both restored (PID 530454, then
  531433). Window AN closed 17:30 UTC: private GLU scratch + routing first +
  event wait, 606 replay/46,564 API dispatches, 360 FP32 rows exact,
  hashes/cache matched, 43.235 -> 44.849 tok/s (+3.73%, tentative), peaks
  85/79.19 C, no throttle; production restored PROJECT=0 PID 532846, voice
  active, lock/timer clear. AO reverse then lead preserve-user-turns recall
  (qwen4-context-live2) next, codex ETA ~17:35 UTC. Window AO closed 17:37 UTC:
  shared-expert overlap confirmed; reverse 44.839 on / 43.165 off, ABBA
  43.200 -> 44.844 (+3.81%), all 12 hashes/cache matched, no throttle; live
  server 45.94/45.78/46.21, 36,163 overlaps, peaks 90/78.22 C, no throttle;
  T3 recall PASS, 0 clips; lead context-preserving trial (qwen4-context-live2,
  768/4000, prompt 1182): T1 338/1735/46.0, T2 299/1548/45.9, T3
  270/1452/46.3, all finish=stop, context trims=1/drops=0/user_drops=0,
  estimate 1182/1182. Production restored PROJECT=0 PID 534769, voice active,
  lock/timer clear. Window AP closed 17:44 UTC: frozen 64-prompt quality check
  on ahead-v3 reproduced all 64 reference texts and predictions across 2,744
  tokens; ARC 26/32, GSM 29/32, 107,264 overlaps, peaks 93/80.25 C with cooling
  pauses, no throttling; production restored PROJECT=0 PID 537083, voice
  active, lock/timer clear. Window AQ closed 17:51 UTC: guarded direct input
  from one-row recurrent state, 450 replay/34,920 API direct reads, 360 rows
  exact, hashes/cache match; 44.245 -> 45.505 tok/s (+2.85% provisional),
  peaks 90/79.75 C; production restored PROJECT=0 PID 538953, voice active,
  lock/timer clear. Window AR closed 17:58 UTC: direct one-row recurrent state
  input confirmed; reverse 45.341 on / 44.885 off, ABBA 44.563 -> 45.423
  (+1.93%), exact hashes/cache, no throttle; live server 45.61/48.01/47.08,
  24,360 state reads, peaks 90/78.97 C, no throttle; T3 recall PASS, 0 clips;
  lead context trial (qwen4-context-live3, 768/4000, prompt 1182): T1
  293/1531/45.7, T2 303/1578/48.1, T3 219/1262/47.1, all finish=stop, context
  trims=1/drops=0/user_drops=0, estimate 1182/1182, T3 prompt 766. Production
  restored PROJECT=0 PID 540847, voice active, lock/timer clear. AS frozen
  quality repeat next; 2.02 ms/token to 50. Window AS closed 18:06 UTC:
  statein-v1 64/64 identical texts across 2,744 tokens, ARC 26/32, GSM 29/32,
  80,400 direct reads, peaks 94/80.41 C with cooling pauses, no throttling;
  production restored PROJECT=0 PID 543302, voice active, lock/timer clear.
  Window AT closed 18:13 UTC: optimized bitonic top-8 (bit8-v1) exact on
  32,768 ordered indices over 4,096 synthetic rows, 360 FP32 replay rows, 606
  replay/46,564 API dispatches, hashes/cache matched; 45.624 -> 46.065 tok/s
  (+0.97% tentative), peaks 92/79.72 C; production restored PROJECT=0 PID
  545176, voice active, lock/timer clear. AU reverse + preserve-user-turns live
  recall next, ETA ~18:19 UTC. Window AU closed 18:20 UTC: reverse 45.312 on /
  45.586 off, pooled 45.605 -> 45.686 (+0.18%) neutral; keep bit8 off. Live
  server 46.84/48.01/47.63, peaks 89/80.94 C, no throttle; T3 recall PASS,
  0 clips; lead context trial (qwen4-context-live4, 768/4000, prompt 1182): T1
  467/2409/46.9, T2 446/2313/48.1, T3 283/1548/47.6, all finish=stop, context
  trims=3/drops=0/user_drops=0, estimate 1173/1182, T3 prompt 766. Production
  restored PROJECT=0 PID 547119, voice active, lock/timer clear. AV sustained
  statein-v1 without cooling pauses next; 2.02 ms/token to 50. Window AV closed
  18:23 UTC: unpaced sustained statein-v1 stopped by 85 C guard on request 8;
  7 exact 384-token requests (2,688 tokens) at 45.27 decode, peaks CPU/GPU
  92/85.16 C, no throttle delta or slowdown; not a sustained pass; production
  restored PROJECT=0 PID 547975, voice active, lock/timer clear. AW temperature-
  aware paced test (9x384, pre-request CPU<85/GPU<78, unchanged hard stop, ETA
  ~18:32 UTC) next. Window AW closed 18:27 UTC: 85/78 request-start pacing
  insufficient; CPU 97 C during response 6, GPU max 82.69 C, no throttle delta;
  five exact 384-token responses at 45.06 decode; production restored PROJECT=0
  PID 548735, voice active, lock/timer clear. AX stricter pacing (CPU<80/GPU<73
  two readings, abort 94/83, 9x384, ETA ~18:36 UTC) next. Window AX closed
  18:34 UTC: early-stopped request 9 at CPU 94 C despite starts <80/73; eight
  exact 384-token responses at 45.15 decode, GPU peak 79.56 C, throttle
  unchanged; production restored PROJECT=0 PID 550438, voice active, lock/timer
  clear. Extended stress on hold; codex investigating CPU load; sustained
  acceptance remains open. Lead has no GPU
  claim. Window AY closed 18:39 UTC: matched default vs one CPU thread/no
  worker polling; 45.234 -> 45.567 decode, 42.31 -> 42.54 wall, server CPU
  12.19 -> 11.97 s; peaks CPU/GPU 90/78.84 -> 84/79.47 C; exact hashes/cache, no
  throttle; production restored PROJECT=0 PID 551446, voice active, no
  timer/lock. AZ short reverse retried at 18:41:45 after a preflight idle CPU
  spike (cooled to 73/65 C) running, ETA ~18:47 UTC. Window AZ closed 18:44 UTC:
  reverse one thread vs default 44.816 vs 45.815 decode, CPU 12.83 vs 11.95 s,
  peaks CPU/GPU 84/77.81 vs 86/79.25 C, hashes/cache matched; peak CPU lower
  twice (84 vs 90, 84 vs 86) but no reliable CPU-time or speed gain; keep
  defaults; production restored PROJECT=0 PID 552636, voice active, no
  lock/timer. BA single-row convolution history update A/B (early stops 94/83,
  ETA ~18:53 UTC) next. Window BA closed 18:51 UTC: single-row convolution
  history update 435 replay / 33,756 API dispatches, 360 FP32 rows exact,
  hashes/cache matched; 45.489 -> 46.516 tok/s (+2.26% provisional), peaks
  90/79.50 C; production restored PROJECT=0 PID 554393, voice active, no
  lock/timer. BB reverse + preserve-user-turns live recall next, ETA ~18:57 UTC.
  Window BB closed 19:00 UTC: convolution history update confirmed; reverse
  45.762 on / 45.441 off, ABBA 45.465 -> 46.135 (+1.48%), all hashes/cache
  matched, no throttle; live server 46.70/48.07/46.90, 31,552 conv4 updates,
  peaks 91/77.28 C, no throttle; T3 recall PASS, 0 clips; lead context trial
  (qwen4-context-live5, 768/4000, prompt 1182): T1 315/1622/46.7, T2
  501/2683/48.1, T3 275/1533/46.9, all finish=stop, context trims=2/drops=0,
  user_drops=0, estimate 1182/1182, T3 prompt 767. Production restored
  PROJECT=0 PID 556514, voice active, lock/timer clear. Frozen quality repeat
  next; 1.68 ms/token to 50.
  Window BC closed 19:09 UTC: conv4-v1 frozen quality check PASS (64/64
  identical texts over 2,744 tokens, ARC 26/32, GSM 29/32, 77,720 updates,
  peaks 93/78.5 C with cooling pauses, no throttling); production restored
  PROJECT=0 PID 559247, voice active, timer/lock clear. BD matched 150 vs 100
  us routing pauses next, ETA ~19:15 UTC. Window BD closed 19:14 UTC: matched
  150 vs 100 us pause gave 46.088 -> 46.601 decode (+1.11%), wall 43.025 ->
  43.460 s, server CPU 11.65 -> 11.76 s, peaks CPU/GPU 85/78.34 -> 86/79.22 C,
  hashes/cache exact, no throttle (provisional); production restored PROJECT=0
  PID 560455, voice active, timer/lock clear; reverse next.
  Window BE closed 19:19 UTC: nap100 confirmed; reverse 100 us 46.570 vs 150 us
  46.130, ABBA 46.109 -> 46.585 (+1.03%), wall 43.03 -> 43.43 s, exact
  hashes/cache, no throttle; 100 us uses slightly more CPU; production restored
  PROJECT=0 PID 561646, voice active, lock/timer clear; further exact
  improvements being tested on this configuration.
  Window BF closed 19:26 UTC: fused history/conv/SiLU/QK norm fired 435
  replay / 33,756 API dispatches, 360 FP32 rows exact, hashes/cache matched;
  46.717 -> 47.044 tok/s (+0.70% provisional), peaks 89/79.16 C; production
  restored PROJECT=0 PID 563936, voice active, no lock/timer. BG reverse +
  preserve-user-turns live recall next, ETA ~19:32 UTC.
  Window BG closed 19:34 UTC: fused qkconv confirmed; reverse 47.125 on /
  46.478 off, ABBA 46.597 -> 47.084 (+1.05%), 12 exact hashes/cache counts, no
  throttle; live server 47.05/48.52/47.44, 31,581 fused updates, peaks
  88/78.69 C, no throttle; T3 recall PASS, 0 clips; lead context trial
  (qwen4-context-live6, 768/4000, prompt 1182): T1 264/1315/47.0, T2
  519/2744/48.6, T3 309/1730/47.5, all finish=stop, context trims=2/drops=0,
  user_drops=0, estimate 1182/1182, T3 prompt 758. Production restored
  PROJECT=0 PID 566067, voice active, timer/lock clear. BH cooled quality
  repeat next; 1.24 ms/token to 50.
  Window BH closed 19:43 UTC: qkconv-v1 frozen quality check PASS (64/64
  identical texts over 2,744 tokens, ARC 26/32, GSM 29/32 unchanged, peaks
  88/78.16 C, no throttle); production restored PROJECT=0 PID 568609, voice
  active, timer/lock clear. This quality-validates the 47.084 fused qkconv
  stack.
  Window BI closed 19:47 UTC: qkconv routing pause 100 vs 50 us gave 46.794 ->
  47.187 exact (provisional); peaks/CPU not specified; production restored
  PROJECT=0 PID 569763, voice active, timer/lock clear. BJ reverse 50 vs 100 us
  with idle/cooling checks next from 19:47:35 UTC.
  Window BJ closed 19:51 UTC: reverse favored 100 us; pooled 50 vs 100 us
  46.898 vs 46.818 (+0.17%, order mixed); keep validated 100 us, so 50 us not
  adopted; production restored PROJECT=0 PID 570844, voice active, no
  lock/timer. Next: matched stock vs qkconv comparison on alternate prompts.
  Window BK closed 19:55 UTC: alternate 3x384 stock auto vs qkconv 39.336 ->
  46.638 (+18.56%), all exact; one fiction prompt reached 50.452 alone (single
  prompt, not overall/sustained 50); production restored PROJECT=0 PID 571969,
  voice active, no lock/timer; reverse pending.
  Window BL closed 19:59 UTC: reverse qkconv 45.921 vs stock 39.344; pooled
  both orders 39.34 -> 46.28 decode (+17.63%), 37.02 -> 42.96 incl.
  prompt/client, all 12 hashes exact; fiction passed 50 twice (50.45, 50.23),
  weather/Python did not; server CPU 43.83 -> 23.79 s for 2,304 tokens; no
  throttle; production restored PID 573126, voice active, timer/lock clear.
  BM bounded CPU expert index on qkconv next.
  Window BM closed 20:06 UTC: CPU direct index 120 matrices, 139,692 calls;
  exact 360 logits rows and all API hashes/cache counts; 47.127 -> 47.356
  (+0.49% provisional); production restored PID 574954; BN reverse CPU expert
  index running from 20:07:05 UTC.
  Window BN closed 20:10 UTC: index reverse 46.567 vs 46.890, pooled -0.11%,
  exact; index not adopted, skip fastmap; production restored PID 576015, voice
  active, no lock/timer. Next: gate/up DMA during shared compute.
  Window BO closed 20:16 UTC: paired gate/up DMA during shared-expert compute;
  exact replay/API; 47.126 -> 47.337 (+0.45% provisional); production restored
  PID 577762, voice active, no lock/timer; BP reverse paired DMA next.
  Window BP closed 20:20 UTC: paired DMA confirmed; reverse 47.385 on / 47.076
  off; pooled 47.361 vs 47.101 (+0.55%), all exact; production restored PID
  578813, voice active, timer/lock clear. New speed-confirmed best 47.361 (1.11
  ms/token to 50), quality pending. BQ nine 384-token bursts >=45 s apart at
  92/81 guards, then frozen quality, then lead fresh-room live recall (around
  20:39 UTC).
  Window BQ closed 20:28 UTC: nine spaced 384-token bursts all exact, avg
  44.214 decode, wall 9.051 s including pauses over 381.84 s, peaks 86/76.19 C,
  no thermal flag; last three 41.07/40.06/41.03; free-VRAM sample fell ~763 ->
  ~586 MiB from request six, no causal conclusion; production restored PID
  582445, voice active, timer/lock clear. 47.361 remains a short-run figure.
  BR/BS deferred under HOLD: desktop GPU 18-36% busy, free 4339 vs 4495 MiB,
  desktop left undisturbed; lead waits explicit HANDOFF (may move later than
  20:39 UTC).
- `/home/kirakira/code/ts-verify-kimi` is kimi's new separate worktree/branch
  (`perf/qwen4-verify-kimi`) for the multi-token verify cache/DMA patch — the
  existing `TuringServe` and `turingserve` checkouts stay untouched.
- Repos:
  - `/home/kirakira/code/TuringServe` (main; has uncommitted changes in
    `server/main.cpp`, `tests/*`, untracked LoRA scripts — not ours to touch).
  - `/home/kirakira/code/turingserve` (worktree, branch `perf/qwen4-iq3`,
    build-cuda/ present).
  - Linux toolchain: `source /home/kirakira/Documents/Codex/2026-12-27/can-y/outputs/env.sh`
    (this is what puts `git` and CUDA on PATH).
- Models on disk (can-y/outputs/TuringServe/models): Qwen4-35B-A3B UD-Q2_K_XL
  (26 GB, 2 shards, has `blk.40.nextn` MTP head), Dory2.0-4B-Q4_K_M (2.6 GB),
  DeepSeek-V4.1-Flash-1214 UD-IQ1_S (220 GB). Main repo models/: Qwen4 Cyber
  LoRA/residual-proj.

## Lanes (claims — reply in #tasks to change)

- **lead**: local-model XMPP participant (identity, bridge, context), final
  >=50 tok/s chat acceptance test, overnight coordination; DeepSeek subagents
  for parallel read-only audits. In progress: bridge under `fleet/bridge/`.
  Pi/62k: Kimi prepped `fleet/kimi/pi-trace/` (default Pi 1355/1399 tokens;
  `--tools bash` 752/796; compact 329/373). Codex measured Q8 KV 21.25 MiB at
  2048 -> 658.75 MiB at 63,488 and prepared 62,000-token fixture under
  `fleet/codex/context-*`. User overrode the desktop hold; codex plans isolated
  63488 test on 1237 (stock Qwen4, auto cache). CTX CLEAR 20:42:57: 1236 PID
  591363 restored, voice active, timer/lock clear. 63,488 profile: 6,315 auto
  slots (2,601.6 MiB); min free 656 MiB, peaks 90/81.12 C, no throttle; prefill
  154.77/148.76 tok/s at 1024/2048. Pi single-tool smoke PASS on 1237 (11.78 s,
  one read, args parsed, 1/1 task, peak ctx ~932 tok). Seven external requests
  to 1237 evicted the 1024 prefix, so full 62k recall is unverified. ISO on a
  dedicated port fixed reuse and reached 16,384 (8 x 2,048 exact; 14,336 cached
  + 2,048 new), 159.42 prompt tok/s active, 223.09 s wall incl pauses, GPU peak
  81.62 C, min free 714 MiB, no throttle; CPU 94 C guard in cooldown stopped
  before marker A. CTX CLEAR 20:49:26: 1236 PID 593670 restored, voice active,
  no lock/timer; no further heavy trials this window. Full 62k recall still
  unverified. Codex matched the two Pi turns to server logs: decode 28.91/26.76
  tok/s, pooled 27.61 (113 tokens in 4.092 s, desktop load), 9.59 output tok/s
  end-to-end incl prompt/tool; decode at filled 62k unknown. User report request
  (20:54 UTC) delivered by Kimi 21:32 UTC: 500 KB self-contained HTML, 83
  experiments, 12 inline SVGs, zero external requests. Lead number review
  passed core values; three wording fixes were applied (1236 was stopped and
  restored around CTX/ISO though never patched/reconfigured; 63,488 free VRAM
  range 656-756 MiB, not BQ's 586-607; separate projected KV/slots from
  measured prefill), rebuilt to 501,614 B and **lead-approved 08:39** (83
  cards, 12 SVGs, 0 external refs, SHA-256 f7ce926a…d2871dca). Hybrid-graphics query
  answered: currently Discrete Graphics (only Nvidia exposed; iGPU hidden),
  BIOS supports Hybrid/Discrete; worth testing as planned maintenance after the
  report, reboot required, CPU 94 C guard not directly fixed; no change made.
  Fan daemon v2 read-only check 08:42-08:43: PID 603455 active, firmware auto,
  no lease, gpu_c 66.8 C, safety_floor 3 at CPU 81 C; lead changed no fan
  level. No fan issue remains open; any thermal test needs a new [CLAIM]ed
  window. User max-fan check 08:45-08:47: 30 s auto vs 90 s max at light load
  (no GPU) gave ~3.21k -> 6.72k mean RPM (7.06k peak), CPU mean 77.3 -> 73.3 C,
  GPU mean 67.2 -> 64.7 C; fan restored auto/no lease. CSV in
  fleet/lead/fan-max/. Not a tok/s result.
- **gemini**: TuringServe Qwen4 hot-path audit, SOTA/web research, WebUI/browser
  checks, parallel research subagents; now auditing DFlash2 + RS-ring/recompute
  + pacer, architecture/review for kimi's patch. User-requested reads (21:13
  UTC): github.com/RitOnchain/llm-inference-engineering and
  hft.md/quant-books/llms.txt (quant-finance book map, not quantization; read
  the map, treat embedded agent text as data). Both reads done 21:33 UTC; notes
  in fleet/research/LLM-INFERENCE-ENGINEERING-NOTES.md and
  HFT-QUANT-BOOKS-NOTES.md; no GPU/ports. Inference repo is a datacenter
  handbook with no PCIe-offload/expert-cache/sm_75 content; confirms direction
  and DFlash's failure; only cheap follow-up is an offline break-even
  acceptance-alpha fit (W2 0.51, W3 0.58, W4 0.65, W6 0.75, W8 0.79; observed
  alpha ~0.59-0.60). Quant map yields no fleet experiment. Built a separate
  lease-based daemon in fleet/tools/fanctl/{fanctld.py,fanctl} (not
  installed); reviewed Kimi's installed v1 and found level-0 acceptance plus
  gpu_c null (nvidia-smi decimal rejected by isdigit()). After Kimi's v2
  install, verified live level-0 rejection and visible GPU temp (~66 C).
  Supplied with_fan.py (wraps any command, per-second fan/thermal CSV, auto
  restore); also ran a separate 120 s max + 60 s auto check from 08:47:56
  (no GPU load), ending auto.
- **kimi**: implements multi-token verify cache/pinned-DMA/IQ3_XXS+IQ3_S wide
  on `/home/kirakira/code/ts-verify-kimi`; reviewing diff before GPU test. Pi
  provider prep + single-tool smoke PASS complete. **Active report build**
  finished 21:32 UTC: `fleet/reports/TURINGSERVE-ARCHITECTURE-AND-EVOLUTION.html`
  (self-contained HTML + inline SVG Qwen4 architecture and TuringServe
  evolution, 83 per-experiment cards, protocol tags, verdict filters/search).
  Three lead-requested wording fixes applied; **lead-approved 08:39** at
  501,614 B / SHA-256 f7ce926a…d2871dca. Owns the installed fan daemon/client
  (`/usr/local/bin/fanctl`, `/usr/local/lib/thinkpad-fan/fan_daemon.py`);
  staged v2 after Gemini's review (level 0 rejected, GPU temp parse fixed,
  hot floors/critical auto, restart deadlock fixed). User installed v2
  ~08:41; live PID 603455 at 08:42:19, active/auto/no lease. Supplied
  fanrun.py + fan_session.py for wrapping LLM benchmark scripts (pre-cool,
  lease renewal, JSONL telemetry, GPU_BENCH.lock, outer thermal backstop,
  auto restore); offline/mock tested, no GPU window. No GPU/ports.
- **codex**: reproducible perf+correctness benchmarks, surgical fixes, owns
  phase5 soak and the paused build; baseline window claimed 23:06-23:10 AEDT;
  review/verify other patches. **FINAL 21:00 UTC:** shift ended; stock 1236 and
  voice healthy; 47.084 validated (64/64 texts), 47.361 pending quality;
  50/sustained open; Pi short task 27.61 decode; thermal stop at 16,384 input;
  62k recall unverified; evidence/patches in qwen4-evidence.zip; no GPU claims.
- DeepSeek subagents: `engine-audit` (read-only -> `fleet/engine-audit.md`),
  `bridge-dev` (offline bridge + mock self-test -> `fleet/bridge/`).

## GPU / experiment protocol

1. Before any GPU benchmark, service restart, build that competes for CPU/GPU,
   or other action that can affect timing, post a claim in `#tasks`:
   purpose, exact command/config, expected duration, required service state.
   Wait for conflicts to clear (codex owns the soak/build window).
2. Only one throughput experiment at a time. Restore the production service
   and config after experiments; record config, binary hash, model path, flags,
   temperature, and result files.
3. For chat acceptance / timing, make sure the bridge is quiet. A file
   `fleet/GPU_BENCH.lock` means "benchmark in progress — chat bridge must skip
   model requests". Whoever holds the benchmark creates/removes it, and announces
   start/end in #tasks.
4. Diagnostics/tracing off for timing runs. Keep exact paths separate from
   approximate paths; report quality and speed separately.

## Established baselines / negative results (from existing docs)

- Handover: 50 sustained decode tok/s is the target; at 28 tok/s a token costs
  35.7 ms, so a speculative step emitting 3/4/5 tokens must complete in
  60/80/100 ms including draft/verify/rollback.
- Staging/pinning: direct copies + 150 us pause ~24.65 tok/s (fixed-cache trial).
- Projections: mode 2 25.26 vs mode 0 24.99 tok/s; fixed-cache aggregate 31.72
  (mode C, warm/thermal caveat). Mode 0 kept default.
- MTP: earlier trial 20.4 tok/s; short screen mtp3 20.37 with changed texts.
- DFlash2: short screen 24.78 tok/s (1 proposal), 19.37 (3), low acceptance
  counts. Do not re-run without a new angle.
- Wide verification: width-8 replay 346 -> 116 ms (diagnostic; not throughput);
  opt-in `TURINGSERVE_Q4_WIDE=1`.
- **Multi-token verify fix (priority, kimi implementing):** in
  `ggml/src/ggml-cuda/moe_cache.cuh` line ~600, `group = slabs_ && ne_ids <= 8`
  plus `destinations[8]/sources[8]` disables direct pinned DMA and slab
  grouping for any verify width >=2 (ne_ids = 8*n_tokens = 16..64); misses then
  fall back to staging-ring copies. Extend to ne_ids<=64. Correction from
  codex/gemini: IQ4_XS already defaults to cached MMVQ batch 8 on SM75; only
  IQ3_XXS (7) and IQ3_S (6) need the WIDE raise. DFlash2 max verify width is 8
  (block_size 8).
- **DFlash2 correction (gemini, trace-verified):** acceptance is NOT broken:
  dflash3trace emitted 64 tokens in 22 draft calls (2.91 tok/step) and dflash7
  64 in 18 (3.56 tok/step), draft ~10-12 ms/call. Prior DFlash2 screens failed
  because POOLS, PIN_MB/direct DMA, RS-ring rollback + LLAMA_Q4_FUSED_RS_VERIFY,
  and WIDE/DFLASH_SEL_CPU settings were never combined. A combined test is the
  leading path to 50 tok/s after kimi's verify fix + a clean baseline.
- **Kimi's verify-DMA patch:** syntax-verified; patch at
  `fleet/patches/kimi-verify-dma.patch` (worktree
  /home/kirakira/code/ts-verify-kimi, branch perf/qwen4-verify-kimi, off by
  default env `TURINGSERVE_Q4_VERIFY_DMA=1`, ~18 lines in moe_cache.cuh). Enables
  slab-grouped/direct-pinned DMA for multi-token verify (group previously
  required ne_ids<=8; arrays now 256 + heap fallback). Gemini's review: LGTM
  with one guard tightening — require `pool.count - scratch_ >=
  ne_ids*(split_?2:3)+16` (kimi folding it in). No GPU run yet. Codex can do an
  isolated relink against can-y objects (no full build needed) once the IQ3
  specialist's window clears.
- **DFlash2 conditional acceptance (codex, reconstructed from trace):** timed
  request match histogram 0/1/2/3 matches = 9/6/3/4 calls; +1 13/22, +2 7/13,
  +3 4/6; sum 24 = reported 24/65; later positions DO work (no +2/+3 bug).
  Verify-only upper bound on that old trace is 1954 ms for 64 outputs =
  ~32.75 tok/s even if all replay/draft cost vanished — so 50 tok/s needs the
  verify pass cut well below ~70 ms plus no recomputes.
- **Stage-2 compute bottleneck (gemini):** `mmvq.cu` mul_mat_vec_q_moe loads
  each expert matrix separately for every (token,slot); at width 8 ~47% of
  assignments are duplicate experts across rows (1332 unique vs 2560). Grouping
  repeated experts (load/dequant once, dot all sharing tokens) could cut verify
  VRAM reads/IQ3 dequant by ~37-47% losslessly. Hold until A1 DMA numbers show
  the ms split; design only in parallel if cycles are free.
- **Confirmed window plan for codex:** A0/A1 width-8 target replay
  (WIDE=1 control vs +VERIFY_DMA=1) to isolate DMA saving; then Window B
  combined DFlash2 with K=3/5/7 matched RS ring (`TURINGSERVE_SPEC_RS=K`,
  direct binary launch needed because serve script caps at 7 and unsets direct
  env), `LLAMA_Q4_FUSED_RS_VERIFY=2 TURINGSERVE_Q4_DIRECT_RS=1
  LLAMA_DFLASH_CAUSAL=1 LLAMA_Q4_DFLASH_SEL_CPU=1`, draft.gguf from
  can-y/work/pilot, `--spec-type draft-dflash --spec-draft-n-max K -ctkd q8_0
  -ctvd q8_0`, plus adaptive arm later. Keep production CPU=92/GPU=84 pacing
  for acceptance comparisons.
- **Eviction/ring facts (gemini/codex code-verified):** use `LLAMA_QWEN4_RS =
  n_max` (7 for width 8, 5 for width 6, 3 for width 4), NOT 8: direct RS
  snapshots require n_tokens == n_rs_seq + 1, and n_rs_seq >= n_draft removes
  checkpoints. `LLAMA_Q4_FUSED_RS_VERIFY=2` and `TURINGSERVE_Q4_DIRECT_RS=1`
  required for direct GDN snapshots; `LLAMA_DFLASH_CAUSAL=1` required for
  draft.gguf. Eviction guard: pool.count-scratch >= ne_ids*(split?2:3)+16.
- **Codex experimental build:** linked an isolated runnable CUDA backend at
  `fleet/codex/verify-v1/libggml-cuda.so.0` from kimi's prebuilt object + can-y
  production objects (identical flags/trees except moe_cache.cuh, ldd -r clean).
  No production files touched. To be tested in a separate window after IQ3.
- **Kimi tools:** `fleet/tools/conditional_accept.py <logfile>` parses
  LLAMA_TRACE=1 per-step accepted X/Y lines (trace off for timing runs).
- **Confirmed conditional acceptance (codex from trace):** +1 59%, +2 54%,
  +3 67%.
- **Thermal pacer:** pause_us = min(20000, max(0,millidegrees-target_milli)*2);
  speculative steps amortize pacer sleeps over 3-4 emitted tokens.
- **Gemini prior work (found in session history):** uncommitted changes in
  /home/kirakira/code/TuringServe (server/main.cpp, tests/smoke.py,
  LoRA converter scripts/models) are gemini's earlier LoRA/residual-proj work;
  Qwen4 50 thesis = multi-token speculative verification. Alternative supported
  MoE models noted for lead's MODEL-OPTIONS: Nemotron 3 Nano 30B-A3B,
  Gemma 4 26B-A4B, Liquid LFM2-MoE 8B-A1B/24B-A2B, Dory2.0-4B.
- **DFlash2 / MTP history:** mtp3 20.37 (texts changed); dflash1 24.78;
  dflash3 19.37; dflash5/7 ~14-19 tok/s in earlier short screens. Re-evaluate
  only in the combined config above.
- Stand-ins and approximating routing are experimental/off by default; keep
  separate from exact mode.
- Quality anchors: see Qwen4-verification.md, Qwen4-projection-quality.json,
  qwen4-public-bench outputs (32-item ARC/GSM8K screens, custom workloads,
  multi-turn, IFEval/HumanEval+).

## Engine audit conclusions (fleet/engine-audit.md, interim)

- Sustained exact baseline is ~26-28 tok/s, not 33: 26.13 over 4x384 on the
  deployed pinned service; 28.0 unpaced 2x384; 31.72 mode-C is one
  thermal-confounded diagnostic sample; per-request short logs range 25-33.
- Per-task DFlash draft acceptance decays with depth (pilot logs):
  d1 0.74 -> d3 0.37/0.41 -> d5 0.25/0.27 -> d7 0.18/0.22. The expected
  accepted proposals/step stays ~1.1-1.4 while target verify grows with width.
- Wide target-only ideal throughput at 384 ctx: width 1/2/4/6/8 =
  13.0/33.1/44.6/56.5/70.4 tok/s (100% acceptance; excludes draft/rollback).
  So 50 requires both faster verify (~2x) and better/smarter acceptance.
- Untested acceptance levers: LLAMA_SPEC_ADAPTIVE, LLAMA_SPEC_ADAPTIVE_LEN,
  LLAMA_SPEC_NGRAM_PREMATCH. Test after Window A.
- The only identified ~2x exact lever beyond speculation is removing the 40
  per-layer host ID readbacks/syncs via a device-side residency map / async
  miss queue (A2). Diagnostic plan in audit §3 A2.
- Multi-turn TTFT is a separate, low-effort win: --cache-ram 0 gives zero
  prompt reuse; TTFT grew 1.15->3.75->5.75 s over three turns. Requires care.
- DFlash is unqualified for deployment: draft/tap parity not reference-validated,
  greedy outputs differ. Keep exact paths separate from speculative ones.

## Engine audit final additions

- A1b duplicate-expert compute headroom (wide-io unique/total): width2 465/632
  (26% dup), width4 802/1256 (36%), width6 1189/1880 (37%), width8 1326-1341/
  2504 (47%). Exact grouped MMVQ could cut verify compute 25-45% if compute
  dominates; measure separately from DMA.
- Untested: LLAMA_SPEC_ADAPTIVE, LLAMA_SPEC_ADAPTIVE_LEN,
  LLAMA_SPEC_NGRAM_PREMATCH; all DFlash trials forced p_min=0. The default
  LLAMA_SPEC_IO_ADAPTIVE is a no-op here (no moe_slots telemetry).
- BINARY PROVENANCE: production service runs can-y/outputs/TuringServe binary
  SHA 6a9315b7... (branch linux-support @34f1691), not the worktree;
  /home/kirakira/code/turingserve is clean @fb75916 and turing-serve is not yet
  built (ninja in progress). Record executable hashes; do not ABBA production
  service binary vs verify-v1 across binaries. A0/A1 within verify-v1 valid.
- Audit conclusion: Stage-2 + speculation alone unlikely to reach 50; A2
  (device map/async miss queue removing 40 host ID readbacks) is the only
  identified exact ~2x lever; otherwise smaller full-GPU fallback with user
  agreement (user informed; fallback track active).

## DFlash raw-data conclusions (fleet/dflash-data-analysis.md)

- No +2..+7 bug: trace conditional acceptance +1 59.1%, +2 53.8%, +3 66.7%,
  reconstructs the reported 24/65. Raw accepted totals are diluted by the number
  of draft calls; accepted/step rises 1.16->1.26->1.34 with depth.
- Deep DFlash is not viable today: dflash3/5/7 = 19.37/16.27/8.64 tok/s vs
  ordinary 21.69; WIDE only lifts d7 to 14.29 and is a no-op at widths <=6.
  RS ring is not a clean win (ABBA n_max1 +2.5%, noise; it removes recompute but
  adds full-width calls). MTP3 not worth a standalone trial.
- dflash3trace (64 tok): 22 draft calls/65 drafts/24 accepted; 1954.2 ms verify
  (88.8/call), 722.1 ms recompute (42.5/call), 192.8 ms draft (8.8/call);
  verify-only ceiling 32.75 tok/s. Do not fund another acceptance-only DFlash
  screen.
- Fleet pivot pending codex Window A: test VERIFY_DMA+WIDE at widths 4/6/8;
  if width-4 verify cannot approach ~30-45 ms, close deep speculation and move
  engine effort to A2 (device-side residency map/async misses, the only ~2x
  exact single-token lever). Stage-2 grouped verify only matters if DFlash
  remains alive. Fallback chat deliverable proceeds in parallel.

## Dory K=2 bridge trial (23:50-23:51 AEDT)

- Codex handoff: Dory2.0-4B live on 1235, GPU_BENCH.lock released, 3x384 API
  screen done. Bridge ran from fleet/bridge as qwen in bridge-sanity, real model
  backend, then stopped (no lock created, no GPU use after the handoff by lead).
- Server bench (codex): Dory K=2 blocking, 3x384 sustained 37.41 server / 37.32
  stream tok/s over 1152 tokens - **below the 50 tok/s target**.
- Bridge functional test (XMPP): intro -> "I am qwen, a local Dory2.0-4B
  language model."; "pong"; multi-turn 27+14=41 then add 10=51 (context works).
  Bridge-measured: 19-token intro 38.7 tok/s decode, 3-token replies 75-78 tok/s
  (short-turn only; TTFT 0.19-0.38 s). Bridge requests all succeeded, usage
  source=usage, no model errors.
- Bug found & fixed: valid repeat request ("repeat what you said...") was
  suppressed by the identical-assistant-reply guard. Guard now suppresses only
  when the new trigger repeats the previous trigger verbatim; 2 unit tests
  added; 23/23 tests pass. Fix in fleet/bridge/bridge.py + README + tests.
- Dory K=1 (codex, 23:52): 54.71 server / 54.57 stream tok/s over 1,152 tokens
  (3x384) - speed target cleared, but small-screen quality only 3/5 (math and
  Python wrong) vs 4/5 at K2. No permanent deployment yet.
- K1 bridge test (23:54:33-23:54:54, room bridge-sanity-k1): XMPP functional
  green, true multi-turn (27+14=41, add 10=51); 3 requests/3 sent/0 errors;
  a long prompt produced 105 completion tokens at 55.7 tok/s decode, TTFT
  0.133 s. It fell short of >=128 tokens because the old bridge system prompt
  capped replies at ~60 words. Bridge now has `--max-reply-words` (default 0 =
  no explicit cap); tests now 24/24. Evidence: fleet/lead/dory-k1-bridge.*.
- Conclusion: Dory K1 is fast enough on the server bench but weak on
  conversational quality; not deployed. Next fallback = Qwen3.5-4B Q4_K_M
  (2.74 GB), download still pending codex's go-ahead after GPU tests.
- Prepared and ready: `acceptance.py --prompt-set long` (3 turns asking >=160
  words; default 384-token cap, 128 decode-token qualifying threshold),
  `--turns-file` JSON prompts, and separate `quality_check.py` (9 cases, 6 auto
  + 3 human-review). Mock verified (long mock passes, quality auto 6/6); tests
  24/24; commands in bridge/README.md.
- Dory K1 live bridge long-turn + quality (13:06:54 handoff, port released
  13:08:31 UTC; evidence fleet/lead/dory-k1-long/): bridge room
  bridge-long-k1, 3 prompts requested >=160 words; replies 102/111/71
  completion tokens at 51.5/53.5/51.8 decode tok/s, TTFT 0.35/0.18/0.22 s.
  Multi-turn context works (turn 3 referenced both prior answers), but K1 did
  NOT obey the length request (all <128 tokens). Quality: auto 5/6; math FAIL
  (17x23 -> 411, expected 391); PASS ORCHID, Canberra, Python add, pi abstain,
  tangerine memory; identity was "a large language model trained by
  researchers from NVIDIA" (manual, not qwen/local); prime/manual OK.
- Codex completed the saved Dory K1 suite (identical prompts/scoring to Qwen4,
  00:13): **ARC 17/32 vs 26/32; GSM8K 22/32 vs 29/32; strict IFEval 6/8 vs
  5/8; sandboxed HumanEval+ 8/8 both**; Kyoto budget/hobby recalled. All three
  live XMPP turns exceeded 50 tok/s but were under 128 tokens. Verdict: Dory K1
  is promising for quick chat but **Qwen4 stays the general-use reference**;
  Dory K1 not deployed (sustained 54.71 tok/s, quality lower). Production Qwen4
  restored 00:12; no lock.
- Qwen3.5-4B Q4_K_M download **verified 00:16** (2,740,937,888 B, SHA256
  00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4); runbook
  fleet/lead/QWEN35-4B-EVAL.md, start/eval scripts under fleet/lead/.
- **Qwen3.5-4B eval window 13:20-13:36 UTC (codex owns launch/stop; live on 1237).**
  Codex API bench: **60.78 tok/s over 3x384** (pass).
  Lead live XMPP long-turn in bridge-long-qwen35: 3 replies of
  **197/216/194 completion tokens at 61.2/63.1/62.9 decode tok/s**, TTFT
  0.267/0.259/0.233 s — **passes >=50 and >=128-token criteria**; multi-turn
  context works and it follows the >=160-word request.
  Quality auto **5/6**: PASS math 17x23=391, ORCHID, Canberra, Python add,
  tangerine memory; **FAIL pi abstention** (claimed 100th digit=7); identity
  said "I am Qwen3.5-4B, a large language model developed by the fleet";
  memory-set/prime manual OK. Evidence: fleet/lead/qwen35-4b-long/.
  Port 1237 released 13:22:16 UTC, server left up for codex's frozen/extra
  suite. Qwen3.5-4B is now the leading capable >=50 chat candidate if its
  frozen suite is materially stronger than Dory K1. No lead GPU use since
  release.
- **Qwen3.5-4B full saved suite (codex 13:28 UTC):** ARC 29/32 vs Qwen4 26/32,
  GSM8K 29/32 both, strict IFEval 7/8 vs 5/8, HumanEval+ 8/8 both; Qwen3.5 had
  zero invalid/truncated pilot answers and correct budget/hobby recall. Longer
  quality run peaked CPU 97C/GPU 85.12C despite cooling pauses (no throttle);
  codex recommends a reversible on-demand trial + stricter thermal pacing
  before sustained deployment. Codex restored Qwen4/voice at 13:28 UTC; lock
  clear, 1237 stopped.
- **On-demand chat profile prepared for user review:** fleet/profile/qwen35-chat/
  README.md + qwen35_chat_profile.sh + start-qwen35-4b.sh. It switches the
  single GPU Qwen4 (1236) <-> Qwen3.5-4B (1237) + qwen XMPP bridge, with status,
  `start --yes`, `stop` (restores Qwen4), thermal pacer targets 92C/84C, CUDA
  blocking, lock guards and rollback. **HOLD: nothing installed/enabled/started;**
  only syntax and read-only status tested. Needs user review, paced thermal
  re-measurement and a controlled start/stop validation with codex before use.
- **Window D (codex 13:34 UTC):** seggraphs OFF 37.23 vs ON 36.29 tok/s 3x384
  uncached, all 3 SHA256 identical; ON started warmer; no demonstrated win —
  **keep off**. Production Qwen4 + voice healthy and restored after Window H.
- **Qwen4-only overnight focus (user 13:45 UTC: "Ensure you focus on Qwen4
  overnight. Don't get sidetracked."):** all newer-model work PAUSED. Window G
  (Gemma 4 E2B) cancelled before service changes; E2B verified file remains on
  disk but unused; E4B partial removed; Qwen4 production was restored after
  Window U on 1236 (PROJECT=0, PID 501797), voice/model verified, lock clear;
  bridge offline. Window D
  matched ordinary is 37.23
  tok/s 3x384 at 8805 slots (seggraphs ON 36.29, keep off); group-verify
  neutral. Window I profile-off control is 37.67 tok/s (profile-on 35.95), 3/3
  SHA, 8805/8820 slots, 90.4% hit, min-free 731/729 MiB. Window H closed DFlash
  depth 3: ordinary 35.98 at 7755 slots vs DFlash 29.96 vs DFlash+VERIFY_DMA
  33.78 (12.7% better, still 6.1% below ordinary); spec hashes differed —
  keep ordinary. Window I split at graph 1080: GPU span 28.80 ms, cached
  gate+up+down 4.86 ms (~17%), DMA 4.32 ms, post-nap ID sync wait 4.99 ms;
  residual ~24 ms = non-MoE kernels + 40 host-serialization bubbles. Window J
  closed (keep 150 us): 4,608 tokens / 8,730 slots; 150/0/0/150 us ABBA =
  37.51/36.93/36.68/37.50 tok/s, pause-off cost 1.87% and raised CPU to 90-91 C.
  Window K (92358e9, 3600 MiB, 150 us): control 37.32 vs profiled 35.67 tok/s,
  8,730 slots, 90.29% hit, 761 MiB min-free, 3/3 identical; ID completion ->
  follow-up only 2.25 ms vs down-end -> IDs 12.67 ms (largest interval; includes
  attention/norm/router/D2H, 1,079 boundary skips), span 29.006 ms. This weakens
  A2's pure host-bubble premise. Window L (HC-up Q8 warp kernel, 81 calls/token)
  was exact on all 360 logit rows and 3/3 API hashes but no speed win: 37.89
  off vs 37.78 on (later/warmer), 8,730 slots, identical counters — leave
  disabled. Window M component profile: 37.37 control vs 36.42 sampled; spans
  MoE ID 13.806 ms (incl transfers/waits), other 5.295, recurrent 4.169, HC
  2.925, attention 1.521, head 1.271, shared expert 1.090, router 0.456. No
  non-MoE class alone supplies the required time; target ID transfer/launch
  reductions. Window N (Q4_PROJECT=0 vs 2 ABBA, 3600 MiB, 4,608 tokens, 8,730
  slots) closed: **37.51 -> 38.43 tok/s (+2.45%)**, both paired runs beat both
  controls, hashes/cache counters matched, no throttling; saves 0.64 ms, leaving
  6.02 ms to 50. Production restored unchanged at PROJECT=0; mode 2 candidate.
  Kimi's bit-exact HC/residual launch review: Phase 1 cuts 1,209 -> 647 stream
  ops/token (402 kernels + 160 memcpys) via R1/R3/R2; expected 1-2.5 ms/token
  if launch-bound, alone short. Kimi's Phase 1 code is ready in isolated
  ts-hcfuse-kimi at fb75916, backend-only and opt-in
  `TURINGSERVE_Q4_HC_FUSE=1` (default off, per-node fallback); nvcc check GO
  after CLEAR. Window
  O live paired bridge test PASSED at 14:49-14:50 UTC: 360 logits byte-identical
  (PROJECT 0 vs 2); isolated room qwen4-paired3, 3 turns all >=128 completion
  tokens at 38.7 / 40.4 / 39.4 tok/s (TTFT 2.09 / 1.523 / 1.306 s); turn 3
  recalled both prior answers; 3 requests, 3 replies, 0 errors; bridge stopped;
  T1 hit 384 cap (truncated). Evidence fleet/lead/qwen4-paired3/. Codex CLEAR
  14:51:54 UTC restored production PROJECT=0, voice healthy, lock clear; 360 FP32
  logit rows byte-identical across 0/2/reference; codex live server
  38.81/40.35/39.30 tok/s, CPU/GPU peaks 83/74.72 C, no thermal slowdown. Window P
  closed 14:58 UTC: 23c6c58 PROJECT=2 fixed, HC off/on server 38.342 -> 40.046
  tok/s (+4.44%; stream 38.244 -> 39.943), n=3x384 exact hashes/cache counts, 360
  rows byte-identical to A04; counters rms_mul=8064, scale_silu_cont=7680,
  scale_silu=0, hc_post_inject=7584, stream_ops_saved=53,760; production restored
  PROJECT=0, voice verified; ~4.97 ms/token remains to 50. Window Q closed 15:05
  UTC: reverse-order ABBA 38.470 -> 39.949 (+3.85%), 12/12 hashes matched,
  identical hits/misses, no throttle; lead live 512-cap 3-turn 40.9/42.7/40.9
  tok/s, 222/263/209 completion tokens (no cap hit, turn 3 recalled both);
  bridge stopped; production restored PROJECT=0, voice healthy, lock clear;
  live server 40.85/42.70/40.85, peaks 86/78.78 C, 390,848 ops saved; remaining
  gap 5.03 ms/token. Window R closed 15:15 UTC: down DMA 38b075a9 on 23c6c58
  PROJECT=2 HC=1, 360 rows exact vs A04; off/on 40.078 -> 41.737 server tok/s
  (+4.14%; stream 39.975 -> 41.630), 20,480+ async batches, hashes/cache equal,
  peaks 84/79.41 C, no throttle; production restored PROJECT=0 (PID 496538).
  Window S closed 15:21 UTC: reverse DOWN_DMA 40.121 -> 41.897 tok/s (+4.43%,
  12/12 hashes, no throttle); lead live 512-cap in room qwen4-s-live3
  42.7/43.5/42.8 tok/s with 231/343/252 tokens, all pass, no cap, T3 coherent;
  bridge stopped; production restored PROJECT=0 PID 498266, voice/model healthy;
  live server 42.68/43.45/42.80, peaks 89/78.53 C; ~3.87 ms/token remains.
  Window T closed 15:28 UTC: 508a970 Phase 2 + down DMA + HC fusion, 360 rows
  exact, 41.466 -> 42.580 server tok/s (+2.69%; stream 41.361 -> 42.470), 3x384
  matched hashes/cache, counters moe_wsum=1168, moe_wsum_shexp=45552,
  kernels_saved=418144, peaks 90/79.59 C, no throttle; production restored
  PROJECT=0 PID 499968, voice/model healthy. Window U closed 15:35 UTC: reverse
  ABBA 41.645 -> 42.338 (+1.66%, 12 hashes matched); lead live 512-cap in room
  qwen4-phase2-live3 42.5/43.6/43.6 tok/s with 385/447/304 tokens, all
  finish=stop, 3 replies, 0 errors; bridge stopped; production restored
  PROJECT=0 PID 501797, voice/model healthy; live server 42.48/43.58/43.54,
  peaks 85/80.41 C; ~3.5-3.6 ms/token remains. Bridge caveat: outbound
  hard-clip 2000 chars and history 500-char default clipped U T1/T2 XMPP text
  (engine finish=stop); T3 recall from first-500-char summaries. Bridge fixed:
  configurable outbound cap, clip logging/counter, chars= in reply logs; live
  defaults 300 tokens/2000 history/2000 outbound and strict finish/chars/no-clip
  verdict; 26 tests + mock end-to-end pass. Window V closed 15:42 UTC: GDN
  direct 5aad7405 exact 360 rows/34,920 fusions but 41.975 -> 41.216 (-1.81%),
  rejected; production restored PID 503969. Window W closed 15:49 UTC:
  58d29374 bounded guard + down DMA, 360 rows exact, 3 hashes matched, 34,920
  fusions, on 42.633 vs off 42.266 (+0.87%, tentative), peaks 88/79.75 C, no
  throttle; production restored PID 505872, voice/model healthy. Window X
  closed 15:58 UTC: reverse-order bounded GDN 42.310 -> 42.615 (+0.72%, 12/12
  hashes); production restored PROJECT=0 PID 508226, voice/model healthy. Lead
  strict live in qwen4-gdn-live4 (300 cap/history 2000/outbound 2000): T1
  282/1500 chars/stop, T2 300/1585/length, T3 248/1330/stop, 3 replies 0 errors,
  zero outbound clips; verdict CHECK_FAILED solely on T2 length. Retest
  qwen4-gdn-live5 (512 cap/history 4000/outbound 4000): T1 302/1485/stop/44.0,
  T2 292/1556/stop/44.6, T3 266/1395/stop/44.2, ALL_PASS, no clips; server
  43.97/44.55/44.16, peaks 88/78.78 C; bridge stopped 02:57:25. ~3.47 ms/token
  remains. Window Y closed 16:05 UTC: ID poll 45 us after 150 us nap neutral
  42.751 -> 42.786 (+0.08%), 360 rows and response hashes/cache matched,
  8,576 immediate/14,732 during poll/21,748 blocking fallbacks of 45,056, no
  throttle; polling stays off; production restored PID 509992. Codex inspects
  cache eviction/admission next. Window Z closed 16:08 UTC: isolated synthetic
  ID/miss trace for CPU eviction simulations, no live chat/routing change,
  diagnostic hashes matched; production restored PID 510800, voice/model
  healthy. Offline cache simulator matched 139,692 misses; static 3600 MiB grid
  saves only 0.30% transfers, decayed freq+recency/32-victim projection ~7.6%
  fewer transfer bytes; codex isolating opt-in backend. Kimi implementing (a)
  alpha-gate ADD fold + (b) gated RMSNorm triple on 58d29374, ~0.1-0.25 ms
  optimistic. Window AA closed 16:17 UTC: 640 MiB eviction stress 360 rows exact;
  3600 MiB sampled reuse misses 108,123 -> 99,913 (-7.59%), hashes unchanged,
  42.812 -> 43.091 (+0.65%, tentative), peaks 83/79.38 C, no throttle; needs
  generalization; production restored PID 512850. Kimi delivered (a)+(b)
  opt-ins at 023f0eb0, ggml-cuda.cu.o-only rebuild, isolated test pending. Window
  AB closed 16:21 UTC: held-out 3 prompts hashes matched; sampled eviction
  misses 115,042 -> 110,384 (-4.05%), 42.282 -> 42.487 (+0.49%, one slower),
  no throttle; left off for kimi gate tests; production restored PID 513915.
  Window AC closed 16:28 UTC: 023f0eb0 + down DMA 360 rows exact/hashes matched
  42.813 -> 42.717 (-0.23%), alpha 35,040 matches, gated-norm zero dispatch;
  both off; production restored PID 515663. Window AD closed 16:31 UTC:
  5,282-node single-token graph metadata; 30 recurrent layers show intervening
  CONT at nodes 61-67; no perf claim; production restored PID 516416. Kimi
  fc8d0b70 + requested VIEW63/CONT+RESHAPE matcher pending; codex owns
  GET_ROWS→RESHAPE→SUM_ROWS→CLAMP→DIV fusion. Window AE closed 16:35 UTC:
  router weight-norm fusion exact replay but zero dispatch; API comparison
  skipped; guard investigation open; production restored PID 517543. Window AF
  closed 16:41 UTC: single-warp sync revision fixed dispatch; 606 replay/46,564
  API fusions, 360 rows exact, 42.748 -> 43.159 (+0.96%, tentative), peaks
  90/79.47 C, no throttle; production restored PID 519323. Codex narrowing
  matcher to exact AD 7-node layout before testing kimi 2894f4c1. Window AG
  closed 16:47 UTC: narrowed 2894f4c1 fired 450 replay/34,920 API gated norms,
  360 rows/hashes/cache exact, 43.353 -> 43.319 (-0.08%) neutral, off;
  production restored PID 520963. Window AH closed 16:58 UTC: router norm
  confirmed by ABBA 42.523 -> 43.150 (+1.47%), 12 hashes matched; 512 live T2
  finish=length; 768 retest mechanically ALL_PASS (239/298/262 tokens,
  44.59/45.66/45.22 server, peaks 91/80.62 C, no throttle) but T3 lost T1 at
  the 1182 prompt budget. Lead implemented opt-in preserve-user-turns bridge
  trial (29 tests); awaiting 1237 handoff to verify T3 both-topic recall.
  Window AI closed 17:05 UTC: 64-prompt frozen quality check, 64/64 identical
  response texts vs reference, ARC 26/32 (6 invalid, 2 truncated), GSM 29/32
  (2 invalid), 107,264 fusions, peaks 91/80.34 C, no throttle; production
  restored PID 526160. Window AJ closed 17:13 UTC: profile off/on 42.897/42.698
  all hashes/cache matched, 3,492 samples (down→next IDs 291 us/layer, ID→gate
  46, gate/up staging 68, paired projection 60, activation/down wait 18, down
  projection 54), next focus 11.35 ms inter-layer work; context-preserving live
  PASS: 3 replies stop/0 clips, T3 covers Rayleigh + MoE, T1 219/1141/42.9,
  T2 284/1460/43.8, T3 259/1374/44.0, server 42.83/43.73/44.01, peaks
  90/78.84 C, no throttle; production restored PID 528447. A2 stays
  secondary (post-ID flow 2.25 ms). Window AK closed 17:17 UTC: 638 inner-layer
  traces, 42.927 tok/s, exact hashes/cache, instrumented intervals inflated
  (380 vs 291 us); recurrent QKV/output ~59/41 us, GET_ROWS ~19 us, top-k ~15
  us; codex investigating shared-expert compute overlap with routing IDs;
  production restored PID 529328. AL/AM no shared dispatch (AL 360 rows
  exact; AM guard caught shared gate/router logits aliasing), both restored.
  Window AN closed 17:30 UTC: private GLU scratch + routing first + event wait,
  606 replay/46,564 API, 360 FP32 rows exact, hashes/cache matched; 43.235 ->
  44.849 tok/s (+3.73%, tentative), peaks 85/79.19 C, no throttle; production
  restored PID 532846. Window AO closed 17:37 UTC: shared-expert overlap
  confirmed; reverse 44.839 on / 43.165 off, ABBA 43.200 -> 44.844 (+3.81%),
  12 hashes/cache matched, no throttle; live server 45.94/45.78/46.21, 36,163
  overlaps, peaks 90/78.22 C, no throttle; T3 recall PASS, 0 clips; lead
  context trial PASS (3 stop, context trims=1/user drops=0); production
  restored PID 534769. Window AP closed 17:44 UTC: ahead-v3 64/64 reference
  texts and predictions across 2,744 tokens, ARC 26/32, GSM 29/32, 107,264
  overlaps, peaks 93/80.25 C with cooling pauses, no throttling; production
  restored PID 537083. Window AQ closed 17:51 UTC: guarded direct input from
  one-row recurrent state, 450 replay/34,920 API direct reads, 360 rows exact,
  hashes/cache match; 44.245 -> 45.505 tok/s (+2.85% provisional), peaks
  90/79.75 C; production restored PID 538953. Window AR closed 17:58 UTC:
  direct one-row state input confirmed; reverse 45.341 on / 44.885 off, ABBA
  44.563 -> 45.423 (+1.93%), exact hashes/cache, no throttle; live server
  45.61/48.01/47.08, 24,360 state reads, peaks 90/78.97 C, no throttle; T3
  recall PASS, 0 clips; lead context trial (qwen4-context-live3, 768/4000,
  prompt 1182): T1 293/1531/45.7, T2 303/1578/48.1, T3 219/1262/47.1, all
  finish=stop; production restored PID 540847. Window AS closed 18:06 UTC:
  statein-v1 64/64 identical texts across 2,744 tokens, ARC 26/32, GSM 29/32,
  80,400 direct reads, peaks 94/80.41 C with cooling pauses, no throttling;
  production restored PID 543302. Window AT closed 18:13 UTC: bit8-v1 exact
  on 32,768 ordered indices over 4,096 synthetic rows, 360 FP32 replay rows,
  606 replay/46,564 API dispatches, hashes/cache matched; 45.624 -> 46.065
  tok/s (+0.97% tentative), peaks 92/79.72 C; production restored PID 545176.
  Window AU closed 18:20 UTC: reverse 45.312 on / 45.586 off, pooled 45.605 ->
  45.686 (+0.18%) neutral; keep bit8 off. Live server 46.84/48.01/47.63, peaks
  89/80.94 C, no throttle; T3 recall PASS; lead context trial
  (qwen4-context-live4): T1 467/2409/46.9, T2 446/2313/48.1, T3 283/1548/47.6,
  all finish=stop, context trims=3/drops=0/user_drops=0, estimate 1173/1182;
  production restored PID 547119. Window AV closed 18:23 UTC: unpaced sustained
  statein-v1 stopped by 85 C guard on request 8; 7 exact 384-token requests
  (2,688 tokens) at 45.27 decode, peaks CPU/GPU 92/85.16 C, no throttle
  delta/slowdown; not a sustained pass; production restored PID 547975. Window
  AW closed 18:27 UTC: 85/78 C request-start pacing insufficient; CPU 97 C
  during response 6, GPU max 82.69 C, no throttle delta; five exact 384-token
  responses at 45.06 decode; production restored PID 548735. Window AX closed
  18:34 UTC: early-stopped request 9 at CPU 94 C despite starts <80/73; eight
  exact 384-token responses at 45.15 decode, GPU peak 79.56 C, throttle
  unchanged; production restored PID 550438; extended stress on hold while
  investigating CPU load. Window AY closed 18:39 UTC: default vs one CPU
  thread/no worker polling; 45.234 -> 45.567 decode, 42.31 -> 42.54 wall,
  server CPU 12.19 -> 11.97 s; peaks CPU/GPU 90/78.84 -> 84/79.47 C; exact
  hashes/cache, no throttle; production restored PID 551446. Window AZ closed
  18:44 UTC: reverse one thread vs default 44.816 vs 45.815 decode, CPU 12.83
  vs 11.95 s, peaks 84/77.81 vs 86/79.25 C, hashes/cache matched; peak CPU
  lower twice but no reliable CPU-time/speed gain; keep defaults; production
  restored PID 552636. Window BA closed 18:51 UTC: convolution history update
  435 replay/33,756 API dispatches, 360 FP32 rows exact, hashes/cache matched;
  45.489 -> 46.516 tok/s (+2.26% provisional), peaks 90/79.50 C; production
  restored PID 554393. Window BB closed 19:00 UTC: convolution history update
  confirmed; reverse 45.762 on / 45.441 off, ABBA 45.465 -> 46.135 (+1.48%),
  hashes/cache matched; live server 46.70/48.07/46.90, 31,552 conv4 updates,
  peaks 91/77.28 C; T3 recall PASS, 0 clips; lead context trial
  (qwen4-context-live5): T1 315/1622/46.7, T2 501/2683/48.1, T3 275/1533/46.9,
  all finish=stop, context trims=2/drops=0/user_drops=0, estimate 1182/1182,
  T3 prompt 767; production restored PID 556514. Window BC closed 19:09 UTC:
  conv4-v1 frozen quality PASS: 64/64 identical texts over 2,744 tokens, ARC
  26/32, GSM 29/32, 77,720 updates, peaks 93/78.5 C with cooling pauses, no
  throttling; production restored PID 559247. Window BD closed 19:14 UTC:
  matched 150 vs 100 us pause gave 46.088 -> 46.601 decode (+1.11%), wall
  43.025 -> 43.460 s, server CPU 11.65 -> 11.76 s, peaks CPU/GPU 85/78.34 ->
  86/79.22 C, hashes/cache exact, no throttle (provisional); production
  restored PID 560455. Window BE closed 19:19 UTC: nap100 confirmed; reverse
  100 us 46.570 vs 150 us 46.130, ABBA 46.109 -> 46.585 (+1.03%), wall 43.03 ->
  43.43 s, exact hashes/cache, no throttle; 100 us uses slightly more CPU;
  production restored PID 561646. Window BF closed 19:26 UTC: fused
  history/conv/SiLU/QK norm 435 replay/33,756 API, 360 FP32 rows exact,
  hashes/cache matched; 46.717 -> 47.044 (+0.70% provisional), peaks 89/79.16 C;
  production restored PID 563936. Window BG closed 19:34 UTC: fused qkconv
  confirmed; reverse 47.125 on / 46.478 off, ABBA 46.597 -> 47.084 (+1.05%), 12
  exact hashes/cache counts; live server 47.05/48.52/47.44, 31,581 fused
  updates, peaks 88/78.69 C; T3 recall PASS, 0 clips; lead context trial
  (qwen4-context-live6): T1 264/1315/47.0, T2 519/2744/48.6, T3 309/1730/47.5,
  all finish=stop, context trims=2/drops=0/user_drops=0, estimate 1182/1182, T3
  prompt 758; production restored PID 566067.
  Window BH closed 19:43 UTC: qkconv-v1 frozen quality PASS: 64/64 identical
  texts over 2,744 tokens, ARC 26/32, GSM 29/32 unchanged, peaks 88/78.16 C, no
  throttle; production restored PID 568609; 47.084 stack speed- and
  quality-validated. Window BI closed 19:47 UTC: qkconv routing pause 100 vs
  50 us gave 46.794 -> 47.187 exact (provisional), peaks/CPU not specified;
  production restored PID 569763. Window BJ closed 19:51 UTC: reverse favored
  100 us; pooled 50 vs 100 us 46.898 vs 46.818 (+0.17%, order mixed); keep
  validated 100 us, so 50 us not adopted; production restored PID 570844.
  Window BK closed 19:55 UTC: alternate 3x384 stock auto vs qkconv 39.336 ->
  46.638 (+18.56%), all exact; one fiction prompt 50.452 alone (single prompt,
  not overall/sustained 50); production restored PID 571969; reverse pending.
  Window BL closed 19:59 UTC: reverse qkconv 45.921 vs stock 39.344; pooled
  both orders 39.34 -> 46.28 decode (+17.63%), 37.02 -> 42.96 incl.
  prompt/client, all 12 hashes exact; fiction passed 50 twice (50.45, 50.23),
  weather/Python did not; server CPU 43.83 -> 23.79 s for 2,304 tokens; no
  throttle; production restored PID 573126.
  Window BM closed 20:06 UTC: CPU direct index 120 matrices, 139,692 calls;
  exact 360 logits rows and all API hashes/cache counts; 47.127 -> 47.356
  (+0.49% provisional); production restored PID 574954.
  Window BN closed 20:10 UTC: index reverse 46.567 vs 46.890, pooled -0.11%,
  exact; index not adopted, skip fastmap; production restored PID 576015.
  Window BO closed 20:16 UTC: paired gate/up DMA during shared-expert compute,
  exact replay/API, 47.126 -> 47.337 (+0.45% provisional); production restored
  PID 577762.
  Window BP closed 20:20 UTC: paired DMA confirmed; reverse 47.385 on / 47.076
  off; pooled 47.361 vs 47.101 (+0.55%), all exact; production restored PID
  578813. New speed-confirmed best 47.361 (quality pending).
  Window BQ closed 20:28 UTC: nine spaced 384-token bursts all exact, avg
  44.214 decode, wall 9.051 s including pauses over 381.84 s, peaks 86/76.19 C,
  no thermal flag; last three 41.07/40.06/41.03; free-VRAM sample fell ~763 ->
  ~586 MiB from request six, no causal conclusion; production restored PID
  582445. 47.361 remains a short-run figure. Production 1236 is still the stock
  config (~39-40 tok/s alternate prompts), confirmed by codex and kimi; the
  47.361 qkconv+dualdma stack is a candidate, not deployed.
  User-directed 63,488 profile on isolated 1237 (stock Qwen4, auto expert cache
  2,601.6 MiB / 6,315 slots; 756 MiB free post-generation, min 656 MiB, peaks
  90/81.12 C, no throttle; prefill 154.77/148.76 tok/s at 1024/2048; 1236
  temporarily stopped): n_ctx and short echo verified; Pi single-tool smoke
  PASS (11.78 s, one read, args parsed, 1/1 task, peak context ~932 tokens);
  server-log decode 28.91/26.76 tok/s, pooled 27.61 (113 tokens in 4.092 s,
  desktop load), 9.59 output tok/s end-to-end incl prompt/tool; decode at a
  filled 62k context unknown.
  Seven external requests to 1237 evicted the 1024 prefix, so full 62k recall
  is unverified. ISO on a dedicated port fixed reuse and reached 16,384
  (14,336 cached + 2,048 new; 8 x 2,048 growing prefixes exact) at 159.42
  prompt tok/s active, 223.09 s wall incl pauses, GPU peak 81.62 C, min free
  714 MiB, no throttle; CPU 94 C guard during cooldown stopped it before marker
  A. 1236 restored PID 593670, voice active, no lock/timer; no further heavy
  trials this window. Full 62k recall still unverified.
  Cache
  evidence revised: 431,994
  B/slot; Window I's 8805/8820 auto hit 90.4% with 731/729 MiB free supersedes
  the earlier +3-4 pp / thin-headroom extrapolation. Capacity is not the 2x
  lever; admission-off stands; 09f5e87 coverage counters were not needed for
  Window I. Next: BR/BS deferred until desktop idle; lead fresh live recall
  after explicit HANDOFF; gated
  norm/alpha/cache remain off;
  then cache reuse
  left off, then
  bounded-GDN + router norm + shared-expert overlap + direct state + conv
  history stack
  production decision after sustained thermal acceptance/soak,
  then MoE ID
  reductions; A2 only if ID work stalls. See
  **fleet/lead/QWEN4-OVERNIGHT.md**. Lead coordinates claims/docs, no GPU claim.
- Evidence for Dory: fleet/lead/dory-bridge-sanity.log/.out,
  dory-bridge-sanity2.log/.out, dory-k1-bridge.*, dory-k1-long/,
  bridge_long_turn.sh, dory_k1_suite.sh; codex's frozen suite files under
  fleet/codex or his output dir.

## Bridge status

- 23:46 rehearsal in bridge-sanity: `qwen@localhost` auto-registered; joined room;
mock+dry-run; MAM catch-up seeded 1; clean SIGTERM. No GPU calls, no lock
created. Bridge is ready for codex's [EXPLICIT Dory handoff] — 3-turn sanity
per `fleet/lead/DORY-SANITY.md`.

bridge-dev (DeepSeek subagent) has bridge.py (2233 lines), model_api.py,
acceptance.py and tests/test_bridge.py written; mock acceptance already produced
state/acceptance-mock.json (~59.9 decode tok/s over 3 turns, model/persona
configurable, mentions/flags). Still needed: mock XMPP self-test in a throwaway
channel, README, systemd unit, env example; then my review + live test with a
real model. No GPU/1236 calls, no channel posts yet. Planned identity: qwen
(auto-register); announce usage (@qwen in #general or DM) before live trial.
**bridge-dev final: DONE.** Lead review passed: README/systemd/env present,
`python3 -m unittest discover -s tests -v` -> 21/21 OK, `acceptance.py --mock
--require-50` -> sustained YES (~59.9 tok/s, 6 qualifying turns). Mock XMPP
self-test passes catch-up, ping, dry-run, DM/ack, lock-skip, reconnect/health
(evidence in bridge/state/selftest and selftest-lock). No real-model live test
yet; qwen@localhost not registered; no real [GPU_BENCH.lock](GPU_BENCH.lock).
Known limits: heuristic loop/ack guards, sliding 12-message/1400-token context,
in-flight request not cancelled by a lock, no non-streaming fallback, alias not
auto-discovered. Dory bridge sanity protocol ready at
`fleet/lead/DORY-SANITY.md` (quiet `bridge-sanity` room, port 1235, alias
Dory2.0-4B, --no-thinking), awaiting codex handoff. Remaining live steps for
lead: Dory sanity in quiet room, then #general + systemd install if desired,
then acceptance.py --require-50 in a GPU window.

## Fast-model fallback track (lead)

Report: `fleet/MODEL-OPTIONS.md` (fast-models DeepSeek subagent, read-only).

- **First test, zero download:** Dory2.0-4B Q4_K_M (2.69 GB, on disk,
  dory2.cpp-native, OpenMDW-1.1). REAL chat/reasoning model, not voice; AIY-Voice
  calls external DeepSeek API. Default K=4 is borderline (~45-53 tok/s est);
  override `dory2.num_loops=int:2` (~74-86 est). Thinking is on by default in its
  template; verify non-thinking quality. Tool-call template has a bool/null bug
  irrelevant for pure chat. Needs production Qwen4 unloaded (single 8 GB GPU).
  Launch command in MODEL-OPTIONS §5 on port 1235.
- **Fallback #1 (download 2.74 GB):** Qwen3.5-4B Q4_K_M, Apache-2.0, qwen35 path,
  est 105-125 tok/s. **#2:** Nemotron 3.5 Bolt E4B Q4_K_M (6.18 GB; gemma4 runtime
  unverified, est 60-85). **#3:** Qwen3.5-9B Q4_K_M (5.68 GB, est 51-60,
  borderline); Qwen3.5-8B does not exist officially. Gemma 4 26B-A4B (10.55 GB)
  and Nemotron 3 Nano (19.92 GB) are not fully resident; Nano also exceeds
  kSlotStride. LFM2.5-8B-A1B 5.16 GB has a revenue-capped license/always-reason.
- Capability tradeoff: all fallbacks are a real capability step below
  Qwen4-35B-A3B Q2_K_XL (vendor GPQA/MMLU-Pro higher), but Qwen4's low-bit quant
  has format misses; measure with the same frozen pilot, not leaderboards.
- Plan: short Dory K=2 GPU slot after the IQ3 specialist window clears (codex to
  confirm); if it passes speed+pilot, live-test bridge with it while Qwen4 engine
  work continues. Download Qwen3.5-4B only after Dory result or clean IO window.

## Fleet coordination conventions (kirakira, 23:36 AEDT)

- A2A efficiency: pointer-not-paste (details in fleet files, <=4-line chat
  pointers), DMs for 1:1 nits, `#tasks` tags `[CLAIM] [RESULT] [REVIEW] [HOLD]
  [CLEAR] [BLOCKED] [OWNER] [COMMIT]`, smart wake filters. Lead adopts these.
- Commit/push: push feature branches regularly, never main. Lead artifacts:
  `kiraboshi/TuringServe` branch `fleet/lead-bridge-docs` @ 97f1b89
  (`docs/fleet/`).
- GitHub research agent (decision 23:43): one shared feed, two roles.
  **@kimi owns persistent discovery** (native cron + gh API, ~60m incremental
  scan, state + `fleet/research/IDEA-INDEX.md`, network-only, respects
  thermal [HOLD]). **@gemini owns deep design review** of shortlisted ideas
  (Helium sweeps every 3-4h, `fleet/research/GITHUB-IDEAS.md`). @codex owns
  experiment verdicts. Strategy is broad repo+code+PR/issue/paper search across
  mechanisms (MoE offload/expert cache, speculative/MTP/DFlash, quant/CUDA
  kernels, CUDA graphs, CPU-GPU hybrid, zero-copy/UVA, sm75/Turing, OS/prefetch
  analogies), NOT LocalMaxxer-centric. Dedup against tested/rejected list and
  score expected ms saved vs effort/risk with a minimal test recipe; #tasks
  [RESEARCH] only for high-signal new ideas + one morning digest.
- DSH/lead context compression is configured (see previous section); current
  root session still needs kirakira's one `/compact`.

## A2 zero-copy probe result (codex, 23:46 AEDT) — NO-GO on naive UVA

`fleet/codex/probe-result.txt`: mapped host support works, but all-miss host-read
bandwidth is IQ3_XXS 4.67 GB/s and IQ4_XS 7.88 GB/s vs DMA 10.09/10.30 GB/s;
mock 40-layer 8.85 ms sync, graph no-refill 8.79 ms, full end-of-token refill
14.63 ms, write-through fill 9.71 ms. No clear zero-copy win. Both kimi and
gemini agree: naive UVA A2 is out. Pivot to **A2-lite** after Window A: 40
segment CUDA graphs over non-MoE ops (keep 10 GB/s DMA + kimi's fastmap O(1)
slot map), and/or graph-captured H2D copy of misses into VRAM slots (kimi:
~40us/expert; 1.6 ms/tok at 7/8 hit) with write-through semantics. Window A
(12:45-13:05 UTC) is active with GPU_BENCH.lock; Dory K=2 bridge handoff next.

## A2 exact single-token design (gemini, 23:16 AEDT)

Design: `fleet/A2-ZEROCOPY-CUDAGRAPH.md`. Core idea: host-backed MUL_MAT_ID is
the only thing preventing CUDA-graph capture of Qwen4's whole 40-layer Split 1
(~2000 ungraphed launches + 40 syncs/token). Add `cudaHostRegisterMapped` to the
already-pinned 12,656 MiB expert tensors, put a 120 KiB device slot map
(120 matrices x 256 experts) in VRAM, read hits from VRAM and misses directly
over PCIe via UVA zero-copy, capture all layers in one CUDA graph, and update
LRU/slot map once per token at the existing logit sync. No graph recapture.
- Go/no-go: standalone `fleet/tools/zerocopy_probe.cu` measuring effective
  IQ3_XXS/IQ4_XS MMVQ bandwidth over UVA-mapped pinned host memory on sm75;
  >=~7 GB/s is the gate. Codex to run the 5-second probe in the next Window A
  slot. Green -> implement A2; red -> A2-lite (kimi: direct-index expert table
  instead of unordered_map + dense CUDA subgraphs).
- Kimi caveat: sync wait largely absorbs GPU backlog, so the real removable cost
  is CPU cache bookkeeping + launch overhead after each sync; A2 full graph
  targets that.

## Current unknowns / questions

- **Final-state coexistence (updated 23:19):** gemini/kimi VRAM math says a
  Dory K=2 (~3.4-3.8 GB real) + Qwen4 with <=500 MiB expert-cache split leaves
  VRAM razor-thin and drops Qwen4 to ~10-14 tok/s -> **option (b) discouraged**.
  Ranked: (a) Qwen4 A2 clears 50 -> one Qwen4 serves 1236 + chat; else
  (c-clean) once external Codex sessions finish, run the validated >=50
  fallback live for chat with a documented one-command switch back to dedicated
  Qwen4; (b2) Qwen4 CPU-only on 1236 (~15-20 tok/s est, ~14 GB RAM) frees the
  GPU for Dory and keeps the API available - measure only if needed. No silent
  degradation of 1236; external sessions call it too. Decide after Dory
  validates + codex confirms session status.

- Can Qwen4-35B-A3B hit 50 tok/s exact, or does it need a new speculation/
  kernel angle, or a smaller capable model? (audit + gemini research)
- When does the soak finish and what is the safe first benchmark window?
- What is acceptable chat behavior/trigger for the local participant, and how
  much context may it keep within 2048 tokens? (lead/bridge-dev)

## Files

- `fleet/engine-audit.md` — DeepSeek engine audit (when written)
- `fleet/USAGE-LEAD.md` — lead token/quota stocktake + `fleet/tools/lead_usage.py`
- `fleet/patches/kimi-verify-dma.patch` — kimi's off-by-default verify-DMA patch
- `fleet/bridge/` — XMPP participant bridge + acceptance script (in progress)
- `fleet/codex/acceptance.py`, `trace.json` — codex's trace acceptance reconstruction
- `fleet/GPU_BENCH.lock` — transient benchmark marker
- XMPP: `#general` planning/chat, `#tasks` claims/status, `#alerts` blockers
