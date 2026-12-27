Investigated `/home/kirakira/code/ts-verify-kimi/ggml/src/ggml-cuda/moe_cache.cuh`, `ggml/src/ggml-q4-pools.h`, and `ggml/src/ggml-moe-cache-config.h`. Read-only only; no files changed.

## 1. Every use of `key_to_slot_` in `moe_cache.cuh`

`key_to_slot_` maps `(src0->data, expert_id)` -> **global** `slots_` index `s`. It is only accessed under `mutex_` (held for all of `project_locked` and `prefer_resident`). There are **no** `.clear()` calls and no iteration over the map anywhere.

| Line(s) | Call | Exact semantics |
|---|---|---|
| 389 | `.count({base, e})` | Read-only membership test in `prefer_resident`'s `resident` lambda (lines 387–394): checks whether expert `e` is cached for all 3 matrices (`matrices[0..2]`) of a layer. Only runs when `route_bonus()` is in `(0, 0.2]` (`TURINGSERVE_Q4_ROUTE_BONUS`). |
| 457 | (comment only) | Mentions `key_to_slot_` in lock-ordering comment. |
| 958 | `.reserve(n_slots * 2)` | In `ensure_cache_locked` right after `slots_.resize(n_slots)` (line 957). Runs once (`cache_init_` set at line 918; early return at line 915). |
| 635–636 | `.find(turing_expert_key{src0->data, e})` / `!= .end()` | Pass 1 lookup over `k = 0..ne_ids-1`. On hit: `slots_[it->second]` (637), bumps `heat` (638–640), `move_to_head(pool, it->second)` (641), `hist->touch(e, window_)` (642), `remapped_host[k] = it->second - pool.first` (643), `++local_hits`. On miss: `remapped_host[k] = -1` (646). |
| 1013–1015 | `.find(key)` / `!= .end()` | Top of `touch_or_insert_locked`: on hit reads `s = it->second` (1015), `move_to_head(pool, s)` (1016), `hit = true` (1017), returns global `s` (1018). |
| 1040 | `.erase(slots_[s].key)` | In `touch_or_insert_locked` on miss, only when victim slot `slots_[s].used` is true — removes evicted key before overwriting slot `s`. |
| 1044 | `.emplace(key, s)` | In `touch_or_insert_locked` after `slots_[s].key = key; slots_[s].used = true;` (1042–1043); then `move_to_head(pool, s)` (1045), `hit = false` (1046), returns global `s` (1047). |
| 1087 | declaration | `std::unordered_map<turing_expert_key, int32_t, turing_expert_key_hash> key_to_slot_;` |

## 2. Key and hash definitions (lines 72–87)

```cpp
struct turing_expert_key {
    const void * base;
    int32_t      expert;

    bool operator==(const turing_expert_key & o) const {
        return base == o.base && expert == o.expert;
    }
};

struct turing_expert_key_hash {
    size_t operator()(const turing_expert_key & k) const noexcept {
        const size_t h1 = std::hash<const void *>{}(k.base);
        const size_t h2 = std::hash<int32_t>{}(k.expert);
        return h1 ^ (h2 * 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
};
```
16 bytes on 64-bit (8B pointer + 4B int32 + 4B tail padding). Every `find` hashes this, mods by bucket count, and pointer-chases into a heap-allocated node.

## 3. Global vs pool-relative index analysis — IMPORTANT

**`key_to_slot_` values (`it->second`) and `touch_or_insert_locked`'s return value are BOTH global `slots_` indices `s`.** There is no inconsistency in existing code:

- `pool.head`, `pool.tail` are **global** indices too: `ggml-q4-pools.h:30` sets `head = first`, `tail = first + count - scratch - 1`, and `moe_cache.cuh:959-965` links `slots_[i]` for `i` from `pool.head` to `pool.tail`. `move_to_head(pool, s)` (1050–1070) uses global indices throughout, as does `slots_[pool.tail]` at line 658.
- Global-to-pool-relative conversion (`- pool.first`) happens **only** when writing `remapped_host[k]`:
  - Line 643: `remapped_host[k] = it->second - pool.first;`
  - Line 660: `touch_or_insert_locked(...) - pool.first`
  - Line 659 (cold bypass): `pool.count - scratch_ + int(k)` is computed **already pool-relative** and deliberately skips `- pool.first`.
- `remapped_host` holds pool-relative slot indices consumed by `channel(slot)` (lines 502–504, 666, 709, 765) relative to `base = cache_dev_ + pool.offset` (609).

**Consequence for the new table:** store **global `s`** (and `-1` for absent) in the fast table — exact drop-in for `it->second` and the return value of `touch_or_insert_locked`. Keep `- pool.first` at lines 643 and 660 unchanged; do not store pool-relative indices in the table.

Two more semantic invariants the replacement must preserve:
- **Duplicate expert IDs inside one Pass 2** (multi-token/speculative batches): Pass 2 skips only `k` positions already marked `>= 0` in Pass 1 (line 653). A second `k` with the same `e` re-enters `touch_or_insert_locked`, which finds the slot inserted by the first `k` and returns `hit = true` so line 663 suppresses a second DMA copy. The replacement must keep the lookup at the top of `touch_or_insert_locked` (not assume "Pass 1 missed => Pass 2 always inserts").
- **Same `base` always maps to the same pool bucket:** `bucket` is chosen by `src0->type` (lines 497–499), and each weight tensor has a fixed type. Never let a table hit bypass `move_to_head(pool, s)` or cross pools.

## 4. Proposed O(1) replacement (complete replacement, not shadow)

Two-level structure:
1. A 1024-bucket open-addressed table mapping `base` -> `tensor_map*` (linear probing; buckets never deleted once `base` is set, so no tombstones; 32-probe cap with a tiny overflow `unordered_map` fallback for pathological model reloads).
2. Per-tensor `tensor_map` holding `std::vector<int32_t> slot` of size `n_experts` (256 x 4B = 1 KB per tensor, ~120 KB total), storing **global slot `s` or `-1`**. Works for any `n_experts` (resizes upward with `-1` if ever larger; bounds-checked with `uint32_t(e)`).
3. `slot_node` gets a back-pointer `tensor_map * map = nullptr;` so eviction clears the victim's cell in **O(1) with zero hashing**: `slots_[s].map->slot[slots_[s].key.expert] = -1`.

Pass 1 resolves `tensor_map * tm` **once per op** outside the `k` loop — then each expert lookup is one L1-resident `int32_t` load with no hashing and no pointer-chase to map nodes.

### Drop-in code

Add `<memory>` include; extend `slot_node` (after line 319) and add table members/helpers:

```cpp
// in slot_node (line 317):
struct slot_node {
    uint8_t heat = 0;
    turing_expert_key key  = { nullptr, -1 };
    int32_t           prev = -1;
    int32_t           next = -1;
    bool              used = false;
    struct tensor_map * map = nullptr; // back-pointer for O(1) eviction clear
};
```

Place before `turing_moe_gpu_cache` (or nested at top of private section; note `slot_node` references it so forward-declare `struct tensor_map;` inside the class before `slot_node` and define `struct tensor_map { std::vector<int32_t> slot; };` right after):

```cpp
struct tensor_map { std::vector<int32_t> slot; }; // values are GLOBAL slots_ indices, -1 = absent

static constexpr size_t kBaseBuckets = 1024; // power of two; ~120 bases -> ~12% load

struct base_bucket { const void * base = nullptr; tensor_map * map = nullptr; };
base_bucket base_table_[kBaseBuckets] = {};
std::vector<std::unique_ptr<tensor_map>> tensor_maps_; // stable addresses
std::unordered_map<const void *, tensor_map *> base_overflow_; // only if probe > 32
// Kept ONLY for the env-gated self-test mode (see section 5), or removed entirely:
// std::unordered_map<turing_expert_key, int32_t, turing_expert_key_hash> key_to_slot_;

static size_t base_hash(const void * p) {
    const uint64_t x = (uint64_t)(uintptr_t) p >> 6;
    return (size_t)((x * 0x9E3779B97F4A7C15ULL) >> 54) & (kBaseBuckets - 1);
}

// Read-only lookup; never allocates. nullptr if base never seen.
tensor_map * find_tensor_map(const void * base) const {
    const size_t h0 = base_hash(base);
    for (size_t i = 0; i < 32; ++i) {
        const base_bucket & b = base_table_[(h0 + i) & (kBaseBuckets - 1)];
        if (!b.base) { return nullptr; }
        if (b.base == base) { return b.map; }
    }
    auto it = base_overflow_.find(base);
    return it != base_overflow_.end() ? it->second : nullptr;
}

// Get or create on insert; never removes buckets.
tensor_map * get_or_create_tensor_map(const void * base, int32_t n_experts) {
    const size_t h0 = base_hash(base);
    for (size_t i = 0; i < 32; ++i) {
        base_bucket & b = base_table_[(h0 + i) & (kBaseBuckets - 1)];
        if (b.base == base) {
            if (b.map->slot.size() < (size_t) n_experts) { b.map->slot.resize((size_t) n_experts, -1); }
            return b.map;
        }
        if (!b.base) {
            auto tm = std::make_unique<tensor_map>();
            tm->slot.assign((size_t) std::max(n_experts, 1), -1);
            tensor_maps_.push_back(std::move(tm));
            b.base = base;
            b.map  = tensor_maps_.back().get();
            return b.map;
        }
    }
    auto it = base_overflow_.find(base);
    if (it != base_overflow_.end()) { return it->second; }
    auto tm = std::make_unique<tensor_map>();
    tm->slot.assign((size_t) std::max(n_experts, 1), -1);
    tensor_maps_.push_back(std::move(tm));
    return base_overflow_.emplace(base, tensor_maps_.back().get()).first->second;
}
```
(Note: `n_experts` here is `src0->ne[2]` from line 476; guard `n_experts <= 0` by treating as `-1`/skip cache, which upstream `want_decode_lru` already prevents.)

### Pass 1 replacement (lines 632–648)
`tm` is fetched once before the loop; `remapped_host` and hit/miss accounting stay identical:
```cpp
tensor_map * tm = find_tensor_map(src0->data);
for (int64_t k = 0; k < ne_ids; ++k) {
    const int32_t e = ids_host[k];
    const int32_t s = (tm && uint32_t(e) < tm->slot.size()) ? tm->slot[e] : -1;
    if (s >= 0) {
        auto & slot = slots_[s];          // global s (was slots_[it->second])
        if (slot.heat < 7) { ++slot.heat; }
        move_to_head(pool, s);            // global s
        if (hist) { hist->touch(e, window_); }
        remapped_host[k] = s - pool.first; // pool-relative, unchanged convention
        ++local_hits;
    } else {
        remapped_host[k] = -1;
    }
}
```

### `touch_or_insert_locked` replacement (lines 1011–1048)
Signature gains `tensor_map & tm` (resolved in Pass 2 via `get_or_create_tensor_map(src0->data, (int32_t) n_experts)`, fetched once lazily or once per op before the Pass 2 loop — creating on Pass 2 only avoids allocating a `tensor_map` for pure-stream/prefill passes). Return value remains **global `s`**, so line 660 stays `touch_or_insert_locked(tm, pool, src0->data, e, hit) - pool.first`:
```cpp
int32_t touch_or_insert_locked(tensor_map & tm, q4_pools::pool & pool,
                               const void * base, int32_t expert, bool & hit) {
    if (uint32_t(expert) >= tm.slot.size()) { tm.slot.resize(size_t(expert) + 1, -1); }
    if (tm.slot[expert] >= 0) {
        const int32_t s = tm.slot[expert];
        move_to_head(pool, s);
        hit = true;
        return s; // global s
    }
    int32_t s = pool.tail; // unchanged victim selection (lines 1023-1037)
    if (turing_q4_cache_layers() && slots_[s].used) {
        int32_t cur = pool.tail;
        for (int j = 0; j < 16; ++j) {
            if (slots_[cur].heat == 0) { s = cur; break; }
            --slots_[cur].heat;
            if (slots_[cur].heat < slots_[s].heat) { s = cur; }
            cur = slots_[cur].prev;
        }
    }
    slots_[s].heat = 0;
    if (slots_[s].used) { // O(1) clear of victim's old key, no hash/erase
        if (slots_[s].map) {
            slots_[s].map->slot[slots_[s].key.expert] = -1;
        }
    }
    slots_[s].key  = { base, expert };
    slots_[s].used = true;
    slots_[s].map  = &tm;
    tm.slot[expert] = s;   // global s
    move_to_head(pool, s);
    hit = false;
    return s;
}
```

Other two touch points:
- Line 958: delete `key_to_slot_.reserve(n_slots * 2);` (or keep only under self-test mode).
- Line 389 (`prefer_resident`): `auto * tm = find_tensor_map(base);` then check `(tm && tm->slot[e] >= 0)` for `0 <= e < tm->slot.size()`.

### Alternative: augment alongside `key_to_slot_`
If minimal diff is preferred, keep `key_to_slot_` for `.erase`/`.emplace` on misses (plus line 389) and use `tm` only for the hot Pass 1 and `touch_or_insert_locked` lookups. That removes ~all `find` costs but still pays map node alloc/free + hash on every miss and adds sync-bug risk. Complete replacement above is strictly faster and removes all map maintenance in steady state.

## 5. CPU work saved per token and verification

### Estimated savings
Single-token decode uses `ne_ids = 8` (line 558), `120` cache lookups passes per token (40 layers x {gate, up, down}); each pass runs Pass 1 (`8` lookups) plus Pass 2 lookups only for misses:
- **Current:** ~`120 * 8 = 960` Pass-1 `unordered_map::find` calls per token, **plus a second `find` for every miss** inside `touch_or_insert_locked` (line 1013), **plus `.erase` + `.emplace` per miss eviction** (one heap `operator delete` + one `operator new`, hash computation, bucket relink). At `H = 90%` hit rate: ~1,056 hash computes + node pointer chases and ~96 malloc/free pairs per token; at speculative width `W`, multiply by `W` (`ne_ids = 8*W`). Each `find` typically touches a random node in a `n_slots` (~5,600–7,300 slots per `tests/test-q4-routing.cpp:16-17`) heap pool — hundreds of KB of scattered 32–48B nodes, so L2/L3 misses of ~80–200 cycles each are common. Estimate **~60k–200k+ cycles (~20–70 µs at ~3 GHz) per token** spent in map lookups/allocations.
- **New:** 120 linear-probe lookups in a 16 KB bucket array (fits in L1/L2) + ~960 direct `int32_t` loads from per-tensor 1 KB arrays (L1-resident after the first touch), and on misses only two direct integer stores for table bookkeeping — zero hashing per expert and zero heap alloc/free. Lookup cost drops to ~2–5 cycles per expert, cutting cache-map CPU overhead by roughly an order of magnitude. (Line 389 `prefer_resident` `.count` calls also become direct array loads when route bonus is enabled.)

### Verifying identical LRU behavior

1. **Shadow self-test mode (strongest, bit-exact per step):** gate `TURINGSERVE_MOE_MAP_VERIFY=1` (`static const bool` from `std::getenv`). When set, keep the original `key_to_slot_` updated alongside the direct table (call original insert/erase/find logic on the side), and on **every** Pass 1 element, `touch_or_insert_locked` call, and `prefer_resident` query assert:
   - Fast result (`s` or `-1`) equals reference (`it != end ? it->second : -1`), and `hit` flag matches.
   - `remapped_host[k]` after Pass 1 and after Pass 2 is identical to the value computed from reference `it->second` / return `- pool.first`.
   - Invariant across all slots: for every used slot `s`, `key_to_slot_[slots_[s].key] == s` and `slots_[s].map->slot[slots_[s].key.expert] == s`; and count of `>= 0` cells across `tensor_maps_` equals `key_to_slot_.size()`.
   - Because victim selection (lines 1023–1037) depends only on `pool.tail`, `slots_[*].heat/prev/used` and `move_to_head` updates `pool.head/tail`/`prev/next`, asserting identical `s` on every insert/touch guarantees identical `pool.head`/`pool.tail` and identical eviction victim sequence at every step. Verify mode can also assert `pool.head`/`pool.tail` and a checksum of `prev/next` chains against a pure-reference simulation.
2. **GPU-free randomized unit test of the data structure:** extract the lookup + `touch_or_insert_locked` + `move_to_head` logic over synthetic `pools_`/`slots_` and run millions of random ops (random `base` among ~120 pointers, random `n_experts` including 64/256/512, duplicate `e` within the same `ne_ids` array to exercise the Pass-2 `hit=true` dedup path, random multi-pool `pool.first` offsets) comparing against `std::unordered_map` after every op: returned global `s`, `hit`, `remapped` (`s - pool.first`), full LRU order from `pool.head` via `next` (and `prev` back-links), and exact victim `s` sequence.
3. **Existing tests / scripts:**
   - `tests/test-q4-routing.cpp` (CMake target `test-q4-routing`) tests `q4_pools::layout` and `history` only — confirms global `pool.head`/`tail` conventions, but does not touch `moe_cache.cuh`.
   - `scripts/q4/check-projections.sh` runs `build-cuda/bin/test-q4-rollback` on GPU with `TURINGSERVE_Q4_IO=1`, `TURINGSERVE_Q4_POOLS=1`, `TURINGSERVE_Q4_SLABS=1` for `TURINGSERVE_Q4_PROJECT=0,1,2`.
   - Black-box equivalence check: run baseline and patched builds on the same prompts with `TURINGSERVE_Q4_IO=1` and compare `q4-io` stderr lines (`cached=`, `misses=`, `bypass=`, `bytes=`, printed at line 905 for `blk.39.ffn_down_exps.weight`) token-by-token, plus greedy output tokens from `scripts/q4/verification.py` (`temperature=0, seed=42`). Identical per-step `cached`/`misses`/`bypass` sequences confirm identical hit/eviction behavior end to end.