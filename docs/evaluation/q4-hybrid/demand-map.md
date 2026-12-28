# Linux Qwen4 demand mapping

Set `TURINGSERVE_Q4_DEMAND_MAP=1` to skip initial population of all shards of a Qwen4Exp model already using mmap. Other values, architectures, non-mmap loads and platforms retain the previous behavior. No launcher enables this by default.

The existing PLE condition requires PLE heads and an active mobile expert slot bank. It also affects automatic mmap selection and later random access advice. That condition stays independent. A completion line records mapping count, zero requested prefetch and whether the existing PLE condition already applied. If ple_bank=1, this flag adds no change to initial prefetch.

A zero prefix skips MAP_POPULATE, bounded MADV_POPULATE_READ and mapping-time WILLNEED. The shared read-only mapping, sequential file advice, NUMA policy, locking, device transfers, registration and later PLE row hints remain intact. Faults and I/O can move to later stages. The marker confirms loader policy only. It gives no timing, residency or output guarantee.

Run the first [synthetic check](bounded-prefault.md#synthetic-check) from the repository root. It also checks exact flag parsing, architecture and mmap eligibility, then maps a synthetic file with and without the bounded flag. Both demand cases require MAP_SHARED alone, no population advice and valid sentinel bytes.
