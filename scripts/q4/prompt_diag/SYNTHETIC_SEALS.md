# Disposable Linux retained-object rehearsal

Run `python3 -B -S -m unittest -v test_synthetic_seals` on Linux with
memfd sealing support. The test generates temporary synthetic fixtures
for each comparison, removes the source directory and freezes expected
lengths and SHA-256 digests before copying bytes into memory. It performs
no live collection, scoring, approval or durable storage.

Each handoff covers exactly one ordered comparison of 16 arms and four
objects per arm. The synthetic receipt binds the schedule digest, design,
batch, tier, completion status, ordered manifest and live object identities.
The test simulates delivery of the expected receipt digest separately.
This does not authenticate a producer or establish pre-seal history.

Pass the same keyword argument `tier` to `completion` and `SyntheticReader`.
Both default to `extra`. Only primed comparisons accept `safety-only`.
Admission rejects a receipt for a different tier. Validation also checks
the actual arm assignments against that tier.

`details()` returns validated arms and per-arm counter samples. The tests
compare all four hashes per arm, exact prompt timings and counter values
against the path reader. `rehearse()` returns per-arm sample counts.
The synthetic fixtures yield 24 samples for null with extras, 80 for
primed with extras and zero for safety-only primed.

The reader duplicates the producer handles at admission. It checks each
live device/inode pair, all four required seals, size and digest before
using the bytes. Validation and counter passes use those same retained
objects. Only the pinned schedule is read by path. Replacing a producer
descriptor after admission leaves retained reads intact. Rebinding a
reader descriptor to another sealed object fails identity verification
even for identical content. The test assumes a trusted reader process,
stable handle ownership and no concurrent tampering inside the reader.
Device and inode numbers have no durable identity after object release.

This prototype shares the record parser and counter checks. The normal
path-based validator and scorer do not use it. It does not cover rosters,
review files or ancillary records. Live use would still require independent
authenticated completion over the entire collection and immutable durable
custody. Closing the final reference discards a memory object.
