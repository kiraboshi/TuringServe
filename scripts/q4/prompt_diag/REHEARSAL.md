# Offline two-layer rehearsal

Run `python3 -B -S -m unittest -v test_rehearsal` from this directory.
The tests create temporary synthetic records. The synthetic supervisor
rosters use the planned identities and schedule before any arm files
exist. The synthetic reviews model the input format only. They provide
no actual independent approval. No server, device or live evidence is used.

The read-only entry point is rehearsal.rehearse. Supply the null and
primed comparison folders, the extra tier name and these keyword arguments.

- null_launch and primed_launch each contain roster and trusted_pin as
  defined in LAUNCH_RECORDS.md. Both clocks must share a boot ID.
- null_reviews and primed_reviews each contain safety, audit, safety_pin
  and audit_pin as defined in VALIDATION.md. Use distinct supervisor,
  safety and audit identities per layer. The caller must authenticate
  these identities and pins independently.
- primed_extra defaults to None for safety-only primed arms. Set it to
  the null tier name for fixed extra monitoring across all primed arms.

Before scoring, the rehearsal checks both external rosters, cross-layer
process separation, and all 128 file hashes against fresh validation,
both role-specific reviews for each layer and the counter pass. Any
identity, hash or review mismatch at those stages aborts the rehearsal.
Keep evidence immutable throughout review. The checks compare snapshots
and do not prevent concurrent writes.

The result keeps the two launch pins and two separate reports. A failed
null tier retains its coverage and shifts and suppresses the instrumented
primed report. Safety-only primed timings do not depend on that optional
tier. No timing is pooled across layers. This exercise does not authorize
a launch, identify a cause or issue a pilot decision.

See [Evidence prerequisites](PREREQUISITES.md) for external trust and snapshot requirements.
