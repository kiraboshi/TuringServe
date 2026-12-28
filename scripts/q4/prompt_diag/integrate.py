"""Offline null-only scoring. Review pins must come from trusted independent channels."""
from hashlib import sha256
from pathlib import Path
import re

from overhead import PIN, frozen, require, same, score
from validate import parse, validate
from counters import collect_report


def _review(path, pin, role, tier, evidence, *, design='null'):
    reviewer, digest = pin
    require(type(reviewer) is str and re.fullmatch(r'[a-z0-9][a-z0-9_.@-]*', reviewer),
            'canonical reviewer identity')
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'missing review')
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest, 'untrusted review bytes')
    review = parse(raw)
    expected = dict(role=role, reviewer=reviewer, design=design, tier=tier,
                    schedule_sha256=PIN, arms=[dict(a, approved=True) for a in evidence])
    require(same(review, expected), 'review mismatch or missing approval')
    return review


def evaluate(folder, tier, *, safety, audit, safety_pin, audit_pin):
    """Each pin is a trusted (canonical reviewer ID, SHA-256 of review bytes) pair."""
    require(all(type(pin) is tuple and len(pin) == 2 for pin in (safety_pin, audit_pin)),
            'both review pins required')
    require(safety_pin[0] != audit_pin[0], 'reviewers must be independent')
    require(not Path(safety).samefile(audit), 'separate review files required')
    validated = validate(folder, 'null', tier)
    # Both reviews bind every raw file hash, run, assignment and exact time.
    # Wall clock decimals are already bound through pending.json.
    evidence = [{k: v for k, v in arm.items() if k not in ('launch', 'cleanup')}
                for arm in validated]
    safe = _review(safety, safety_pin, 'safety', tier, evidence)
    checked = _review(audit, audit_pin, 'audit', tier, evidence)
    # The independent counter pass must have consumed exactly the bytes
    # approved by both reviewers, even if a file changed between reads.
    reports = collect_report(folder, 'null', tier)
    coverage = []
    for raw, report in zip(validated, reports, strict=True):
        require(same(report['run_id'], raw['run_id']) and same(report['hashes'], raw['hashes']),
                'counter report differs from reviewed evidence')
        count = len(report['samples'])
        require(count == (3 if raw['arm']=='B' else 0), 'counter coverage')
        coverage.append(dict(run_id=raw['run_id'], hashes=raw['hashes'], sample_pairs=count))
    normalized = frozen()
    for arm, raw, s, a in zip(normalized, validated, safe['arms'], checked['arms'], strict=True):
        arm.update(run_id=raw['run_id'], extra_tier=raw['extra_tier'],
                   safety_ok=s['approved'], audit_ok=a['approved'])
        for row, us in zip(arm['rows'], raw['prompt_us'], strict=True):
            row['prompt_us'] = us
    result = score(dict(tier=tier, arms=normalized))
    result.update(counter_coverage=coverage, schedule_sha256=PIN, safety_pin=safety_pin, audit_pin=audit_pin)
    return result
