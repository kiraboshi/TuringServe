"""Read-only identity check before independent reviews. No launch or approval path."""
from hashlib import sha256
from pathlib import Path
import re

from overhead import PIN, require, same
from validate import parse, validate


def check_launches(folder, design, tier, *, roster, trusted_pin, primed_extra=None):
    """trusted_pin is (supervisor, collection ID, boot ID, SHA-256 of roster bytes)."""
    require(type(trusted_pin) is tuple and len(trusted_pin)==4 and
            all(type(x) is str and x and x.strip()==x for x in trusted_pin),'trusted launch pin')
    if design=='null':
        require(tier!='safety-only','reserved extra tier')
    if design=='primed':
        require((tier=='safety-only' and primed_extra is None) or
                (tier!='safety-only' and primed_extra==tier),'primed tier mismatch')
    supervisor,collection,boot,digest=trusted_pin
    require(re.fullmatch('[0-9a-f]{64}',digest) is not None,'roster digest')
    source=Path(roster)
    require(source.is_file() and not source.is_symlink() and
            not source.resolve().is_relative_to(Path(folder).resolve()),'external launch roster')
    raw=source.read_bytes()
    require(sha256(raw).hexdigest()==digest,'untrusted launch bytes')
    record=parse(raw)
    arms=validate(folder,design,tier,primed_extra)
    keys=('run_id','block','position','arm','hint','extra_tier','pid','start_ticks')
    expected=dict(supervisor=supervisor,collection=collection,boot_id=boot,clk_tck=100,
                  schedule_sha256=PIN,design=design,tier=tier,
                  launches=[{k:a[k] for k in keys} for a in arms])
    require(same(record,expected),'launch roster mismatch')
    return dict(launch_pin=trusted_pin,design=design,tier=tier,schedule_sha256=PIN,
                arms=[dict(row,hashes=a['hashes']) for row,a in zip(record['launches'],arms,strict=True)])
