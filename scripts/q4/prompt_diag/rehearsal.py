"""Read-only two-layer rehearsal. No recorder, signer or launch entry point."""
from pathlib import Path

from counters import collect_report
from integrate import _review, evaluate
from launch_records import check_launches
from overhead import require, same
from primed import analyze
from validate import both


def _preflight(layer, roster, arms, reviews, tier):
    require(set(reviews)=={'audit','safety','audit_pin','safety_pin'},'review fields')
    for role in ('safety','audit'):
        pin=reviews[role+'_pin']
        require(type(pin) is tuple and len(pin)==2,'review pin')
    require(len({reviews['audit_pin'][0],reviews['safety_pin'][0],roster['launch_pin'][0]})==3,
            'separate supervisor and reviewers required')
    require(not Path(reviews['audit']).samefile(reviews['safety']),'distinct review files')
    evidence=[]
    for original,arm in zip(roster['arms'],arms,strict=True):
        require(same(original,{k:arm[k] for k in original}),'evidence changed after roster check')
        evidence.append({k:v for k,v in arm.items() if k not in ('launch','cleanup')})
    for role in ('audit','safety'):
        _review(reviews[role],reviews[role+'_pin'],role,tier,evidence,design=layer)


def rehearse(null_folder,primed_folder,tier,*,null_launch,primed_launch,
             null_reviews,primed_reviews,primed_extra=None):
    """Check two independently pinned comparisons before evaluating either layer."""
    require(primed_extra is None or primed_extra==tier,'fixed primed tier')
    p_tier=primed_extra or 'safety-only'
    # Freeze the caller-supplied paths and pins for every repeated check.
    null_reviews=dict(null_reviews)
    primed_reviews=dict(primed_reviews)
    for launch in (null_launch,primed_launch):
        require(set(launch)=={'roster','trusted_pin'},'roster fields')
        path=Path(launch['roster']).resolve()
        require(all(not path.is_relative_to(Path(folder).resolve())
                    for folder in (null_folder,primed_folder)),'roster inside evidence')
    n=check_launches(null_folder,'null',tier,**null_launch)
    p=check_launches(primed_folder,'primed',p_tier,primed_extra=primed_extra,**primed_launch)
    require(n['launch_pin'][2]==p['launch_pin'][2],'different boot clocks')
    arms=both(null_folder,primed_folder,tier,primed_extra)
    _preflight('null',n,arms[:16],null_reviews,tier)
    _preflight('primed',p,arms[16:],primed_reviews,p_tier)
    for folder,record,extra in ((null_folder,n,None),(primed_folder,p,primed_extra)):
        reports=collect_report(folder,record['design'],record['tier'],extra)
        for row,report in zip(record['arms'],reports,strict=True):
            require(same(row['hashes'],report['hashes']) and row['run_id']==report['run_id'],
                    'counters differ from roster evidence')
    gate=evaluate(null_folder,tier,**null_reviews)
    result=dict(null=gate,primed=None,null_launch_pin=n['launch_pin'],primed_launch_pin=p['launch_pin'])
    if primed_extra is None:
        result['primed']=analyze(primed_folder,**primed_reviews)
    elif gate['overhead_pass']:
        result['primed']=analyze(primed_folder,**primed_reviews,extra_tier=tier,
                                 null_folder=null_folder,null_reviews=null_reviews)
    return result
