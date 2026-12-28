"""Offline paired prompt timing descriptions for the frozen primed layer."""
from fractions import Fraction
from pathlib import Path
from statistics import median

from counters import collect_report
from integrate import _review, evaluate
from overhead import PIN, require, same
from validate import both, schedule, validate


def analyze(folder, *, safety, audit, safety_pin, audit_pin, extra_tier=None,
            null_folder=None, null_reviews=None):
    """Accept raw folders and independent review pins only. Never accept a cached verdict."""
    require(all(type(pin) is tuple and len(pin)==2 for pin in (safety_pin,audit_pin)),
            'both review pins required')
    require(safety_pin[0]!=audit_pin[0] and not Path(safety).samefile(audit),
            'independent reviews required')
    qualification = None
    if extra_tier is None:
        require(null_folder is None and null_reviews is None,'unexpected null input')
        tier = 'safety-only'
        arms = validate(folder,'primed',tier)
    else:
        tier = extra_tier
        require(type(tier) is str and tier!='safety-only' and null_folder is not None
                and type(null_reviews) is dict
                and set(null_reviews)=={'safety','audit','safety_pin','audit_pin'},
                'reviewed null evidence required')
        gate = evaluate(null_folder,tier,**null_reviews)
        require(gate['overhead_pass'] is True,'null tier failed')
        all_arms = both(null_folder,folder,tier,tier)
        for arm,record in zip(all_arms[:16],gate['counter_coverage'],strict=True):
            require(same(arm['hashes'],record['hashes']) and arm['run_id']==record['run_id'],
                    'null evidence changed')
        arms = all_arms[16:]
        qualification = {k:gate[k] for k in ('safety_pin','audit_pin','schedule_sha256')}
    evidence = [{k:v for k,v in arm.items() if k not in ('launch','cleanup')} for arm in arms]
    _review(safety,safety_pin,'safety',tier,evidence,design='primed')
    _review(audit,audit_pin,'audit',tier,evidence,design='primed')
    reports = collect_report(folder,'primed',tier,extra_tier)
    coverage = []
    for arm,report in zip(arms,reports,strict=True):
        require(same(arm['hashes'],report['hashes']) and arm['run_id']==report['run_id']
                and len(report['samples'])==(5 if extra_tier else 0),'primed counter mismatch')
        coverage.append(dict(run_id=arm['run_id'],hashes=arm['hashes'],sample_pairs=len(report['samples'])))
    frozen = schedule()['primed']
    shifts = []
    cells = {}
    for i in range(0,16,2):
        order = arms[i]['arm']+arms[i+1]['arm']
        require(order in ('AB','BA'),'pair order')
        off,on = (i,i+1) if order=='AB' else (i+1,i)
        for pos in (2,4):
            row = frozen[off]['rows'][pos]
            key = row['request']
            n = row['prompt_n']
            other = frozen[on]['rows'][pos]
            require(key==other['request'] and n==other['prompt_n'] and not row['cache']
                    and row['kind'] in ('truth_continue','truth_unrelated'),'probe identity')
            a,b = arms[off]['prompt_us'][pos],arms[on]['prompt_us'][pos]
            d = Fraction(b,a)-1  # Matched processed token counts cancel.
            cells.setdefault(key,{'AB':[],'BA':[]})[order].append(d)
            shifts.append(dict(block=i//4,pair='01' if i%4==0 else '23',order=order,
                               probe_position=pos//2,kind=row['kind'],request=key,prompt_n=n,
                               off_run=arms[off]['run_id'],on_run=arms[on]['run_id'],
                               off_us=a,on_us=b,delta_us=b-a,d=d))
    require(len(shifts)==16 and len(cells)==2 and
            all(len(ds)==4 for cell in cells.values() for ds in cell.values()),'incomplete primed cells')
    return dict(design='primed',tier=tier,schedule_sha256=PIN,safety_pin=safety_pin,
                audit_pin=audit_pin,null_review_pins=qualification,counter_coverage=coverage,
                shifts=shifts,by_hash={k:{o:median(ds) for o,ds in c.items()} for k,c in cells.items()})
