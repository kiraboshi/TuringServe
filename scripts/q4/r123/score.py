"""Offline decision layer for an independently audited R123 study."""
from fractions import Fraction as F
from statistics import median
import hashlib
import json
from pathlib import Path
import re
import sys
import history

def require(condition, reason):
    if not condition:
        raise ValueError(reason)

raw = Path(__file__).with_name('matrix.json').read_bytes()
require(hashlib.sha256(raw).hexdigest() == '4cd5659ae309582abde0b9d4dc9e850a49b4e237ad3cc186f03e6e770d2a0bdd', 'roster drift')
ROSTER = {r['sid']:r for r in json.loads(raw)}
ORDERS = {'off_on':(0,1), 'on_off':(3,2)}
BLOCK_ORDER=(5,14,1,9,12,3,16,7,11,2,10,15,6,4,13,8)
LIMIT = F(1,50)
GATES = ('guards','timing','pressure','thermal','cleanup','tokens','restore','truth','history')
CONTROLS = ('unrelated','one_shot')

def attestation_digest(arm):
    fields=('sid','arm','block','run','hint','hint_action','launch_ns','cleanup_ns',
            'server_log_sha256','task_ids','history_sha256','rows','audit')
    return history.digest({k:arm[k] for k in fields})


def validate(arms):
    index, identities, blocks = {}, set(), {}
    windows={}
    log_ids=set()
    for arm in arms:
        sid,i = arm['sid'],arm['arm']
        require(type(sid) is int and sid in ROSTER and type(i) is int and 0<=i<4,'session or arm')
        require((sid,i) not in index,'duplicate arm')
        require(arm['hint'] is (i in (1,2)), 'arm order')
        require(all(arm['audit'].get(k) is True for k in GATES),'failed or missing audit')
        require(isinstance(arm['run'],str) and arm['run'] and arm['run'] not in identities,'reused run')
        identities.add(arm['run'])
        block=arm['block']
        require(isinstance(block,str) and block and blocks.setdefault(sid,block)==block,'mixed blocks')
        require(re.fullmatch('[0-9a-f]{64}',arm['history_sha256']), 'history digest')
        entry=ROSTER[sid]
        require(arm['hint_action'] is (entry['eligible'] and arm['hint']), 'hint action')
        require(len(arm['rows'])==entry['dispatch'],'row count')
        start,end=arm['launch_ns'],arm['cleanup_ns']
        require(type(start) is int and type(end) is int and 0<start<end<=start+180_000_000_000,'arm window')
        windows[sid,i]=start,end
        times={}
        for j,(r,p) in enumerate(zip(arm['rows'],entry['transitions'])):
            require(r['kind']==p['kind'] and r['request']==p['hint_request' if arm['hint'] else 'request'],
                    'request or session mismatch')
            require(r['answer']==p['answer'] and r['done'] is True and r['finish']=='stop'
                    and all(type(r[k]) is int and r[k]==p[k] for k in ('lcp','total')),'response parity')
            require(type(r['wall_ns']) is int and r['wall_ns']>0,'duration')
            if 1<=j<=entry['timed']:
                times[p['kind']]=r['wall_ns']
        require(history.digest(arm['history'])==arm['history_sha256']==history.digest(history.expected(entry,arm['hint'])),
                'ordered checkpoint history')
        # All requests consume the arm budget, including unscored diagnostics.
        elapsed=sum(row['wall_ns'] for row in arm['rows'])
        require(elapsed<=end-start,'all rows exceed arm duration')
        require(elapsed<=120_000_000_000,'all rows exceed request window')
        log_id=arm['server_log_sha256']
        require(re.fullmatch('[0-9a-f]{64}',log_id) and log_id not in log_ids,'log identity')
        log_ids.add(log_id)
        tasks=arm['task_ids']
        require(len(tasks)==len(set(tasks))==entry['dispatch'] and
                all(isinstance(t,str) and t.isdecimal() for t in tasks),'task identity')
        require(arm['attestation_sha256']==attestation_digest(arm),'attestation drift')
        index[sid,i]=(times,arm['history_sha256'])
    require(len(index)==64,'missing arm')
    require(len(set(blocks.values()))==16,'shared block')
    previous=0
    for sid in BLOCK_ORDER:
        for i in range(4):
            start,end=windows[sid,i]
            require(start>previous and (i==0 or start-previous>=45_000_000_000),'arm chronology')
            previous=end
        require(previous-windows[sid,0][0]<=720_000_000_000,'block duration')
    for sid,entry in ROSTER.items():
        if not entry['eligible']:
            require(len({index[sid,i][1] for i in range(4)})==1,'short checkpoint drift')
    return index

def contrast(index,sid,name):
    a,b=ORDERS[name]
    off,on=index[sid,a][0],index[sid,b][0]
    e=ROSTER[sid]
    keys=CONTROLS if e['eligible'] else off.keys()
    co,cn=(sum(x[k] for k in keys) for x in (off,on))
    controls={k:dict(off_ns=off[k],on_ns=on[k],regression=F(on[k],off[k])-1,
                     flagged=F(on[k],off[k])-1>LIMIT) for k in keys}
    return dict(controls=controls,sid=sid,order=name,eligible=e['eligible'],length_class=e['n'],
                edit_offset=e['delta'],retries=e['retries'],off_ns=sum(off.values()),on_ns=sum(on.values()),
                reduction=1-F(sum(on.values()),sum(off.values())),control_off_ns=co,control_on_ns=cn,
                control_regression=F(cn,co)-1,turn_delta_ns={k:on[k]-off[k] for k in off})

def summary(rows):
    med=median(r['reduction'] for r in rows)
    capped=median(r['reduction'] if r['eligible'] else min(F(0),r['reduction']) for r in rows)
    wins=sum(r['eligible'] and r['reduction']>0 for r in rows)
    pooled=F(sum(r['control_on_ns'] for r in rows),sum(r['control_off_ns'] for r in rows))-1
    worst=max(r['control_regression'] for r in rows)
    return dict(pairs=len(rows),median_reduction=med,capped_short_median=capped,wins=wins,pooled_regression=pooled,
                worst_session_regression=worst,controls_ok=max(worst,pooled)<=LIMIT)

def score(arms):
    index=validate(arms)
    pairs=[contrast(index,sid,name) for name in ORDERS for sid in ROSTER]
    results={}
    for name in (*ORDERS,'combined'):
        group=[r for r in pairs if name=='combined' or r['order']==name]
        s=summary(group)
        s['passes']=s['median_reduction']>=F(1,10) and s['wins']>=(24 if name=='combined' else 12) and s['controls_ok']
        for key in ('length_class','edit_offset','retries'):
            s[key]={v:summary([r for r in group if r[key]==v]) for v in sorted({r[key] for r in group})}
        results[name]=s
    passed=all(s['passes'] for s in results.values())
    flags=[dict(sid=r['sid'],order=r['order'],kind=k,**c)
           for r in pairs for k,c in r['controls'].items() if c['flagged']]
    robust=all(s['capped_short_median']>=F(1,10) for s in results.values())
    status=('no-go' if not passed else 'inconclusive' if not robust else
            'gate pass with flags' if flags else 'pilot design only')
    classes=[n for n in (40,48) if passed and robust and not flags and all(s['length_class'][n]['median_reduction']>0
             and s['length_class'][n]['controls_ok'] for s in results.values())]
    return dict(status=status,control_flags=flags,study_pass=passed,eligible_for_pilot_design=classes,orders=results,contrasts=pairs)

if __name__=='__main__':
    print(json.dumps(score(json.loads(Path(sys.argv[1]).read_text())),default=str,indent=2))
