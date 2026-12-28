"""Offline optional-monitor overhead gate on independently audited null arms."""
from fractions import Fraction as F
from statistics import median
from pathlib import Path
import hashlib,json,sys

PIN='656dde0b2df6f1d141ea7ac3f54a319efe60243f14735dfc75d322ff67e80207'
def require(ok,why):
    if not ok:
        raise ValueError(why)

def require_extra_tier(tier):
    require(type(tier) is str and tier.strip()==tier and tier,'tier')
    require(tier!='safety-only','reserved extra tier')

def unique(items):
    obj=dict(items)
    require(len(obj)==len(items),'duplicate JSON key')
    return obj

def frozen():
    raw=Path(__file__).with_name('predicted.json').read_bytes()
    require(hashlib.sha256(raw).hexdigest()==PIN,'projection drift')
    return json.loads(raw)['null']

def same(a,b):
    if type(a) is not type(b): return False
    if type(b) is dict: return a.keys()==b.keys() and all(same(a[k],v) for k,v in b.items())
    if type(b) is list: return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b

def score(data):
    require(type(data) is dict and set(data)=={'tier','arms'},'input schema')
    tier=data['tier']
    require_extra_tier(tier)
    arms=data['arms']
    require(type(arms) is list and len(arms)==16,'need 16 ordered null arms')
    ids=set()
    rates=[]
    for i,(arm,ref) in enumerate(zip(arms,frozen(),strict=True)):
        require(type(arm) is dict,'arm')
        a=arm.copy()
        rid=a.pop('run_id',None)
        require(type(rid) is str and rid and rid.strip()==rid and rid not in ids,'run identity')
        ids.add(rid)
        require(a.pop('safety_ok',None) is True and a.pop('audit_ok',None) is True,'safety or audit')
        require(same(a.pop('extra_tier',False),tier if ref['arm']=='B' else None),'monitor assignment')
        rows=a.get('rows')
        require(type(rows) is list and len(rows)==3 and all(type(r) is dict for r in rows),'three rows')
        a['rows']=[r.copy() for r in rows]
        us=[r.pop('prompt_us',None) for r in a['rows']]
        require(all(type(t) is int and t>0 for t in us),'positive integer prompt_us')
        require(same(a,ref),f'null fixture mismatch at arm {i}')
        rates.append([F(t,r['prompt_n']) for t,r in zip(us,rows)])
    shifts=[]
    cells={}
    for i in range(0,16,2):
        left,right=arms[i:i+2]
        order=left['arm']+right['arm']
        require(order in ('AB','BA'),'adjacent pair')
        a,b=(i,i+1) if order=='AB' else (i+1,i)
        for pos in (1,2):
            row=left['rows'][pos]
            require(same(row['request'],right['rows'][pos]['request']),'unmatched hash')
            key=row['request']
            d=rates[b][pos]/rates[a][pos]-1
            cells.setdefault(key,{'AB':[],'BA':[]})[order].append(d)
            shifts.append(dict(block=i//4,pair='01' if i%4==0 else '23',order=order,
                probe_position=pos,request=key,baseline_run=arms[a]['run_id'],extra_run=arms[b]['run_id'],d=d))
    require(len(shifts)==16 and len(cells)==2 and all(len(v)==4 for c in cells.values() for v in c.values()),'incomplete shifts')
    med=median(s['d'] for s in shifts)
    by_hash={k:{o:median(v) for o,v in c.items()} for k,c in cells.items()}
    limit=F(1,50)
    veto=[k for k,m in by_hash.items() if min(m.values())>limit or max(m.values())< -limit]
    flags=[s.copy() for s in shifts if abs(s['d'])>limit]
    return dict(tier=tier,median=med,median_pass=abs(med)<F(1,200),by_hash=by_hash,
                consistent_veto=veto,flags=flags,shifts=shifts,
                overhead_pass=abs(med)<F(1,200) and not veto)

if __name__=='__main__':
    data=json.loads(Path(sys.argv[1]).read_text(),object_pairs_hook=unique)
    print(json.dumps(score(data),default=str,indent=2))
