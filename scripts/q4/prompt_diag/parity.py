"""Offline fixture projections only. No transport or model dependency."""
from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parent

def signature(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def require(ok,reason):
    if not ok: raise ValueError(reason)

raw=(ROOT/'fixtures.json').read_bytes()
require(hashlib.sha256(raw).hexdigest()=='be9a608f4e61239f9f329cce8e34c7360016e03419181157360ab3843c9849d7','fixture drift')
CATALOG=json.loads(raw)
PROBES=('unrelated','continue')
def project(design,on,order=PROBES):
    require(design in ('null','primed') and type(on) is bool,'design')
    require(sorted(order)==sorted(PROBES),'probe roster')
    hint=design=='primed' and on
    names=['warmup']
    for k in order:
        if design=='primed': names.append('opener')
        names.append('truth_'+k)
    live=[]; prior=None; rows=[]
    for name in names:
        cached=name=='opener'
        flag=cached and hint
        fixture=CATALOG[name+('_on' if flag else '')]
        body,answer,n=fixture['body'],fixture['answer'],fixture['length']
        key=signature(body)
        require(body['cache_prompt'] is cached and body.get('shared_prefix_opener',False) is flag,'policy')
        # Frozen common prefixes for this synthetic set only.
        lcp=0 if prior is None else (443 if {prior,name}=={'opener','truth_continue'} else 16)
        if cached:
            require(n==570 and len(live)==1 and lcp<live[0],'unexpected prime')
            saves=[13,442 if flag else 570]
        else:
            saves=[{33:29,570:442,596:592}[n]]
        events=[['invalidate',k,0] for k in live]+[['save',k,j+1] for j,k in enumerate(saves)]
        rows.append(dict(kind=name,request=key,messages=signature(body['messages']),tokens=fixture['tokens'],
                         answer=answer,lcp=lcp,prompt_n=n,cache_n=0,cache=cached,hint=flag,
                         disk=0,tail=None,events=events,release=n+len(answer)))
        live=saves
        prior=name
    return rows

def check(design,on,order,observed):
    require(json.dumps(observed,sort_keys=True)==json.dumps(project(design,on,order),sort_keys=True),'projection mismatch')

def pair(design,order=PROBES):
    a,b=[project(design,h,order) for h in (False,True)]
    for i,(x,y) in enumerate(zip(a,b,strict=True)):
        diff={k for k in x if x[k]!=y[k]}
        allowed={j:({'request','hint','events'} if j%2 else {'events'}) for j in range(1,5)} if design=='primed' else {}
        require(diff==allowed.get(i,set()),'pair drift')
    return a,b

ORDERS=('ABBA','BAAB','ABAB','BABA')
def schedule(design):
    # Complementary pairs within each layer. A/B are optional monitoring
    # off/on for null, opener flag absent/present for primed.
    for block,arms in enumerate(ORDERS):
        order=PROBES if block<2 else PROBES[::-1]
        variants=pair(design,order)
        for pos,arm in enumerate(arms):
            yield dict(block=block,position=pos,arm=arm,order=order,rows=variants[arm=='B'])

if __name__=='__main__':
    print(json.dumps({d:list(schedule(d)) for d in ('null','primed')},indent=2))
