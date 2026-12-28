"""Validate generated sessions and, when supplied, the CPU renderer records."""
from fixtures import DESIGN, ORDER, sequence, signature
import json
from pathlib import Path
from collections import Counter

def prefix(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y), min(len(a),len(b)))

def verify(records=None):
    if not __debug__: raise RuntimeError('assertions required')
    assert sorted(ORDER)==list(range(1,17)) and len(set(DESIGN))==16
    seen=set()
    used=set()
    output=[]
    for sid,(n,d,pad,r) in enumerate(DESIGN,1):
        off,on=[list(sequence(sid,h)) for h in (False,True)]
        length=11*n+42+pad
        c=length-128
        edit=11*(n-d)+36
        eligible=c>269
        timed=7+r
        assert len(off)==len(on)==2*timed+1
        assert len(set(answer for name,_,answer in off if name in ('opener','edit','unrelated','one_shot')))==4
        assert [k for k,b,a in off[1:timed+1]]==['opener','append']+[f'retry_{i+1}' for i in range(r)]+['edit','continue','unrelated','return','one_shot']
        distinct={signature(b['messages']) for _,b,a in off[1:timed+1]}
        assert len(distinct)==6 and not seen.intersection(distinct)
        seen.update(distinct)
        prior=[]
        transitions=[]
        for i,(name,b,a) in enumerate(off):
            expected=dict(b,shared_prefix_opener=True) if i==1 else b
            assert on[i]==(name,expected,a)
            if 1<=i<=timed:
                assert off[i+timed]==('truth_'+name,dict(b,cache_prompt=False),a)
                assert b['cache_prompt']==(name!='one_shot')
            assert all(m['role']=='user' or m['role']=='assistant' for m in b['messages'])
            if records is None:continue
            used.update((signature(b),signature(expected)))
            rec=records[signature(b)]
            assert rec==records[signature(expected)] and rec['cache']==b['cache_prompt']
            ids=rec['ids']
            kind=name.removeprefix('truth_')
            chat=len(b['messages'])>1
            total=33 if not i else length+26 if chat else length
            lcp=prefix(prior,ids)
            want=0 if not i else length+4 if kind in ('append','continue') else total if kind.startswith('retry') else edit if kind=='edit' else 16
            assert (len(ids),lcp,rec['before_user'],rec['before_think'])==(total,want,length+6 if chat else 13,-1),(sid,name,len(ids),total,lcp,want)
            if kind=='opener': original=ids
            if kind=='edit':assert [k for k,(x,y) in enumerate(zip(original,ids)) if x!=y]==[edit]
            prior=ids+[15+int(ch) for ch in a]
            transitions.append(dict(kind=name,total=total,lcp=lcp,request=signature(b),hint_request=signature(expected),answer=a))
        output.append(dict(sid=sid,n=n,key=n-d,pad=pad,retries=r,timed=timed,dispatch=len(off),guards=len(off)+2,
                           length=length,candidate=c,edit=edit,delta=edit-c,eligible=eligible,transitions=transitions))
    if records is not None:assert used==set(records)
    return output

def verify_matrix(matrix):
    if not __debug__: raise RuntimeError('assertions required')
    specs=verify()
    assert len(matrix)==len(specs)
    for row,spec in zip(matrix,specs):
        assert dict(row,transitions=[])==spec
        sid=spec['sid']
        n=spec['length']
        pairs=zip(sequence(sid,False),sequence(sid,True),row['transitions'],strict=True)
        for (name,off,answer),(_,on,_),pin in pairs:
            kind=name.removeprefix('truth_')
            total=33 if kind=='warmup' else n+26 if len(off['messages'])>1 else n
            lcp=0 if kind=='warmup' else n+4 if kind in ('append','continue') else total if kind.startswith('retry') else spec['edit'] if kind=='edit' else 16
            assert pin==dict(kind=name,total=total,lcp=lcp,request=signature(off),
                             hint_request=signature(on),answer=answer)


if __name__=='__main__':
    verify_matrix(json.loads(Path(__file__).with_name('matrix.json').read_text()))
    print('16 synthetic sessions verified')
