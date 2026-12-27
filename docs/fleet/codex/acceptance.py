"""Recover original draft matches from single-slot checkpoint replay traces."""
import json, re, sys
from collections import Counter

def reconstruct(lines):
    steps=None
    for line in lines:
        fields={k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',line)}
        if 'Q4TRACE graph phase=prompt' in line:
            steps=[]
            serial_us=0
        elif 'Q4TRACE draft call=' in line:
            n=fields['n_draft']
            steps.append(dict(draft=n,match=n,verify_us=0,replay_us=0))
        elif 'Q4TRACE graph phase=decode' in line:
            assert fields['n_rs_seq']==0 and fields['ret']==0
            w=fields['n_tokens']
            if fields['recompute']:
                # replay includes previous token, matched prefix, and target correction
                assert steps[-1]['verify_us'] and not steps[-1]['replay_us']
                assert 0<=w-2<steps[-1]['draft']
                steps[-1].update(match=w-2,replay_us=fields['wall_us'])
            elif w==1:
                serial_us+=fields['wall_us']
            else:
                assert w==steps[-1]['draft']+1 and not steps[-1]['verify_us']
                steps[-1]['verify_us']=fields['wall_us']
        elif 'draft acceptance =' in line:
            acc,total=map(int,re.search(r'(\d+) accepted /\s*(\d+) generated',line).groups())
            assert total==sum(s['draft'] for s in steps) and all(s['verify_us'] for s in steps)
            matches=sum(s['match'] for s in steps)
            replay=sum(bool(s['replay_us']) for s in steps)
            out=dict(calls=len(steps),draft=total,reported=acc,original_matches=matches,replays=replay,
                     histogram=dict(Counter(s['match'] for s in steps)),
                     conditional=[(sum(s['match']>=i for s in steps),
                                   sum(s['draft']>=i and s['match']>=i-1 for s in steps))
                                  for i in range(1,max(s['draft'] for s in steps)+1)],
                     verify_ms=sum(s['verify_us'] for s in steps)/1000,
                     replay_ms=sum(s['replay_us'] for s in steps)/1000,serial_ms=serial_us/1000)
            yield out
            steps=None

if __name__=='__main__':
    with open(sys.argv[1]) as f: print(json.dumps(list(reconstruct(f)),indent=2))
