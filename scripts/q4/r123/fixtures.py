"""Synthetic, fully scripted R123 sessions. No inference or network."""
import hashlib
import json
import random
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from r114_opener import fixture, signature

# Table rows, target key relative to end, padding after edit, exact retry count.
DESIGN = [
 (16,13,0,0),(16,11,1,1),(16,11,0,2),(16,8,0,0),
 (40,13,0,0),(40,11,2,1),(40,11,1,2),(40,11,0,0),(40,9,0,1),(40,8,0,2),
 (48,13,0,2),(48,11,2,0),(48,11,1,1),(48,11,0,2),(48,9,0,0),(48,8,0,1)]
ORDER = [5,14,1,9,12,3,16,7,11,2,10,15,6,4,13,8]

def sequence(sid,hint):
    if type(sid)!=int or not 1<=sid<=16 or type(hint)!=bool:
        raise ValueError('session or hint')
    n,d,pad,retries=DESIGN[sid-1]
    key=n-d
    def table(noun):
        rng=random.Random('R123-v1/%02d/%s'%(sid,noun))
        values=rng.sample(range(1000,10000),n)
        intro='Look up' if noun=='Item' else 'Read all'
        prompt=intro+' the following entries. Reply with just the four digits.\n'
        for i,v in enumerate(values):
            prompt+=f'{noun} {i:02d} = '+(' ' if i>=n-pad else '')+str(v)+'\n'
        return prompt+f'{noun} {key:02d} =',str(values[key])
    original,old=table('Item')
    new=str(int(old[0])%9+1)+old[1:]
    edited=original.replace('= '+old+'\n','= '+new+'\n')
    part,a=table('Part')
    code,b=table('Code')
    base,minutes=fixture(48,False,0)
    def user(prompt):
        return [dict(role='user',content=prompt)]
    def chat(prompt,answer):
        return user(prompt)+[dict(role='assistant',content=answer)]+base['messages']
    timed=[('opener',user(original),old),('append',chat(original,old),minutes)]
    timed.extend((f'retry_{i+1}',chat(original,old),minutes) for i in range(retries))
    timed.extend([('edit',user(edited),new),('continue',chat(edited,new),minutes),
                  ('unrelated',user(part),a),('return',chat(edited,new),minutes),
                  ('one_shot',user(code),b)])
    yield 'warmup',base,minutes
    for truth in (False,True):
        for name,messages,answer in timed:
            body=dict(base,messages=messages,cache_prompt=not truth and name!='one_shot')
            if hint and not truth and name=='opener':
                body['shared_prefix_opener']=True
            yield ('truth_' if truth else '')+name,body,answer

if __name__=='__main__':
    for sid in ORDER:
        for h in (False,True):
            for name,body,answer in sequence(sid,h):
                print(json.dumps(dict(session=sid,hint=h,kind=name,body=body,answer=answer)))
