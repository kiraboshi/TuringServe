"""Private R114 evidence contract. One fresh server per six-request arm."""
import json,re,time
from cold_screen import MODEL,digest
from length_screen import cases
from rotated_project import pressure,require,number

ORDER=(False,True,True,False)
SIZES={16:218,48:570,80:922}
KINDS=('warmup','opener','changed','repeat','append','unrelated')

def fixture(size,hint,pos):
    require(type(size) is int and size in SIZES and type(hint) is bool,'size or hint')
    data=list(cases(size))
    prompt,answer=data[(3,0,1,2,2,3)[pos]]
    messages=[dict(role='user',content=prompt)]
    if pos==4:
        messages.extend([dict(role='assistant',content=answer),dict(role='user',content=data[3][0])])
        answer=data[3][1]
    body=dict(model=MODEL,messages=messages,temperature=0,seed=42,max_tokens=16,stream=True,cache_prompt=pos!=0)
    if pos==1 and hint:
        body['shared_prefix_opener']=True
    return body,answer

def signature(obj):
    return digest(json.dumps(obj,sort_keys=True,separators=(',',':')))

def evidence(text,pos):
    launches=re.findall(r'id\s+0 \| task (\d+) \| processing task',text)
    require(len(launches)==pos+1 and len(set(launches))==len(launches),'task count')
    task=launches[-1]
    lines='\n'.join(line for line in text.splitlines() if f'| task {task} |' in line)
    match,=re.findall(r'r114 cache=(\d+) hint=(\d+) tokens=(\d+) lcp=(\d+) disk=(\d+)',lines)
    cache,hint,total,lcp,disk=map(int,match)
    events=checkpoint_events(lines)
    created=[n for op,n,x in events if op=='save']
    restored=[[n,x] for op,n,x in events if op=='restore']
    return dict(task=task,cache=cache,hint=hint,total=total,lcp=lcp,disk=disk,created=created,restored=restored,events=events)

def checkpoint_events(lines):
    events=[]
    for line in lines.splitlines():
        if 'context checkpoint' not in line:
            continue
        msg=line.rsplit(' | ',1)[-1]
        action,lo,hi,n,extra=re.fullmatch(
            r'(.*?) context checkpoint(?: [12] of 2)? \(pos_min = (\d+), pos_max = (\d+), n_tokens = (\d+), (.*?)size = [0-9.]+ MiB\)',msg).groups()
        n=int(n)
        require(int(lo)==int(hi)==n-1,'unexpected recurrent checkpoint extent')
        if action=='created':
            rank,=re.findall(r'created context checkpoint ([12]) of 2 ',msg)
            op,x='save',int(rank)
            require(not extra,'save fields')
        elif action=='restored':
            op,x='restore',int(re.fullmatch(r'n_past = (\d+), ',extra)[1])
        elif action=='erased invalidated':
            op,x='invalidate',int(re.fullmatch(r'n_swa = 0, pos_next = (\d+), ',extra)[1])
        else:
            require(action=='erasing old' and not extra,'unknown checkpoint operation')
            op,x='evict',None
        events.append([op,n,x])
    return events

def validate(r,pos,size,hint,last):
    body,answer=fixture(size,hint,pos)
    require(r['position']==pos and r['kind']==KINDS[pos] and r['request_sha256']==signature(body)
            and r['prompt_sha256']==signature(body['messages']) and r['text_sha256']==digest(answer)
            and r['finish']=='stop' and r['done'] is True and r['match'] is True,'request or output parity')
    t=r['timings']
    c,n,p=[t[k] for k in ('cache_n','prompt_n','predicted_n')]
    require(all(type(v) is int for v in (c,n,p)) and c>=0 and n>0 and p==len(answer)+1,'token counts')
    e=r['evidence']
    total=SIZES[size]
    require(e['disk']==0 and e['cache']==int(pos!=0) and e['hint']==int(pos==1 and hint)
            and 0<=c<=e['lcp']<=e['total']==c+n,'policy or LCP')
    if pos==4:
        require(total<=e['lcp'] and total<e['total']<2048,'not an appended turn')
    else:
        require(c+n==(33 if pos in (0,5) else total),'fixture length')
    if pos in (0,1): require(c==0 and not e['restored'],'nonfresh opener')
    if pos==1:
        target=total-128 if hint and size!=16 else total
        require(e['created']==[13,target],'opener checkpoint placement')
    if pos==2: require(13<e['lcp']<total,'changed prompt')
    if pos==3: require(e['lcp']==total,'exact repeat')
    if pos==5: require(e['lcp']<=16 and c<=13,'unrelated control')
    require(len(e['restored'])<=1 and all(0<a<=e['lcp'] and a==b==c for a,b in e['restored'])
            and (not c or e['restored'] or pos==4 and c==e['lcp']),'checkpoint restore')
    require(all(0<x<=e['total'] for x in e['created']),'checkpoint range')
    require(all(number(r[k]) for k in ('start_s','end_s','send_s','ttft_ms','wall'))
            and last<r['start_s']<=r['send_s']<r['end_s']<=120
            and 0<r['ttft_ms']<=1000*(r['end_s']-r['start_s']),'row timing')
    require(all(number(t[k]) and t[k]>0 for k in ('predicted_ms','prompt_ms')),'server timing')
    pressure(r,r['end_s']-r['start_s'])

def history_check(rows):
    """For these non-SWA text fixtures only, require n_tokens == n_past == cache_n
    on restores. Exclude clipped or adjusted restores even when valid elsewhere.
    Exact append can reuse the live tail without restoring a checkpoint.
    """
    live=[]
    for r in rows:
        e=r['evidence']
        c=r['timings']['cache_n']
        # Before any creation, every old span reaching pos_next must be erased.
        stale=[n for n in live if n>c]
        created=[]
        restored=[]
        eviction=False
        for i,(op,n,x) in enumerate(e['events']):
            require(type(n) is int and n>0 and (not eviction or op=='save'),'checkpoint order')
            if op=='restore':
                require(i==0 and n in live and n==x==c and n<=e['lcp'],'stale or clipped restore')
                restored.append([n,x])
            elif op=='invalidate':
                require(stale and n==stale.pop(0) and x==c and not created,'invalidation order')
                live.remove(n)
            elif op=='evict':
                require(not stale and x is None and len(live)==2 and n==live[0],'non-FIFO eviction')
                live.pop(0)
                eviction=True
            else:
                require(op=='save' and not stale and len(live)<2 and x==len(live)+1
                        and n<=e['total'] and (not live or live[-1]<n),'checkpoint save order')
                live.append(n)
                created.append(n)
                eviction=False
        require(not stale and not eviction and created==e['created'] and restored==e['restored'],
                'incomplete or inconsistent checkpoint log')
