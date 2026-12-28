"""Offline diagnostic evidence checks. Does not attest safety or authorize a run."""
import json,re,hashlib
from fractions import Fraction as F
from decimal import Decimal
from pathlib import Path
ROOT=Path(__file__).resolve().parent
from overhead import same,require,unique,PIN,require_extra_tier
from log_contract import timeline,task_windows,evidence

def parse(s):
    return json.loads(s,object_pairs_hook=unique,parse_float=Decimal,
                      parse_constant=lambda _:require(False,'nonfinite'))
def exact_ms(ms):
    require(type(ms) in (int,Decimal) and 0<ms<=120000,'prompt range')
    t=F(ms)*1000
    require(t.denominator==1,'sub-microsecond prompt')
    return int(t)

def schedule():
    raw=(ROOT/'predicted.json').read_bytes()
    require(hashlib.sha256(raw).hexdigest()==PIN,'projection drift')
    return parse(raw)

def scoped(log):
    windows=task_windows(log)
    groups=[]
    current=None
    for line in log.splitlines():
        if not re.search(r'processing task|stop processing:|prompt eval time|cached n_tokens =|forcing full prompt|context checkpoint\b|r114 cache|r118 direct',line):
            continue
        m=re.fullmatch(r'[^|]*\bid\s+0 \| task ([1-9][0-9]*) \| ([^|]+)',line)
        require(m is not None,'unscoped marker')
        task,msg=m.groups()
        if msg.startswith('processing task'):
            require(current is None and (not groups or int(task)>int(groups[-1][0])),'task order')
            current=task
            groups.append((task,[]))
        require(current==task,'foreign task')
        groups[-1][1].append(msg)
        if msg.startswith('stop processing:'):current=None
    require(len(windows)==len(groups) and current is None,'task windows')
    for (task,lines,retained),(owner,msgs) in zip(windows,groups):
        require(task==owner,'task owner')
        times=[j for j,m in enumerate(msgs) if 'prompt eval time' in m]
        require(times==[len(msgs)-2],'timing placement')
        t=re.fullmatch(r'prompt eval time =\s+(\d+\.\d{2}) ms /\s+(\d+) tokens \([^()]+\)',msgs[-2])
        require(t is not None,'timing format')
        yield task,lines,retained,msgs,exact_ms(Decimal(t[1])),int(t[2])

FORCE=('forcing full prompt re-processing due to lack of cache data '
       '(likely due to SWA or hybrid/recurrent memory, see '
       'https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055)')

def transitions(msgs,ref):
    # Save positions in the event stream are checked separately by evidence().
    patterns={'warmup':[0,29,'save'],
              'opener':[0,13,'save',141,269,397,442 if ref['hint'] else 525,'save'],
              'truth_unrelated':[0,128,256,384,442,'save',566],
              'truth_continue':[0,128,256,384,468,592,'save']}
    expected=([FORCE] if ref['kind']=='opener' else [])
    expected+=['invalidate' for op,_,_ in ref['events'] if op=='invalidate']
    expected+=patterns[ref['kind']]
    actual=[]
    for msg in msgs[2:-2]:
        if msg.startswith('created context checkpoint '):
            actual.append('save')
        elif msg.startswith('erased invalidated context checkpoint '):
            actual.append('invalidate')
        else:
            cursor=re.fullmatch(r'cached n_tokens = (0|[1-9][0-9]*), memory_seq_rm \[(0|[1-9][0-9]*), end\)',msg)
            if cursor:
                require(cursor[1]==cursor[2],'cursor range')
                actual.append(int(cursor[1]))
            else:
                actual.append(msg)
    require(actual==expected,'ordered reset, cursor or save mismatch')

def lifecycle(a,data,events):
    def stamps(name):return [F(t) for t,k,v in data if k==name]
    ready,=[F(t) for k,t in events if k=='ready']
    cleanup,=[F(t) for k,t in events if k=='cleanup']
    origin=F(a['origin_s'])
    ticks=a['before']['start_ticks']
    # Supervisor ready precedes spawn. Start time is quantized down to 10 ms.
    require(F(ticks+1,100)>ready and F(ticks,100)<=stamps('guard')[0],'start outside ready/guard')
    before,=stamps('before')
    after,=stamps('after')
    rows=stamps('row')
    def interval(k):
        sample=a[k]
        require(all(type(sample[v]) in (int,Decimal) for v in ('begin_s','end_s')),'sample clock')
        return origin+F(sample['begin_s']),origin+F(sample['end_s'])
    b0,b1=interval('before')
    e0,e1=interval('after')
    require(rows[0]<=b0<b1<=before<origin+F(a['rows'][1]['start_s']),'before window')
    require(origin+F(a['rows'][-1]['end_s'])<=e0<e1<=after<cleanup and rows[-1]<=after,'after window')

def verify_row(record,row,ref,i):
    task,lines,retained,msgs,rounded,count=record
    require(msgs[1].startswith('r114 cache=') and retained==ref['release'],'policy or release')
    transitions(msgs,ref)
    require(not any('r118 direct' in m for m in msgs),'unexpected direct')
    ev=evidence('\n'.join(lines),0)
    want=dict(task=task,cache=int(ref['cache']),hint=int(ref['hint']),total=ref['prompt_n'],lcp=ref['lcp'],disk=0,
              created=[n for op,n,x in ref['events'] if op=='save'],restored=[],events=ref['events'])
    require(same(ev,want) and same(row['evidence'],dict(want,tail=None)),'checkpoint history')
    for flag in ('hint','cache'):
        if flag in row:
            require(type(row[flag]) in (bool,int) and row[flag]==ev[flag],
                    'contradictory row '+flag)
    for k,v in dict(position=i,kind=ref['kind'],request_sha256=ref['request'],prompt_sha256=ref['messages'],
                    text=ref['answer'],text_sha256=hashlib.sha256(ref['answer'].encode()).hexdigest(),
                    match=True,done=True,finish='stop').items():
        require(same(row[k],v),k)
    t=row['timings']
    for k,v in dict(prompt_n=count,cache_n=0,predicted_n=len(ref['answer'])+1).items():
        require(same(t[k],v),k)
    us=exact_ms(t['prompt_ms'])
    require(count==ref['prompt_n'] and abs(us-rounded)<=5,'log timing mismatch')
    require(us<=F(row['end_s']-row['send_s'])*1000000,'timing exceeds wall')
    return us

def validate(folder,design,tier,primed_extra=None):
    require(design in ('null','primed') and type(tier) is str and tier.strip()==tier and tier,'design')
    require(primed_extra is None or (design=='primed' and primed_extra==tier),'fixed tier')
    if design=='null' or primed_extra is not None:
        require_extra_tier(tier)
    root=Path(folder)
    require({p.name for p in root.iterdir()}=={str(i) for i in range(16)},'arm count')
    def read_arm(index):
        d=root/str(index)
        require(not d.is_symlink() and not (d/'auth').exists(),'arm directory')
        def read(name):
            p=d/name
            require(p.is_file() and not p.is_symlink(),'file identity')
            return p.read_bytes()
        return {k:read(k) for k in ('pending.json','private.jsonl','events.json','server.log')}
    return _validate_records(read_arm,design,tier,primed_extra)


def _validate_records(read_arm,design,tier,primed_extra):
    """Shared parsing only. The caller owns source admission and tier checks."""
    seen=set(); results=[]; last=0; previous_ticks=0
    for index,ref in enumerate(schedule()[design]):
        raw=read_arm(index)
        a=parse(raw['pending.json'])
        data=[parse(line) for line in raw['private.jsonl'].splitlines()]
        events=parse(raw['events.json'])
        log=raw['server.log'].decode()
        values=lambda k:[v for _,name,v in data if name==k]
        extra=(tier if ref['arm']=='B' else None) if design=='null' else primed_extra
        rid=a['run_id']
        require(type(rid) is str and rid.strip()==rid and rid and rid not in seen,'run reuse')
        seen.add(rid)
        meta=dict(run_id=rid,design=design,block=ref['block'],position=ref['position'],arm=ref['arm'],
                  extra_tier=extra,hint=design=='primed' and ref['arm']=='B')
        require(same({k:a[k] for k in meta},meta) and same(values('identity'),[meta]) and data[0][1]=='identity','assignment')
        require(same(a['clk_tck'],100),'clock rate')
        require(a['guards_ok'] is False and last<a['launch_s']<a['origin_s']<a['cleanup_s'],'arm chronology')
        last=a['cleanup_s']
        pid=a['before']['pid']; ticks=a['before']['start_ticks']
        require(type(pid) is int and pid>0 and type(ticks) is int and ticks>previous_ticks,'process identity')
        require(F(a['launch_s'])-F(1,100)<=F(ticks,100)<=F(a['origin_s']),'start outside launch window')
        previous_ticks=ticks
        for k in ('before','after'):
            require(same(values(k),[a[k]]) and same(a[k]['pid'],pid) and same(a[k]['start_ticks'],ticks),'process change')
        require(same(values('release'),[dict(pid=pid,port=1248,key_removed=True)]) and same(values('cleanup'),[last]),'release')
        guards=values('guard')
        require(guards and all(same(g,guards[0]) and same(g['pid'],pid) for g in guards),'guard identity')
        rows=a['rows']
        require(same(values('row'),rows) and len(rows)==len(ref['rows']),'row binding')
        sequence=[k for _,k,_ in data if k in ('row','before','after','release','cleanup')]
        require(sequence==['row','before']+['row']*(len(rows)-1)+['after','release','cleanup'],'sample order')
        require(all(type(v) in (int,Decimal) for v in [a['launch_s'],a['origin_s'],last,
                *(t for t,k,v in data),*(t for k,t in events),
                *(r[k] for r in rows for k in ('start_s','send_s','end_s'))]),'clock types')
        require(not any(k in ('abort','coverage lost','recovery_sensor') for _,k,_ in data),'abort')
        # The shared chronology helper uses float monotonic seconds. Preserve
        # Decimal response values for all actual timing comparisons.
        def clocks(x):return json.loads(json.dumps(x,default=float))
        timeline(clocks(a),clocks(events),clocks(data))
        lifecycle(a,data,events)
        records=list(scoped(log))
        require(len(records)==len(rows),'task count')
        times=[verify_row(rec,row,r,i) for i,(rec,row,r) in enumerate(zip(records,rows,ref['rows']))]
        results.append(dict(meta,launch=a["launch_s"],cleanup=last,pid=pid,start_ticks=ticks,prompt_us=times,
                            hashes={k:hashlib.sha256(v).hexdigest() for k,v in raw.items()}))
    return results


def both(null_root,primed_root,tier,primed_extra=None):
    arms=validate(null_root,'null',tier)+validate(primed_root,'primed',tier,primed_extra)
    require(len({a['run_id'] for a in arms})==32,'cross-layer run reuse')
    require(len({(a['pid'],a['start_ticks']) for a in arms})==32,'cross-layer process reuse')
    ordered=sorted(arms,key=lambda a:a['launch'])
    require(all(a['cleanup']<b['launch'] for a,b in zip(ordered,ordered[1:])),'overlapping processes')
    return arms
