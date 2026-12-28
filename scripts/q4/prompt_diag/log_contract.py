"""Standalone copies of the reviewed q4 chronology and checkpoint parsers."""

import math,re
from overhead import require

def ns(value):
    require(type(value) in (int,float) and math.isfinite(value) and value>=0,'clock')
    return round(value*1_000_000_000)

def timeline(arm,events,data):
    rows=arm['rows']
    n=len(rows)
    launch,origin,end=[ns(arm[k]) for k in ('launch_s','origin_s','cleanup_s')]
    require(launch<origin<end and end-launch<=180_000_000_000,'arm deadline')
    for stamps in ([ns(t) for k,t in events],[ns(t) for t,k,v in data]):
        require(stamps==sorted(stamps),'clock reversal')
    marks=[(k,ns(t)) for k,t in events if k in ('ready','deadline','post','cleanup','released','finished')]
    require([k for k,t in marks]==['ready','deadline']+['post']*n+['cleanup','released','finished']
            and not any(k in ('abort','coverage lost') for k,t in events),'events')
    stream=[(ns(t),k,v) for t,k,v in data if k in ('guard','dispatch','row','release','cleanup')]
    require([k for t,k,v in stream]==['guard']*2+['guard','dispatch','row']*n+['release','cleanup'],'stream')
    require(launch<=marks[0][1]<stream[0][0]<=stream[1][0]<origin<=marks[1][1],'startup')
    require(marks[-3][1]<marks[-2][1]<=marks[-1][1]<=stream[-2][0]<=end<=stream[-1][0]
            and stream[-1][2]==arm['cleanup_s'],'cleanup')
    last=marks[1][1]
    durations=[]
    for i,row in enumerate(rows):
        guard,dispatch,saved=stream[2+i*3:5+i*3]
        start,send,stop=[origin+ns(row[k]) for k in ('start_s','send_s','end_s')]
        require(last<=start<=marks[i+2][1]<=guard[0]<=send<=dispatch[0]<stop<=saved[0]<=marks[-3][1]
                and stop-origin<=120_000_000_000 and send-start<=100_000_000,'request chronology')
        require(dispatch[2] is True and saved[2]==row and row['position']==i,'row binding')
        durations.append(stop-start)
        last=saved[0]
    return durations

def task_windows(log):
    """Consume every scoped marker from launch through its matching release."""
    windows=[]
    seen=set()
    current=None
    pattern=re.compile(r'\bid\s+0 \| task (\d+) \| (.*)$')
    marker=re.compile(r'processing task|r114 cache|r118 direct|context checkpoint\b|stop processing:')
    for line in log.splitlines():
        if not marker.search(line):
            continue
        match=pattern.search(line)
        require(match is not None and len(marker.findall(line))==1,'orphan or ambiguous marker')
        task,msg=match.groups()
        if msg=='processing task, is_child = 0':
            require(current is None and task not in seen,'overlapping or duplicate launch')
            current=task
            seen.add(task)
            window=[line]
            continue
        require(current is not None and task==current,'marker outside owning task')
        if msg.startswith('stop processing:'):
            release=re.fullmatch(r'stop processing: n_tokens = (\d+), truncated = 0',msg)
            require(release is not None,'invalid release')
            windows.append((task,window,int(release[1])))
            current=None
            continue
        if len(window)==1:
            require(re.fullmatch(r'r114 cache=[01] hint=[01] tokens=\d+ lcp=\d+ disk=[01]',msg),
                    'cache marker order')
        elif msg.startswith('r118 direct'):
            require(len(window)==2,'direct marker order')
        else:
            require('context checkpoint ' in msg,'unexpected marker')
        window.append(line)
    require(current is None,'missing task release')
    return windows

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
