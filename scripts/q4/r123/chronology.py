"""Audit retained local event streams before independent attestation."""
from pathlib import Path
import json
import math

from history import from_log, require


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


def bind(folder,entry,hint):
    """Return verified fields for the scorer. Other audit gates remain independent."""
    path=Path(folder)
    arm=json.loads((path/'pending.json').read_text())
    require(arm['hint'] is hint and len(arm['rows'])==entry['dispatch'],'arm binding')
    data=list(map(json.loads,(path/'private.jsonl').read_text().splitlines()))
    times=timeline(arm,json.loads((path/'events.json').read_text()),data)
    release,=[v for t,k,v in data if k=='release']
    require(release['pid']==arm['before']['pid']==arm['after']['pid'] and
            release['key_removed'] is True,'process release')
    log=(path/'server.log').read_bytes().decode()
    bound=from_log(entry,hint,log,[r['timings']['cache_n'] for r in arm['rows']])
    require(bound['task_ids']==[r['evidence']['task'] for r in arm['rows']],'task order')
    rows=[]
    for row,p,wall in zip(arm['rows'],entry['transitions'],times):
        require(row['request_sha256']==p['hint_request' if hint else 'request']
                and row['kind']==p['kind'],'chronology fixture')
        rows.append(dict(kind=row['kind'],request=row['request_sha256'],answer=row['text'],
                         done=row['done'],finish=row['finish'],lcp=row['evidence']['lcp'],
                         total=row['evidence']['total'],wall_ns=wall))
    return dict(bound,rows=rows,launch_ns=ns(arm['launch_s']),cleanup_ns=ns(arm['cleanup_s']))
