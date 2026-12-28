"""Bind the row-level history used for scoring to ordered server task logs."""
import hashlib
import json
import re
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from r114_opener import evidence, require


def digest(history):
    return hashlib.sha256(json.dumps(history,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def expected(entry,hint):
    length=entry['length']
    target=entry['candidate'] if hint and entry['eligible'] else length
    live=[]
    out=[]
    for p in entry['transitions']:
        kind,total=p['kind'],p['total']
        events=[]
        direct=kind in ('append','continue')
        if kind=='warmup':
            saves=[29]
        elif kind=='opener':
            saves=[13,target]
        elif kind=='edit':
            saves=[length] if target<=p['lcp'] else [13,length]
        elif kind=='unrelated':
            saves=[13,length]
        elif kind=='return':
            saves=([length+6] if length+6>13+256 else [])+[total]
        elif kind=='one_shot' or kind.startswith('truth_'):
            saves=[total-128 if total==length else total-4]
        else:
            saves=[total]
        reusable=kind in ('edit','return') or kind=='retry' or kind.startswith('retry_')
        cache=max((n for n in live if n<=p['lcp'] and n<total),default=0) if reusable else 0
        if cache:
            events.append(['restore',cache,cache])
        if direct:
            cache=length+4
        for n in list(live):
            if n>cache:
                events.append(['invalidate',n,cache])
                live.remove(n)
        for n in saves:
            if len(live)==2:
                events.append(['evict',live.pop(0),None])
            live.append(n)
            events.append(['save',n,len(live)])
        out.append(dict(kind=kind,events=events,cache_n=cache,
                        tail=[cache,cache,cache-1,cache-1] if direct else None))
    return out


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


def from_log(entry,hint,log,counts):
    """Pass independently recorded cache_n values in request order."""
    windows=task_windows(log)
    num=entry['dispatch']
    require(len(windows)==len(counts)==len(entry['transitions'])==num,'log counts')
    rows=[]
    for i,(p,(task,lines,retained)) in enumerate(zip(entry['transitions'],windows)):
        require(retained==p['total']+len(p['answer']),'retained length')
        try:
            e=evidence('\n'.join(lines),0)
        except (AttributeError,IndexError) as exc:
            raise ValueError('malformed checkpoint') from exc
        require(e['task']==task and e['hint']==int(i==1 and hint) and e['disk']==0
                and e['cache']==int(1<=i<entry['timed']) and e['total']==p['total']
                and e['lcp']==p['lcp'],'task policy')
        tail=None
        if len(lines)>2 and 'r118 direct' in lines[2]:
            match=re.fullmatch(r'r118 direct live=(\d+) next=(\d+) min=(\d+) max=(\d+)',lines[2].split(' | ')[-1])
            require(match is not None,'malformed tail')
            tail=list(map(int,match.groups()))
        rows.append(dict(kind=p['kind'],cache_n=counts[i],events=e['events'],tail=tail))
    require(digest(rows)==digest(expected(entry,hint)),'ordered server history')
    return dict(task_ids=[w[0] for w in windows],history=rows,history_sha256=digest(rows),server_log_sha256=hashlib.sha256(log.encode()).hexdigest())
