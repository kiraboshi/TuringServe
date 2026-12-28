"""Replay immediate matching append evidence without a server or model."""
import re

from r114_opener import (ORDER, digest, evidence as checkpoint_evidence,
                          history_check, number, pressure, require, signature)
from r118_cases import pairs
from r114_opener import fixture as base_fixture

KINDS=('warmup','opener','append','unrelated','truth_opener','truth_append')

def fixture(size, hint, pos):
    require(type(size) is int and size == 48 and type(hint) is bool, 'size or hint')
    if pos in (0, 3):
        body, answer = base_fixture(size, hint, 0)
        body['cache_prompt'] = pos == 3
        return body, answer
    case = next(c for c in pairs() if c['kind'] == 'append' and
                c['length'] == 570 and c['hint'] is hint)
    index = {1: 0, 2: 1, 4: 0, 5: 1}[pos]
    body = case['requests'][index]
    if pos >= 4:
        body.pop('shared_prefix_opener', None)
        body['cache_prompt'] = False
    return body, case['answers'][index]


def evidence(text, pos):
    record = checkpoint_evidence(text, pos)
    task = record['task']
    lines = [line for line in text.splitlines() if f'| task {task} |' in line]
    markers=[line.split(' | ')[-1] for line in lines if 'r118 direct' in line]
    require(len(markers)==int(pos==2),'missing or unexpected direct tail')
    tail=None
    if markers:
        match=re.fullmatch(r'r118 direct live=(\d+) next=(\d+) min=(\d+) max=(\d+)',markers[0])
        require(match is not None,'malformed direct marker')
        tail=list(map(int,match.groups()))
    return dict(record, tail=tail)


def validate(r,pos,size,hint,last):
    body,answer=fixture(size,hint,pos)
    require(r['position']==pos and r['kind']==KINDS[pos] and r['request_sha256']==signature(body)
            and r['prompt_sha256']==signature(body['messages']) and r['text_sha256']==digest(answer)
            and r['text']==answer and r['finish']=='stop' and r['done'] is True and r['match'] is True,'request or output parity')
    t=r['timings']
    c,n,p=[t[k] for k in ('cache_n','prompt_n','predicted_n')]
    require(all(type(v) is int for v in (c,n,p)) and c>=0 and n>0 and p==len(answer)+1,'token counts')
    e=r['evidence']
    total=(33,570,596,33,570,596)[pos]
    require(all(type(e[k]) is int for k in ('cache','hint','disk','total','lcp'))
            and e['disk']==0 and e['cache']==int(body['cache_prompt'])
            and e['hint']==int(pos==1 and hint)
            and e['lcp']==(0,16,574,16,16,574)[pos]
            and e['total']==total==c+n,'policy or rendered prefix')
    require(c==(574 if pos==2 else 0) and e['restored']==[],'unexpected reuse or restore')
    if pos==2:
        require(e['tail']==[574,574,573,573] and all(type(x) is int for x in e['tail']),
                'direct live tail')
    else:
        require(e['tail'] is None,'unexpected direct tail')
    if pos==1:
        require(e['created']==[13,442 if hint else 570],'opener checkpoint placement')
    if pos==2:
        require(e['created']==[596],'append end checkpoint')
    require(all(0<x<=e['total'] for x in e['created']),'checkpoint range')
    require(all(number(r[k]) for k in ('start_s','end_s','send_s','ttft_ms','wall'))
            and last<r['start_s']<=r['send_s']<r['end_s']<=120
            and 0<r['ttft_ms']<=1000*(r['end_s']-r['start_s']),'row timing')
    require(all(number(t[k]) and t[k]>0 for k in ('predicted_ms','prompt_ms')),'server timing')
    pressure(r,r['end_s']-r['start_s'])

def replay(arms, logs):
    """Check task history and parity only. No guard attestation or timing verdict."""
    require(len(arms) == len(logs) == 4, 'need full ABBA')
    for arm, log, hint in zip(arms, logs, ORDER):
        rows = arm['rows']
        require(arm['hint'] is hint and len(rows) == len(KINDS), 'arm order or length')
        sep = ' | processing task, is_child = '
        chunks = log.split(sep)
        require(len(chunks) == 7 and log.count('r114 cache=') == 6
                and log.count('r118 direct') == 1, 'unexpected task or marker count')
        last = 0
        for pos, row in enumerate(rows):
            actual = evidence(sep.join(chunks[:pos+2]), pos)
            require(actual == row['evidence'], 'log mismatch')
            validate(row, pos, arm['size'], hint, last)
            last = row['end_s']
        history_check(rows)
