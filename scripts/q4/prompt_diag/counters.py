"""Offline diagnostic counter contract. No hardware access or safety attestation."""
from hashlib import sha256
from pathlib import Path
from fractions import Fraction

from overhead import require, same
from validate import parse, validate

UNITS = dict(process_cpu='ns', thread_cpu='ns', runtime='ns', runqueue='ns',
             context_switches='count', minor_faults='count', major_faults='count',
             read_bytes='bytes', cpu_frequency='kHz', gpu_sm_clock='MHz',
             gpu_memory_clock='MHz', gpu_utilization='percent', gpu_power='mW',
             gpu_temperature='degC')
CUMULATIVE = ('process_cpu','thread_cpu','runtime','runqueue','context_switches',
              'minor_faults','major_faults','read_bytes')
POSITIVE = ('cpu_frequency','gpu_sm_clock','gpu_memory_clock')
FIELDS = {'run_id','pid','start_ticks','tier','position','request','phase','clock',
          'begin_ns','end_ns','tid','thread_start_ticks','cpu_id','gpu_id','units','values'}


def ns(seconds):
    return round(Fraction(seconds)*1_000_000_000)


def check_arm(arm, pending, stream):
    """Validate records already bound to the original bytes by collect_report."""
    samples = [(ns(t),v) for t,k,v in stream if k=='counter']
    if arm['extra_tier'] is None:
        require(not samples,'unexpected optional monitoring')
        return []
    rows = pending['rows']
    saved = [ns(t) for t,k,v in stream if k=='row']
    require(len(samples)==2*len(rows) and len(saved)==len(rows),'incomplete counter set')
    order = [k for _,k,_ in stream if k in ('counter','row','dispatch')]
    require(order==['counter','dispatch','counter','row']*len(rows),'counter stream order')
    origin = ns(pending['origin_s'])
    last = origin
    previous = identity = None
    pairs = []
    for i,row in enumerate(rows):
        start = origin+ns(row['start_s'])
        end = origin+ns(row['end_s'])
        pair = []
        for j,phase in enumerate(('pre','post')):
            stamp,s = samples[2*i+j]
            require(type(s) is dict and set(s)==FIELDS,'counter fields')
            expected = dict(run_id=arm['run_id'], pid=arm['pid'], start_ticks=arm['start_ticks'],
                            tier=arm['extra_tier'], position=i, request=row['request_sha256'],
                            phase=phase, clock='CLOCK_MONOTONIC', units=UNITS)
            require(all(same(s[k],v) for k,v in expected.items()),'counter binding or units')
            for k in ('begin_ns','end_ns','tid','thread_start_ticks','cpu_id','gpu_id'):
                require(type(s[k]) is int and s[k]>=0,'integer sample identity and timestamps')
            require(s['tid']>0 and arm['start_ticks']<=s['thread_start_ticks']
                    and s['thread_start_ticks']*10_000_000<=s['begin_ns'],'thread start')
            key = (s['tid'],s['thread_start_ticks'],s['gpu_id'])
            if identity is None:
                identity = key
            require(key==identity,'thread or GPU drift')
            lo,hi = (last,start) if j==0 else (end,saved[i])
            require(lo<=s['begin_ns']<s['end_ns']<=stamp<=hi,'counter timing window')
            v = s['values']
            require(type(v) is dict and set(v)==set(UNITS),'incomplete counters')
            require(all(type(x) is int and x>=0 for x in v.values()),'unsigned integer counters')
            require(all(v[k]>0 for k in POSITIVE) and v['gpu_utilization']<=100
                    and v['gpu_temperature']<=150,'invalid gauge')
            if previous is not None:
                require(all(v[k]>=previous[k] for k in CUMULATIVE),'counter regression')
            previous = v
            pair.append(s)
        last = saved[i]
        pre,post = pair
        pairs.append(dict(position=i,request=row['request_sha256'],
                          deltas={k:post['values'][k]-pre['values'][k] for k in CUMULATIVE},
                          pre=pre,post=post))
    return pairs


def collect_report(folder, design, tier, primed_extra=None):
    """Revalidate a complete comparison and check its embedded counter records."""
    arms = validate(folder,design,tier,primed_extra)
    out = []
    for i,arm in enumerate(arms):
        def bound(name):
            raw = (Path(folder)/str(i)/name).read_bytes()
            require(sha256(raw).hexdigest()==arm['hashes'][name],'counter evidence drift')
            return raw
        pending = parse(bound('pending.json'))
        stream = [parse(line) for line in bound('private.jsonl').splitlines()]
        out.append(dict(run_id=arm['run_id'], hashes=arm['hashes'],
                        samples=check_arm(arm,pending,stream)))
    return out
