import unittest

from r118_replay import (ORDER, KINDS, fixture, signature, digest, evidence,
                          validate, history_check, replay)


def fake_rows(i,hint):
    rows=[]
    live=[]
    for pos,kind in enumerate(KINDS):
        body,answer=fixture(48,hint,pos)
        target=442 if hint else 570
        count=574 if pos==2 else 0
        total=(33,570,596,33,570,596)[pos]
        evidence=dict(task=str(pos),cache=int(pos in (1,2,3)),hint=int(pos==1 and hint),disk=0,
            tail=[574,574,573,573] if pos==2 else None,
            lcp=(0,16,574,16,16,574)[pos],total=total,
            created=([29],[13,target],[596],[13,33],[442],[592])[pos],
            restored=[])
        events=[]
        for n in list(live):
            if n>count:
                live.remove(n)
                events.append(['invalidate',n,count])
        for n in evidence['created']:
            if len(live)==2:
                events.append(['evict',live.pop(0),None])
            live.append(n)
            events.append(['save',n,len(live)])
        evidence['events']=events
        rows.append(dict(position=pos,kind=kind,request_sha256=signature(body),prompt_sha256=signature(body['messages']),
            text=answer,text_sha256=digest(answer),finish='stop',match=True,done=True,evidence=evidence,
            timings=dict(cache_n=count,prompt_n=total-count,predicted_n=len(answer)+1,prompt_ms=250,predicted_ms=50),
            wall=1000+i*200+pos*11,start_s=pos*11+.001,send_s=pos*11+.01,end_s=pos*11+10,
            memory_some_us=0,io_some_us=0,ttft_ms=300))
    return rows

def log_text(rows):
    lines=[]
    for row in rows:
        e=row['evidence']
        prefix='id  0 | task '+e['task']+' | '
        lines.extend([prefix+'processing task, is_child = 0',prefix+'r114 cache={cache} hint={hint} tokens={total} lcp={lcp} disk=0'.format(**e)])
        if e['tail']:
            lines.append(prefix+'r118 direct live=%d next=%d min=%d max=%d'%tuple(e['tail']))
        for op,n,x in e['events']:
            label={'save':f'created context checkpoint {x} of 2','restore':'restored context checkpoint',
                   'invalidate':'erased invalidated context checkpoint','evict':'erasing old context checkpoint'}[op]
            extra={'restore':f'n_past = {x}, ','invalidate':f'n_swa = 0, pos_next = {x}, '}.get(op,'')
            lines.append(prefix+f'{label} (pos_min = {n-1}, pos_max = {n-1}, n_tokens = {n}, {extra}size = 63 MiB)')
    return chr(10).join(lines)+chr(10)

class Replay(unittest.TestCase):
    def test_fixture_policy(self):
        for pos in range(6):
            a,b=[fixture(48,h,pos)[0] for h in (False,True)]
            self.assertEqual(b.pop('shared_prefix_opener',None),True if pos==1 else None)
            self.assertEqual(a,b)
            self.assertEqual(a['cache_prompt'],pos in (1,2,3))
        for i in (1,2):
            a,old=fixture(48,False,i)
            a['cache_prompt']=False
            self.assertEqual((a,old),fixture(48,False,i+3))
        with self.assertRaises(ValueError):fixture(80,False,1)

    def test_direct_marker(self):
        log=log_text(fake_rows(1,True)[:3])
        marker='r118 direct live=574 next=574 min=573 max=573'
        self.assertEqual(evidence(log,2)['tail'],[574,574,573,573])
        for bad in ('',marker+'\n'+'id  0 | task 2 | '+marker,marker+' extra'):
            with self.assertRaises(ValueError):evidence(log.replace(marker,bad),2)

    def test_fail_closed(self):
        for hint in (True,False):
            for i in range(6):
                for key,value in [('request_sha256','wrong'),('text','wrong'),('prompt_sha256','wrong'),
                                  ('done',False),('finish','length'),('text_sha256','wrong')]:
                    row=fake_rows(1,hint)[i]
                    row[key]=value
                    with self.assertRaises(ValueError):validate(row,i,48,hint,0)
                for k in ('cache','hint','lcp','total','disk'):
                    row=fake_rows(1,hint)[i]
                    row['evidence'][k]+=1
                    with self.assertRaises(ValueError):validate(row,i,48,hint,0)
                row=fake_rows(1,hint)[i]
                row['timings']['cache_n']+=1
                row['timings']['prompt_n']-=1
                with self.assertRaises(ValueError):validate(row,i,48,hint,0)
            for i in range(4):
                r=fake_rows(1,hint)[2]
                r['evidence']['tail'][i]-=1
                with self.assertRaises(ValueError):validate(r,2,48,hint,0)

    def test_missing_or_misordered(self):
        for pos,i,change in [(1,0,None),(1,0,['invalidate',29,1]),(1,1,['save',13,2]),
                             (2,0,['restore',13,12]),(2,0,['evict',570,None]),(2,1,None)]:
            rows=fake_rows(0,False)
            events=rows[pos]['evidence']['events']
            if change is None: events.pop(i)
            else: events[i]=change
            with self.subTest(pos=pos,i=i),self.assertRaises(ValueError):
                history_check(rows)

    def test_full_replay(self):
        arms = [dict(hint=h, size=48, rows=fake_rows(i, h)) for i, h in enumerate(ORDER)]
        logs = [log_text(a['rows']) for a in arms]
        replay(arms, logs)
        with self.assertRaises(ValueError):
            replay(arms[:-1], logs[:-1])
        with self.assertRaises(ValueError):
            replay(arms, [logs[1], logs[0], *logs[2:]])
        for i in (0, 1):
            for key, value in [('live',574), ('next',574), ('min',573), ('max',573)]:
                for delta in (-1, 1):
                    raw = log_text(arms[i]['rows'][:3])
                    raw = raw.replace(f'{key}={value}', f'{key}={value+delta}')
                    row = dict(arms[i]['rows'][2], evidence=evidence(raw, 2))
                    with self.assertRaisesRegex(ValueError, 'direct live tail'):
                        validate(row, 2, 48, ORDER[i], 0)
