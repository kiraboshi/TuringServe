import json,time,tempfile,unittest
from pathlib import Path
from contextlib import nullcontext
from unittest.mock import Mock,patch
from test_r114_project_screen import fake_rows,log_text
from r114_prefix_collect import collect,parse_stream
from r114_opener import fixture,history_check,evidence,digest

class Stream(unittest.TestCase):
    def test_live_contract(self):
        rows=fake_rows(1,True)
        with tempfile.TemporaryDirectory() as d:
            log=Path(d)/'log'
            calls=[]
            def request(body,before):
                before()
                pos=len(calls)
                expected,answer=fixture(48,True,pos)
                self.assertEqual(body,expected)
                calls.append(rows[pos])
                log.write_text(log_text(calls))
                obj=dict(choices=[dict(index=0,delta=dict(content=answer),finish_reason='stop')],timings=rows[pos]['timings'])
                return nullcontext([b'data: '+json.dumps(obj).encode(),b'data: [DONE]'])
            def cpu(pid,start,origin,clock):
                t=clock()-origin
                return dict(utime=len(calls),stime=0,begin_s=t,end_s=clock()-origin)
            # Skip preflight wait while retaining a real monotonic request clock.
            shift=[-5]
            def skip(n):shift[0]+=n
            with patch('r114_prefix_collect.cpu',cpu):
                record=collect(1,2,Mock(),request,lambda:(10920,12656),Mock(),arm_deadline=Mock(),
                    size=48,hint=True,log=log,sleep=skip,clock=lambda:time.monotonic()+shift[0],
                    read=lambda:dict(memory_some_us=0,io_some_us=0))
            self.assertEqual(len(record['rows']),6)

    def test_incomplete(self):
        for data in ([],[b'data: [DONE]'],[b'data: {"choices":[]}']):
            with self.assertRaises(ValueError):parse_stream(data,time.monotonic(),16)

    def test_unknown_restore(self):
        rows=fake_rows(1,True)
        rows[2]['evidence']['restored']=[[42,42]]
        with self.assertRaises(ValueError): history_check(rows)

    def test_fixture_policy(self):
        for size in (16,48,80):
            for i in range(6):
                a,b=[fixture(size,h,i)[0] for h in (False,True)]
                self.assertEqual(b.pop('shared_prefix_opener',None),True if i==1 else None)
                self.assertEqual(a,b)
                self.assertEqual(a['cache_prompt'],i!=0)

    def test_stale_warmup_restore(self):
        from r114_opener import validate
        rows=fake_rows(0,False)[:3]
        r=rows[-1]
        r['timings'].update(cache_n=29,prompt_n=541)
        r['evidence'].update(restored=[[29,29]],events=[
            ['restore',29,29],['invalidate',570,29],['save',570,2]])
        validate(r,2,48,False,rows[1]['end_s'])
        with self.assertRaisesRegex(ValueError,'stale'):
            history_check(rows)

    def test_evicted_restore(self):
        rows=fake_rows(0,False)
        history_check(rows)
        # Append created 603 and evicted 13, leaving only 570 and 603.
        r=rows[-1]
        r['timings'].update(cache_n=13,prompt_n=20)
        r['evidence'].update(restored=[[13,13]],events=[
            ['restore',13,13],['invalidate',570,13],['invalidate',603,13],['save',33,1]])
        with self.assertRaisesRegex(ValueError,'stale'):
            history_check(rows)

    def test_missing_or_misordered(self):
        for pos,i,change in [(1,0,None),(1,0,['invalidate',29,1]),(1,1,['save',13,2]),
                             (2,0,['restore',13,12]),(4,1,['evict',570,None]),(4,1,None)]:
            rows=fake_rows(0,False)
            events=rows[pos]['evidence']['events']
            if change is None: events.pop(i)
            else: events[i]=change
            with self.subTest(pos=pos,i=i),self.assertRaises(ValueError):
                history_check(rows)

    def test_exact_tail_without_restore(self):
        rows=fake_rows(0,False)
        r=rows[4]
        r['timings'].update(cache_n=574,prompt_n=29)
        r['evidence']['restored']=[]
        r['evidence']['events'].pop(0)
        from r114_opener import validate
        validate(r,4,48,False,rows[3]['end_s'])
        history_check(rows)
