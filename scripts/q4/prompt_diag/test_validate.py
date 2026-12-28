from validate import *
import tempfile,unittest

def build(root,design,offset=0):
    for i,arm in enumerate(schedule()[design]):
        d=root/str(i);d.mkdir()
        pid=300+i+offset
        start=100+(i+offset)*40
        ident=dict(run_id='run'+str(i+offset),design=design,block=i//4,position=i%4,arm=arm['arm'],
                   extra_tier='extra' if design=='null' and arm['arm']=='B' else None,
                   hint=design=='primed' and arm['arm']=='B')
        proc=dict(pid=pid,start_ticks=start*100+110)
        pending=dict(ident,clk_tck=100,launch_s=start,origin_s=start+5,cleanup_s=start+35,before=dict(proc,begin_s=3.11,end_s=3.15),after=dict(proc,begin_s=24.1,end_s=24.2),guards_ok=False,rows=[])
        ev=[['ready',start+1],['deadline',start+5]]
        data=[[start,'identity',ident],[start+2,'guard',dict(pid=pid)],[start+3,'guard',dict(pid=pid)]]
        lines=[]
        for j,r in enumerate(arm['rows']):
            tid=str(j+1)
            def put(msg):lines.append('slot: id  0 | task '+tid+' | '+msg)
            put('processing task, is_child = 0')
            put("r114 cache=%d hint=%d tokens=%d lcp=%d disk=0"%(r['cache'],r['hint'],r['prompt_n'],r['lcp']))
            if r['cache']:put(FORCE)
            def cursors(*numbers):
                for n in numbers:put(f'cached n_tokens = {n}, memory_seq_rm [{n}, end)')
            chunks={33:[(0,29)],570:[(0,128,256,384,442)],596:[(0,128,256,384,468,592)]}[r['prompt_n']]
            if r['cache']:chunks=[(0,13),(141,269,397,442 if r['hint'] else 525)]
            for op,n,x in r['events']:
                if op=='save':
                    cursors(*chunks.pop(0))
                    label=f'created context checkpoint {x} of 2'
                    extra=''
                else:
                    label='erased invalidated context checkpoint'
                    extra='n_swa = 0, pos_next = 0, '
                put(f'{label} (pos_min = {n-1}, pos_max = {n-1}, n_tokens = {n}, {extra}size = 63.094 MiB)')
            if r['kind']=='truth_unrelated':cursors(566)
            put("prompt eval time = 812.15 ms / %d tokens ( 1 ms per token)"%r['prompt_n'])
            put("stop processing: n_tokens = %d, truncated = 0"%r['release'])
            e=dict(task=tid,cache=int(r['cache']),hint=int(r['hint']),total=r['prompt_n'],lcp=r['lcp'],disk=0,tail=None,
                   created=[n for op,n,x in r['events'] if op=='save'],restored=[],events=r['events'])
            t=1+j*4
            row=dict(position=j,kind=r['kind'],request_sha256=r['request'],prompt_sha256=r['messages'],text=r['answer'],
                     text_sha256=hashlib.sha256(r['answer'].encode()).hexdigest(),match=True,done=True,finish='stop',
                     start_s=t,send_s=t+.05,end_s=t+2,evidence=e,
                     timings=dict(prompt_ms=812.153,prompt_n=r['prompt_n'],cache_n=0,predicted_n=len(r['answer'])+1))
            pending['rows'].append(row)
            at=start+5+t
            ev.append(['post',at+.01])
            data.extend([[at+.02,'guard',dict(pid=pid)],[at+.06,'dispatch',True],[at+2.1,'row',row]])
            if not j:data.append([at+2.2,'before',pending['before']])
        data.extend([[start+30,'after',pending['after']],[start+34,'release',dict(pid=pid,port=1248,key_removed=True)],[start+35,'cleanup',start+35]])
        ev.extend([['cleanup',start+31],['released',start+32],['finished',start+33]])
        (d/'pending.json').write_text(json.dumps(pending))
        (d/'private.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in data))
        (d/'events.json').write_text(json.dumps(ev))
        (d/'server.log').write_text('\n'.join(lines)+'\n')

class Audit(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
    def test_both(self):
        for design in ('primed','null'):
            p=self.root/design;p.mkdir();build(p,design)
            results=validate(p,design,'extra')
            self.assertEqual(len(results),16)
            self.assertTrue(all(set(a['prompt_us'])=={812153} for a in results))
    def test_log(self):
        build(self.root,'primed')
        p=self.root/'1/server.log';raw=p.read_text()
        for old,new in [('task 4 | created','task 3 | created'),('task 4 |','task 2 |'),
            ('task 4 | forcing','task 4 | omitted'),('task 4 | cached n_tokens = 0','task 4 | cached n_tokens = 1'),
            ('task 4 | erased','task 4 | absent'),('task 4 | created','task 4 | missing'),
            ('pos_next = 0','pos_next = 1'),('812.15','812.16'),('truncated = 0','truncated = 1'),
            ('hint=1','hint=0'),('task 3 | prompt eval','task 4 | prompt eval'),('disk=0','disk=1')]:
            self.assertIn(old,raw)
            p.write_text(raw.replace(old,new))
            with self.subTest(old=old),self.assertRaises(ValueError):validate(self.root,'primed','extra')
    def test_identity(self):
        build(self.root,'null')
        d=self.root/'1'
        for name,old,new in [('pending.json','run1','run0'),('pending.json','"block": 0','"block": false'),
                             ('private.jsonl','"pid": 301','"pid": 300'),('pending.json','"extra"','null'),
                             ('private.jsonl','"dispatch"','"missing"'),('events.json','"post"','"abort"'),
                             ('pending.json','812.153','812.154'),('pending.json','"hint": false','"hint": true')]:
            p=d/name;raw=p.read_text();self.assertIn(old,raw)
            p.write_text(raw.replace(old,new,1))
            with self.subTest(old=old),self.assertRaises(ValueError):validate(self.root,'null','extra')
            p.write_text(raw)
        (self.root/'15').rename(self.root/'16')
        with self.assertRaises(ValueError):validate(self.root,'null','extra')
    def test_precision(self):
        for x in ('0','-1','true','0.0001','812.15300000000000000001','NaN'):
            with self.assertRaises(ValueError):exact_ms(parse(x))
        with self.assertRaises(ValueError):parse('{"x":1,"x":2}')

    def test_cross_layer(self):
        a=self.root/'null';b=self.root/'primed'
        a.mkdir();b.mkdir()
        build(a,'null');build(b,'primed',16)
        self.assertEqual(len(both(a,b,'extra')),32)
        for name in ('pending.json','private.jsonl'):
            p=b/'0'/name
            p.write_text(p.read_text().replace('run16','run0'))
        with self.assertRaisesRegex(ValueError,'cross-layer run reuse'):both(a,b,'extra')

    def test_coordinated_drift(self):
        build(self.root,'null')
        for old,new in [('10110','9900'),('812.153','812.15300000000000000001'),
                        ('812.153','812.18'),('"cache_n": 0','"cache_n": false'),
                        ('"position": 1','"position": 2')]:
            saved={}
            for name in ('pending.json','private.jsonl'):
                p=self.root/'0'/name
                saved[p]=p.read_text()
                self.assertIn(old,saved[p])
                p.write_text(saved[p].replace(old,new))
            with self.subTest(old=old),self.assertRaises(ValueError):validate(self.root,'null','extra')
            for p,raw in saved.items():p.write_text(raw)

    def test_all_cursor_mutations(self):
        build(self.root,'primed')
        for i in (0,1,8,9):
            ref=schedule()['primed'][i]
            d=self.root/str(i)
            records=list(scoped((d/'server.log').read_text()))
            for j,rec in enumerate(records):
                msgs=rec[3];r=ref['rows'][j]
                transitions(msgs,r)
                for k,msg in enumerate(msgs):
                    if 'cached n_tokens =' in msg:
                        for bad in (msgs[:k]+msgs[k+1:],msgs[:k]+[msg]+msgs[k:],
                                    msgs[:k]+['cached n_tokens = 21, memory_seq_rm [21, end)']+msgs[k:]):
                            with self.assertRaises(ValueError):transitions(bad,r)
                if r['cache']:
                    self.assertEqual(msgs[2],FORCE)
                    for bad in (msgs[:2]+['not '+FORCE]+msgs[3:],
                                msgs[:2]+[msgs[3],msgs[2]]+msgs[4:],
                                msgs[:2]+[FORCE+' extra']+msgs[3:]):
                        with self.assertRaises(ValueError):transitions(bad,r)

    def test_cursor_deletion(self):
        build(self.root,'primed')
        d=self.root/'0'
        text=(d/'server.log').read_text()
        line=next(x for x in text.splitlines() if 'task 2 | cached n_tokens = 269,' in x)
        r=list(scoped(text.replace(line+'\n','')))[1]
        with self.assertRaisesRegex(ValueError,'ordered reset'):
            verify_row(r,parse((d/'pending.json').read_bytes())['rows'][1],schedule()['primed'][0]['rows'][1],1)

    def test_shifted_samples(self):
        build(self.root,'null')
        d=self.root/'0'
        path=d/'private.jsonl'
        original=path.read_text()
        for name,t in [('before',110.07),('before',108.11),('after',131.5)]:
            data=list(map(json.loads,original.splitlines()))
            next(x for x in data if x[1]==name)[0]=t
            data.sort(key=lambda x:x[0])
            path.write_text(''.join(json.dumps(x)+'\n' for x in data))
            with self.subTest(name=name,t=t),self.assertRaisesRegex(ValueError,name+' window'):
                validate(self.root,'null','extra')
        for ticks in (10050,10350):
            p=d/'pending.json'
            raw=p.read_text()
            for f,s in [(path,original),(p,raw)]:f.write_text(s.replace('10110',str(ticks)))
            with self.assertRaisesRegex(ValueError,'ready/guard'):validate(self.root,'null','extra')
            p.write_text(raw)

    def test_interleaved_saves(self):
        build(self.root,'primed')
        for i in range(4):
            d=self.root/str(i)
            msgs=list(scoped((d/'server.log').read_text()))[1][3]
            k=next(j for j,m in enumerate(msgs) if m.startswith('created context checkpoint 1'))
            self.assertTrue(msgs[k+1].startswith('cached n_tokens = 141,'))
            msgs[k],msgs[k+1]=msgs[k+1],msgs[k]
            with self.assertRaises(ValueError):transitions(msgs,schedule()['primed'][i]['rows'][1])

    def test_x_save_after_cursor_566(self):
        build(self.root,'null')
        for i in range(4):
            d=self.root/str(i)
            msgs=list(scoped((d/'server.log').read_text()))[1][3]
            ref=schedule()['null'][0]['rows'][1]
            transitions(msgs,ref)
            k=next(j for j,m in enumerate(msgs) if m.startswith('created context checkpoint 1'))
            self.assertIn('n_tokens = 442,',msgs[k])
            self.assertTrue(msgs[k+1].startswith('cached n_tokens = 566,'))
            msgs[k],msgs[k+1]=msgs[k+1],msgs[k]
            with self.assertRaisesRegex(ValueError,'ordered reset'):
                transitions(msgs,ref)

    def test_optional_policy_fields(self):
        build(self.root,'primed')
        for index in (0,1):
            d=self.root/str(index)
            rows=parse((d/'pending.json').read_bytes())['rows']
            records=list(scoped((d/'server.log').read_text()))
            refs=schedule()['primed'][index]['rows']
            for i,(rec,row,ref) in enumerate(zip(records,rows,refs,strict=True)):
                for flag in ('hint','cache'):
                    bit=ref[flag]
                    for good in (bit,int(bit)):
                        verify_row(rec,dict(row,**{flag:good}),ref,i)
                    for bad in (not bit,int(not bit),None,float(bit),str(int(bit)),2,-1):
                        with self.subTest(i=i,flag=flag,value=bad),self.assertRaisesRegex(
                                ValueError,'contradictory row '+flag):
                            verify_row(rec,dict(row,**{flag:bad}),ref,i)
