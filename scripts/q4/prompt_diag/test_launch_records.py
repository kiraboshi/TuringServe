"""Independent synthetic roster oracle, never derived from the records under test."""
from hashlib import sha256
from pathlib import Path
import json
import tempfile
import unittest

from launch_records import check_launches
from overhead import PIN
from test_validate import build
from test_primed import fixture


class LaunchRecords(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)/'arms'
        self.root.mkdir()
        build(self.root,'null')
        self.path=self.root.parent/'roster.json'
        self.doc=self.oracle('null')
        self.pin=self.write()

    def oracle(self,design,extra=None):
        rows=[]
        for i,arm in enumerate('ABBABAABABABBABA'):
            rows.append(dict(run_id=f'run{i}',block=i//4,position=i%4,arm=arm,
                             hint=design=='primed' and arm=='B',
                             extra_tier='extra' if design=='null' and arm=='B' else extra,
                             pid=300+i,start_ticks=10110+i*4000))
        return dict(supervisor='test',collection='batch',boot_id='boot',clk_tck=100,
                    schedule_sha256=PIN,design=design,launches=rows,
                    tier='extra' if design=='null' or extra else 'safety-only')

    def write(self):
        raw=json.dumps(self.doc).encode()
        self.path.write_bytes(raw)
        return ('test','batch','boot',sha256(raw).hexdigest())

    def check(self,tier='extra',extra=None):
        return check_launches(self.root,self.doc['design'],tier,roster=self.path,
                              trusted_pin=self.pin,primed_extra=extra)

    def test_both_designs(self):
        self.assertEqual(len(self.check()['arms']),16)
        self.root=self.root.parent/'primed'
        self.root.mkdir()
        build(self.root,'primed')
        self.doc=self.oracle('primed')
        self.pin=self.write()
        result=self.check('safety-only')
        self.assertTrue(all(a['extra_tier'] is None for a in result['arms']))
        with self.assertRaisesRegex(ValueError,'primed tier mismatch'):self.check()
        self.assertEqual(result['launch_pin'],self.pin)
        self.assertTrue(all(len(a['hashes'])==4 and 'approved' not in a for a in result['arms']))

    def test_consistent_relabeling(self):
        for field in ('run','pid'):
            originals={}
            for i in (0,1):
                for name in ('pending.json','private.jsonl'):
                    path=self.root/str(i)/name
                    originals[path]=path.read_text()
                    def label(j):return f'"run{j}"' if field=='run' else f'"pid": {300+j}'
                    path.write_text(originals[path].replace(label(i),label(1-i)))
            with self.assertRaisesRegex(ValueError,'roster mismatch'):self.check()
            for path,text in originals.items():path.write_text(text)

    def test_tick_relabeling(self):
        for name in ('pending.json','private.jsonl'):
            p=self.root/'0'/name
            p.write_text(p.read_text().replace('10110','10111'))
        with self.assertRaisesRegex(ValueError,'roster mismatch'):self.check()

    def test_wrong_scope_even_with_fresh_digest(self):
        for k,v in [('collection','other'),('boot_id','other'),('supervisor','other'),
                    ('clk_tck',True),('schedule_sha256','bad'),('tier','different')]:
            self.doc=self.oracle('null')
            self.doc[k]=v
            self.pin=self.write()
            with self.subTest(k=k),self.assertRaises(ValueError):self.check()

    def test_completeness_and_types(self):
        for mutation in ('drop','duplicate','reorder','bool','unknown'):
            self.doc=self.oracle('null')
            rows=self.doc['launches']
            if mutation=='drop':rows.pop()
            if mutation=='duplicate':rows[1]=rows[0]
            if mutation=='reorder':rows.reverse()
            if mutation=='bool':rows[0]['block']=False
            if mutation=='unknown':rows[0]['approved']=True
            self.pin=self.write()
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):self.check()

    def test_pin_and_location(self):
        self.path.write_bytes(self.path.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'untrusted'):self.check()
        self.path=self.root/'0'/'roster.json'
        self.pin=self.write()
        with self.assertRaisesRegex(ValueError,'external'):self.check()

    def test_primed_instrumented(self):
        self.root=self.root.parent/'instrumented'
        fixture(self.root,'primed',extra=True)
        self.doc=self.oracle('primed','extra')
        self.pin=self.write()
        result=self.check('extra','extra')
        self.assertEqual(len(result['arms']),16)
        for i,arm in enumerate(result['arms']):
            self.assertEqual(arm['extra_tier'],'extra')
            self.assertEqual(arm['hashes'],{f.name:sha256(f.read_bytes()).hexdigest()
                                            for f in (self.root/str(i)).iterdir()})
        for tier,extra in [('extra',None),('extra','other'),('safety-only','safety-only')]:
            with self.assertRaisesRegex(ValueError,'primed tier mismatch'):self.check(tier,extra)

    def test_reserved_null_extra_tier(self):
        self.doc['tier']='safety-only'
        for i,arm in enumerate(self.doc['launches']):
            if arm['arm']=='B':
                arm['extra_tier']='safety-only'
                for name in ('pending.json','private.jsonl'):
                    p=self.root/str(i)/name
                    p.write_text(p.read_text().replace('"extra"','"safety-only"'))
        self.pin=self.write()
        with self.assertRaisesRegex(ValueError,'reserved extra tier'):
            self.check('safety-only')
