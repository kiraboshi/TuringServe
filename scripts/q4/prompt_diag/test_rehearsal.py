"""Synthetic launch records fixed independently of the temporary arm files."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from overhead import PIN
from rehearsal import rehearse
from test_primed import fixture, reviews
from validate import both


def roster(root,design,extra):
    offset=16 if design=='primed' else 0
    rows=[]
    for i,mode in enumerate('ABBABAABABABBABA'):
        seq=offset+i
        instrumented=mode=='B' if design=='null' else extra
        rows.append(dict(run_id=f'run{seq}',pid=300+seq,start_ticks=10110+4000*seq,
                         block=i//4,position=i%4,arm=mode,hint=design=='primed' and mode=='B',
                         extra_tier='extra' if instrumented else None))
    record=dict(supervisor='synthetic-launcher',collection='batch-'+design,boot_id='boot',
                clk_tck=100,schedule_sha256=PIN,design=design,launches=rows,
                tier='extra' if extra or design=='null' else 'safety-only')
    path=root/(design+'-roster.json')
    raw=json.dumps(record).encode()
    path.write_bytes(raw)
    return dict(roster=path,trusted_pin=('synthetic-launcher','batch-'+design,'boot',sha256(raw).hexdigest()))


class Rehearsal(unittest.TestCase):
    def prepare(self,extra=True,slow=False):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        self.n=root/'null'
        self.p=root/'primed'
        self.args=dict(null_launch=roster(root,'null',True),primed_launch=roster(root,'primed',extra),
                       primed_extra='extra' if extra else None)
        fixture(self.n,'null',slow=slow)
        fixture(self.p,'primed',extra=extra,offset=16)
        self.args.update(null_reviews=reviews(self.n,'null','extra'),
                         primed_reviews=reviews(self.p,'primed','extra' if extra else 'safety-only'))

    def run_layers(self):
        return rehearse(self.n,self.p,'extra',**self.args)

    def test_complete(self):
        for extra in (False,True):
            self.prepare(extra)
            out=self.run_layers()
            for layer in ('null','primed'):
                self.assertEqual(out[layer+'_launch_pin'],self.args[layer+'_launch']['trusted_pin'])
                self.assertEqual(len(out[layer]['shifts']),16)
                for arm in out[layer]['counter_coverage']:
                    self.assertEqual(len(arm['hashes']),4)
            self.assertEqual(out['primed']['tier'],'extra' if extra else 'safety-only')

    def test_failed_tier(self):
        self.prepare(slow=True)
        with patch('rehearsal.analyze') as analyze:
            out=self.run_layers()
            analyze.assert_not_called()
        self.assertFalse(out['null']['overhead_pass'])
        self.assertEqual(len(out['null']['counter_coverage']),16)
        self.assertIsNone(out['primed'])

    def test_change_after_roster_before_reviews(self):
        for layer in ('null','primed'):
            self.prepare()
            def change(*args):
                folder=self.n if layer=='null' else self.p
                path=folder/'5'/'events.json'
                path.write_bytes(path.read_bytes()+b' ')
                return both(*args)
            with patch('rehearsal.both',side_effect=change),patch('integrate.score') as score:
                with self.assertRaisesRegex(ValueError,'changed after roster'):
                    self.run_layers()
                score.assert_not_called()

    def test_stale_primed_review_before_null_scoring(self):
        self.prepare()
        path=self.p/'3'/'private.jsonl'
        path.write_bytes(path.read_bytes().replace(b'"gpu_power": 10',b'"gpu_power": 11'))
        with patch('integrate.score') as score:
            with self.assertRaisesRegex(ValueError,'review mismatch'):self.run_layers()
            score.assert_not_called()

    def test_changed_identity_with_reissued_reviews(self):
        self.prepare()
        for name in ('pending.json','private.jsonl'):
            p=self.p/'0'/name
            p.write_text(p.read_text().replace('"run16"','"changed"'))
        self.args['primed_reviews']=reviews(self.p,'primed','extra')
        with patch('integrate.score') as score:
            with self.assertRaisesRegex(ValueError,'launch roster mismatch'):self.run_layers()
            score.assert_not_called()

    def test_untrusted_launch_record(self):
        self.prepare()
        path=self.args['null_launch']['roster']
        path.write_bytes(path.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'untrusted launch'):self.run_layers()

    def test_change_after_reviews_before_counters(self):
        from counters import collect_report
        self.prepare()
        def change(folder,*args):
            if folder==self.p:
                p=folder/'8'/'events.json'
                p.write_bytes(p.read_bytes()+b' ')
            return collect_report(folder,*args)
        with patch('rehearsal.collect_report',side_effect=change),patch('integrate.score') as score:
            with self.assertRaisesRegex(ValueError,'counters differ'):self.run_layers()
            score.assert_not_called()

    def test_failed_null_preserves_safety_only_primed(self):
        self.prepare(extra=False,slow=True)
        out=self.run_layers()
        self.assertFalse(out['null']['overhead_pass'])
        self.assertEqual(len(out['null']['shifts']),16)
        self.assertEqual(len(out['null']['counter_coverage']),16)
        self.assertEqual(out['primed']['tier'],'safety-only')
        self.assertIsNone(out['primed']['null_review_pins'])
        self.assertEqual(len(out['primed']['shifts']),16)
        self.assertEqual([r['sample_pairs'] for r in out['primed']['counter_coverage']],[0]*16)

    def test_different_boot_with_matching_digest(self):
        self.prepare()
        launch=self.args['primed_launch']
        record=json.loads(launch['roster'].read_bytes())
        record['boot_id']='second-boot'
        raw=json.dumps(record).encode()
        launch['roster'].write_bytes(raw)
        launch['trusted_pin']=(*launch['trusted_pin'][:2],record['boot_id'],sha256(raw).hexdigest())
        with patch('integrate.score') as score,patch('rehearsal.analyze') as analyze:
            with self.assertRaisesRegex(ValueError,'different boot clocks'):
                self.run_layers()
            score.assert_not_called()
            analyze.assert_not_called()
