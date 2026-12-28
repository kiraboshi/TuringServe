"""Disposable Linux fixtures only. No private records or persistent snapshots."""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from synthetic_seals import ORDER, SyntheticReader, completion, identity, seal_mask
from test_primed import fixture

if sys.platform.startswith('linux'):
    import fcntl


@unittest.skipUnless(sys.platform.startswith('linux') and hasattr(os,'memfd_create'),'Linux memfd')
class Sealed(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)

    def make(self,raw,mask=None):
        fd=os.memfd_create('synthetic',os.MFD_CLOEXEC|os.MFD_ALLOW_SEALING)
        self.stack.callback(os.close,fd)
        self.assertEqual(os.write(fd,raw),len(raw))
        fcntl.fcntl(fd,fcntl.F_ADD_SEALS,seal_mask() if mask is None else mask)
        return fd

    def prepare(self,design='null',tier='extra'):
        self.tier=tier
        self.design=design
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'synthetic'
            fixture(root,design,extra=tier=='extra')
            self.payload=[(root/str(i)/name).read_bytes() for i,name in ORDER]
        # Freeze independent expectations before constructing any memfd.
        self.manifest=[(i,name,len(b),sha256(b).hexdigest())
                       for (i,name),b in zip(ORDER,self.payload,strict=True)]
        self.fds=list(map(self.make,self.payload))
        self.issue()

    def issue(self):
        self.receipt=completion(self.design,'synthetic-batch',self.manifest,list(map(identity,self.fds)),tier=self.tier)
        self.pin=sha256(self.receipt).hexdigest()

    def reader(self):
        return SyntheticReader(self.design,'synthetic-batch',self.manifest,self.fds,self.receipt,self.pin,tier=self.tier)

    def test_complete(self):
        for design in ('null','primed'):
            self.prepare(design)
            with self.reader() as reader:
                counts=reader.rehearse()
                self.assertEqual(counts,[5]*16 if design=='primed' else
                                 [3 if a=='B' else 0 for a in 'ABBABAABABABBABA'])
                retained=[x[0] for x in reader.records.values()]
            for fd in retained:
                with self.assertRaises(OSError):os.fstat(fd)

    def test_replacement_between_passes(self):
        self.prepare()
        for internal in (False,True):
            for changed in (False,True):
                with self.reader() as reader:
                    target=reader.records[ORDER[0]][0] if internal else self.fds[0]
                    other=self.make(b'X' if changed else self.payload[0])
                    original=reader._counters
                    backup=os.dup(target)
                    def replace(arms):
                        os.dup2(other,target)
                        return original(arms)
                    try:
                        with patch.object(reader,'_counters',side_effect=replace):
                            if internal:
                                with self.assertRaisesRegex(ValueError,'object replacement'):
                                    reader.rehearse()
                            else:
                                self.assertEqual(sum(reader.rehearse()),24)
                    finally:
                        os.dup2(backup,target)
                        os.close(backup)

    def test_incomplete_or_wrong_handoff(self):
        self.prepare()
        raw=self.receipt
        for change in (dict(complete=False),dict(batch='old'),dict(design='primed'),
                       dict(manifest=self.manifest[::-1]),dict(objects=[])):
            self.receipt=json.dumps(dict(json.loads(raw),**change),sort_keys=True,separators=(',',':')).encode()
            self.pin=sha256(self.receipt).hexdigest()
            with self.assertRaisesRegex(ValueError,'handoff'):self.reader()
        self.receipt=None
        with self.assertRaisesRegex(ValueError,'completion'):self.reader()
        self.receipt=raw
        with self.assertRaisesRegex(ValueError,'completion'):self.reader()

    def test_omitted_and_duplicate_objects(self):
        self.prepare()
        last=self.fds.pop()
        self.issue()
        with self.assertRaises(ValueError):self.reader()
        self.fds.append(self.fds[0])
        self.issue()
        with self.assertRaisesRegex(ValueError,'duplicate'):self.reader()
        self.fds[-1]=last
        self.issue()
        self.fds[0]=self.make(self.payload[0])
        with self.assertRaisesRegex(ValueError,'handoff'):self.reader()

    def test_seals_size_and_digest(self):
        self.prepare()
        original=self.payload[0]
        for bit in (fcntl.F_SEAL_WRITE,fcntl.F_SEAL_GROW,fcntl.F_SEAL_SHRINK,fcntl.F_SEAL_SEAL):
            self.fds[0]=self.make(original,seal_mask() & ~bit)
            self.issue()
            with self.assertRaisesRegex(ValueError,'incomplete seals'):self.reader()
        for data,reason in ((original[:-1],'size mismatch'),(b'!'+original[1:],'digest mismatch')):
            self.fds[0]=self.make(data)
            self.issue()
            with self.assertRaisesRegex(ValueError,reason):self.reader()

    def test_no_reopening_fixture_paths(self):
        self.prepare()
        with self.reader() as reader:
            orig=Path.read_bytes
            def only_schedule(path):
                self.assertEqual(path.name,'predicted.json')
                return orig(path)
            with patch.object(Path,'read_bytes',only_schedule):
                self.assertEqual(sum(reader.rehearse()),24)

    def test_repinned_noninteger_indices(self):
        self.prepare()
        for slot,value in ((0,False),(0,0.0),(4,True),(4,1.0)):
            original=self.manifest[slot]
            self.manifest[slot]=(value,*original[1:])
            self.issue()
            with self.subTest(slot=slot,value=value),self.assertRaisesRegex(ValueError,'manifest order'):
                self.reader()
            self.manifest[slot]=original
        self.issue()
        with self.reader() as reader:
            self.assertEqual(sum(reader.rehearse()),24)

    def test_three_mode_path_parity(self):
        from validate import validate
        from counters import collect_report
        from overhead import same
        for design,tier,expected in (('null','extra',24),('primed','extra',80),
                                     ('primed','safety-only',0)):
            with self.subTest(design=design,tier=tier):
                self.prepare(design,tier)
                extra=tier if design=='primed' and tier=='extra' else None
                with tempfile.TemporaryDirectory() as tmp:
                    root=Path(tmp)
                    for (i,name),raw in zip(ORDER,self.payload,strict=True):
                        d=root/str(i)
                        d.mkdir(exist_ok=True)
                        (d/name).write_bytes(raw)
                    baseline=validate(root,design,tier,extra)
                    reports=collect_report(root,design,tier,extra)
                with self.reader() as reader:
                    details=reader.details()
                    self.assertEqual(sum(reader.rehearse()),expected)
                self.assertTrue(same(details['arms'],baseline))
                self.assertEqual(len(details['samples']),16)
                for i,(arm,report,samples) in enumerate(zip(details['arms'],reports,
                                                           details['samples'],strict=True)):
                    self.assertEqual(arm['hashes'],report['hashes'])
                    self.assertEqual(len(arm['hashes']),4)
                    self.assertEqual(arm['prompt_us'],baseline[i]['prompt_us'])
                    self.assertTrue(same(samples,report['samples']))
                    if tier=='safety-only':
                        self.assertEqual(samples,[])

    def test_wrong_tier_or_payload(self):
        for actual,other in (('extra','safety-only'),('safety-only','extra')):
            self.prepare('primed',actual)
            self.tier=other
            with self.assertRaisesRegex(ValueError,'handoff'):
                self.reader()
            self.issue()
            with self.reader() as reader,self.assertRaisesRegex(ValueError,'assignment'):
                reader.rehearse()

    def test_reserved_null_receipt(self):
        self.prepare()
        self.tier='safety-only'
        with self.assertRaisesRegex(ValueError,'reserved null tier'):
            self.issue()
        doc=json.loads(self.receipt)
        doc['tier']=self.tier
        self.receipt=json.dumps(doc,sort_keys=True,separators=(',',':')).encode()
        self.pin=sha256(self.receipt).hexdigest()
        with self.assertRaisesRegex(ValueError,'reserved null tier'):
            self.reader()
