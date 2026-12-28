import json
import unittest
from pathlib import Path
from fixtures import sequence, signature
from verify import verify,verify_matrix


class Fixtures(unittest.TestCase):
    def test_sessions(self):
        arms=verify()
        self.assertEqual(sum(a['dispatch'] for a in arms),270)
        self.assertEqual([a['sid'] for a in arms if not a['eligible']],[1,2,3,4])
        for n in (40,48):
            group=[a for a in arms if a['n']==n]
            self.assertEqual(sorted(a['retries'] for a in group),[0,0,1,1,2,2])
            self.assertEqual(sorted(a['delta'] for a in group),[-21,-1,0,1,23,34])

    def test_matrix(self):
        verify_matrix(self.records())

    def records(self):
        return json.loads(Path(__file__).with_name('matrix.json').read_text())

    def test_mutations(self):
        records=self.records()
        for i in (0,4,10):
            for field in ('lcp','total','answer','request','hint_request'):
                row=records[i]['transitions'][1]
                old=row[field]
                row[field]=None
                with self.assertRaises(AssertionError):verify_matrix(records)
                row[field]=old

    def test_bounds(self):
        for sid,h in [(0,False),(17,True),(True,True),(1,1)]:
            with self.assertRaises(ValueError):list(sequence(sid,h))
