import unittest

from r118_cases import pairs


class Cases(unittest.TestCase):
    def test_matrix(self):
        self.check_matrix(list(pairs()))

    def test_shifted_lcp_rejected(self):
        for i, row in enumerate(pairs()):
            for delta in (-1, 1):
                with self.subTest(case=i, kind=row['kind'], delta=delta):
                    rows = list(pairs())
                    rows[i]['expected']['lcp'] += delta
                    with self.assertRaisesRegex(AssertionError, 'prefix length'):
                        self.check_matrix(rows)

    def test_parameter_drift_rejected(self):
        for i, row in enumerate(pairs()):
            for position, field in enumerate(('seed', 'max_tokens')):
                with self.subTest(case=i, kind=row['kind'], field=field):
                    rows = list(pairs())
                    rows[i]['requests'][position][field] += 1
                    with self.assertRaisesRegex(AssertionError, 'request parity'):
                        self.check_matrix(rows)

    def check_matrix(self, rows):
        index = {(r['kind'], r['length'], r['hint']): r for r in rows}
        self.assertEqual(len(rows), 18)
        self.assertEqual(len(index), 18)
        for (kind, length, hint), row in index.items():
            first, second = row['requests']
            self.assertTrue(first['cache_prompt'] and second['cache_prompt'])
            self.assertNotIn('shared_prefix_opener', second)
            self.assertEqual(first.get('shared_prefix_opener'), True if hint else None)
            off = index[kind, length, False]
            expected_first = dict(off['requests'][0])
            self.assertNotIn('shared_prefix_opener', expected_first)
            if hint:
                expected_first['shared_prefix_opener'] = True
            self.assertEqual(first, expected_first, 'request parity')
            self.assertEqual(second, off['requests'][1], 'request parity')
            self.assertEqual(row['message_hashes'], off['message_hashes'])
            self.assertEqual(row['answers'], off['answers'])
            e = row['expected']
            self.assertEqual(e['created'], [13, length-128 if hint else length])
            expected_lcp = 443 if kind == 'edit' else length + (4 if kind == 'append' else 0)
            self.assertEqual(e['lcp'], expected_lcp, 'prefix length')
            self.assertLessEqual(e['cache_n'], e['lcp'])
            if kind == 'edit':
                self.assertEqual(row['answers'], ['2369', '8369'])
                a, b = [x['messages'][0]['content'] for x in row['requests']]
                self.assertEqual(a.replace('2369', '8369', 1), b)
                n = {572: 13, 571: 443, 570: 442}[length] if hint else 13
            elif kind == 'repeat':
                self.assertEqual(first['messages'], second['messages'])
                n = length-128 if hint else 13
            else:
                self.assertEqual(row['answers'], ['1629', '120'])
                self.assertEqual(second['messages'][1]['content'], '1629' if kind == 'append' else '9629')
                if kind == 'append':
                    self.assertEqual(e['restored'], [])
                    self.assertEqual(e['cache_n'], length+4)
                    continue
                n = length-128 if hint else length
            self.assertEqual(e['restored'], [[n, n]])
            self.assertEqual(e['cache_n'], n)


if __name__ == '__main__':
    unittest.main()
