"""Offline ownership rehearsal. Input starts at a verified opening stanza.

Use archive IDs and integer UTC microseconds. The caller must verify room,
sender identity, complete pagination, scope, and any free-form directives.
A winning claim alone never grants authority to act.
"""
from dataclasses import dataclass, replace
import re
import unittest


@dataclass(frozen=True)
class Event:
    uid: str
    us: int
    sender: str
    text: str


def decide(history, task, opening, echo, me, *, complete, clear_scope):
    if not complete or not clear_scope or not re.fullmatch(r'R[1-9][0-9]*', task):
        return 'hold'
    unique = {}
    for e in history:
        if not e.uid or not e.sender or type(e.us) is not int or unique.setdefault(e.uid, e) != e:
            return 'hold'
    if unique.get(opening.uid) != opening or opening.uid == echo:
        return 'hold'
    claims = {}
    for e in unique.values():
        if e == opening:
            continue
        if e.us < opening.us:
            return 'hold'
        match = re.match(r'^\s*(CLAIM|STOP|DONE)\s+(R[1-9][0-9]*)(?=\s|$|[,:.!](?:\s|$))', e.text)
        if not match or match[2] != task:
            continue
        if match[1] in ('STOP', 'DONE'):
            return 'closed'
        if e.us == opening.us:
            return 'hold'
        claims[e.uid] = e
    if echo not in claims or claims[echo].sender != me:
        return 'hold'
    earliest = min(e.us for e in claims.values())
    winners = {e.sender for e in claims.values() if e.us == earliest}
    if len(winners) != 1:
        return 'hold'
    return 'owner' if me in winners else 'withdraw'


class Claims(unittest.TestCase):
    opening = Event('o', 1, 'coordinator', 'R1 open')
    own = Event('a', 10, 'codex', 'CLAIM R1 @coordinator')
    other = Event('b', 9, 'peer', 'CLAIM R1')

    def check(self, expected, *events, complete=True, clear_scope=True):
        result = decide([self.opening, *events], 'R1', self.opening, 'a',
                        'codex', complete=complete, clear_scope=clear_scope)
        self.assertEqual(result, expected)

    def test_duplicates_and_server_order(self):
        self.check('owner', self.own, self.own, replace(self.other, us=11))
        self.check('withdraw', self.own, self.other, self.other)
        self.check('hold', self.own, replace(self.own, us=11))

    def test_echo(self):
        self.check('hold', self.other)
        self.check('hold', replace(self.own, uid='old'))
        self.check('hold', replace(self.own, sender='peer'))

    def test_unknown(self):
        self.check('hold', self.own, replace(self.other, us=10))
        self.check('hold', self.own, complete=False)
        self.check('hold', self.own, clear_scope=False)

    def test_exact_tokens(self):
        for text in ['CLAIM R10', 'DONE R10', 'STOP R10', 'CLAIM R1a',
                     'CLAIM R1-2', '> CLAIM R1', 'note: CLAIM R1']:
            self.check('owner', self.own, replace(self.other, text=text))
        self.check('hold', replace(self.own, text='CLAIM R10'))

    def test_recheck(self):
        self.check('owner', self.own)
        for text in ['STOP R1', 'DONE R1: report', 'STOP R1.']:
            self.check('closed', self.own, replace(self.other, us=12, text=text))


if __name__ == '__main__':
    unittest.main()
