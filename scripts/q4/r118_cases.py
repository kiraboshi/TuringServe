"""Generate independent offline request pairs. No server calls or measurements."""
import json
from copy import deepcopy

from boundary_screen import PADS, prompts
from r114_opener import SIZES, fixture, signature


def pairs():
    for hint in (False, True):
        for pad in PADS:
            original, edited, old, new = prompts(pad)
            body, _ = fixture(48, hint, 1)
            body['messages'][0]['content'] = original
            follow = deepcopy(body)
            follow.pop('shared_prefix_opener', None)
            follow['messages'][0]['content'] = edited
            yield plan('edit', hint, 570 + pad, 443, body, old, follow, new)
        for size in (48, 80):
            length = SIZES[size]
            for kind in ('repeat', 'append', 'rollback'):
                body, old = fixture(size, hint, 1)
                follow = deepcopy(body)
                follow.pop('shared_prefix_opener', None)
                lcp, new = length, old
                if kind != 'repeat':
                    question, new = fixture(size, False, 0)
                    assistant = old if kind == 'append' else '9629'
                    follow['messages'].append(dict(role='assistant', content=assistant))
                    follow['messages'].extend(question['messages'])
                    if kind == 'append':
                        lcp += len(old)
                yield plan(kind, hint, length, lcp, body, old, follow, new)


def plan(kind, hint, length, lcp, body, old, follow, new):
    last = length - 128 if hint else length
    if kind == 'append':
        restore, cache = [], lcp
    else:
        cache = last if last <= lcp and (last < length or kind == 'rollback') else 13
        restore = [[cache, cache]]
    return dict(kind=kind, hint=hint, length=length, requests=[body, follow],
                answers=[old, new], message_hashes=[signature(b['messages']) for b in (body, follow)],
                expected=dict(created=[13, last], lcp=lcp, restored=restore, cache_n=cache))


if __name__ == '__main__':
    for pair in pairs():
        print(json.dumps(pair, sort_keys=True))
