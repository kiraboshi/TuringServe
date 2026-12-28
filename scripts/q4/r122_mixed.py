"""Generate synthetic R122 requests and replay request-level evidence offline."""
import hashlib
import json
import struct
from pathlib import Path

from boundary_screen import prompts
from r114_opener import (ORDER, digest, fixture, history_check, require, signature)

TOKEN_SHA = "ed0861ec6e484bdc23633ede47acd0664451af7ed9f7bfb5a530d50e55c7de26"


def warmup():
    return fixture(48, False, 0)


def session(hint):
    template, minutes = warmup()
    question = template['messages'][0]['content']
    original, edited, old, new = prompts(0)
    def turn(prompt):
        return [dict(role='user', content=prompt)]
    def continuation(prompt, answer):
        return turn(prompt)+[dict(role='assistant',content=answer)]+turn(question)
    def control(noun, offset):
        table = ''.join(f'{noun} {i:02d} = {offset+i*37}\n' for i in range(48))
        return turn('Read all the following entries. Reply with just the four digits.\n'
                    +table+f'{noun} 37 ='), str(offset+37*37)
    other, part = control('Part', 2000)
    single, code = control('Code', 3000)
    spec = [('opener', turn(original), old),
            ('append', continuation(original,old), minutes),
            ('retry', continuation(original,old), minutes),
            ('edit', turn(edited), new),
            ('continue', continuation(edited,new), minutes),
            ('unrelated', other, part),
            ('return', continuation(edited,new), minutes),
            ('one_shot', single, code)]
    for name, messages, answer in spec:
        body = dict(template, messages=messages, cache_prompt=name!='one_shot')
        if hint and name=='opener':
            body['shared_prefix_opener']=True
        yield name, body, answer
    for name, messages, answer in spec:
        yield 'truth_'+name, dict(template, messages=messages, cache_prompt=False), answer


def requests(hint):
    require(type(hint) is bool, "hint")
    return [("warmup", *warmup()), *session(hint)]


def pins(path=Path(__file__).with_name("r122-tokens.json")):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == TOKEN_SHA, "token digest")
    return json.loads(raw)["rows"]


def verify_tokens(records, hint):
    previous = []
    require(len(records) == 17, "token count")
    for pin, (kind, body, answer) in zip(records, requests(hint)):
        ids = pin["ids"]
        require(kind == pin["name"] and signature(body["messages"]) == pin["messages_sha256"]
                and body["cache_prompt"] is pin["cache_prompt"], "fixture drift")
        packed = struct.pack(f"<{len(ids)}i", *ids)
        require(len(ids) == pin["total"] and hashlib.sha256(packed).hexdigest() == pin["ids_sha256"],
                "token vector")
        limit = min(len(previous), len(ids))
        prefix = next((i for i in range(limit) if previous[i] != ids[i]), limit)
        require(len(previous) == pin["prior_live"] and prefix == pin["lcp"], "prefix")
        # In this vocabulary each decimal digit is one token, 0 through 9 map to 15 through 24.
        tail = [15 + int(ch) for ch in answer]
        require(tail == pin["answer_ids"], "answer tokens")
        previous = ids + tail


def replay(arms):
    """Check recorded rows only. Raw logs and operating guards need a separate audit."""
    records = pins()
    require(len(arms) == 4, "complete ABBA required")
    previous_wall = 0
    for arm, hint in zip(arms, ORDER):
        verify_tokens(records, hint)
        rows = arm["rows"]
        require(arm["hint"] is hint and arm["size"] == 48 and len(rows) == 17
                and len({r["evidence"]["task"] for r in rows}) == 17, "arm or tasks")
        target = 442 if hint else 570
        cache = [0, 0, 574, target, 442 if hint else 0, 574, 0, 13, 0] + [0]*8
        saves = [[29], [13, target], [596], [596], [570] if hint else [13, 570],
                 [596], [13, 570], [576, 596], [442],
                 [442], [592], [592], [442], [592], [442], [592], [442]]
        for i, (kind, body, answer) in enumerate(requests(hint)):
            row, pin, n = rows[i], records[i], cache[i]
            e, t = row["evidence"], row["timings"]
            require(row["wall"] > previous_wall, "arm chronology")
            previous_wall = row["wall"]
            require(row["position"] == i and row["kind"] == kind
                    and row["prompt_sha256"] == pin["messages_sha256"]
                    and row["request_sha256"] == signature(body), "request")
            require(row["text"] == answer and row["text_sha256"] == digest(answer)
                    and row["match"] is True and row["finish"] == "stop" and row["done"] is True,
                    "answer")
            require(e["cache"] == int(body["cache_prompt"]) and e["hint"] == int(i == 1 and hint)
                    and e["disk"] == 0 and e["lcp"] == pin["lcp"] and e["total"] == pin["total"]
                    and n <= e["lcp"] and t["cache_n"] == n and t["prompt_n"] == e["total"] - n
                    and t["predicted_n"] == len(answer)+1, "reuse")
            direct = i in (2, 5)
            require(e["tail"] == ([574, 574, 573, 573] if direct else None)
                    and e["created"] == saves[i]
                    and e["restored"] == ([[n, n]] if n and not direct else []), "checkpoints")
        history_check(rows)


if __name__ == "__main__":
    for hint in (False, True):
        verify_tokens(pins(), hint)
        for i, (kind, body, answer) in enumerate(requests(hint)):
            print(json.dumps(dict(hint=hint, position=i, kind=kind, timed=1 <= i <= 8,
                                  body=body, answer=answer)))
