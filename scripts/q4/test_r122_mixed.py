import tempfile
import unittest
from pathlib import Path

from r122_mixed import ORDER, digest, pins, replay, requests, signature, verify_tokens


def fake_rows(i,hint):
    rows=[]
    live=[]
    for pos,(kind,body,answer) in enumerate(requests(hint)):
        count=([0,0,574,442,442,574,0,13] if hint else [0,0,574,570,0,574,0,13])[pos] if pos<8 else 0
        total=([33]+[570,596,596,570,596,570,596,570]*2)[pos]
        saves=([[29],[13,442 if hint else 570],[596],[596],[570] if hint else [13,570],
                [596],[13,570],[576,596],[442]]+[[442],[592],[592],[442],[592],[442],[592],[442]])
        evidence=dict(task=str(pos),cache=int(1<=pos<=7),hint=int(pos==1 and hint),disk=0,
            tail=[574,574,573,573] if pos in (2,5) else None,
            lcp=([0]+[16,574,596,443,574,16,16,16]*2)[pos],total=total,
            created=saves[pos],restored=[[count,count]] if count and count!=574 else [])
        events=[['restore',count,count]] if evidence['restored'] else []
        for n in list(live):
            if n>count:
                live.remove(n)
                events.append(['invalidate',n,count])
        for n in evidence['created']:
            if len(live)==2:
                events.append(['evict',live.pop(0),None])
            live.append(n)
            events.append(['save',n,len(live)])
        evidence['events']=events
        rows.append(dict(position=pos,kind=kind,request_sha256=signature(body),prompt_sha256=signature(body['messages']),
            text=answer,text_sha256=digest(answer),finish='stop',match=True,done=True,evidence=evidence,
            timings=dict(cache_n=count,prompt_n=total-count,predicted_n=len(answer)+1,prompt_ms=250,predicted_ms=50),
            wall=1000+i*200+pos*4,start_s=pos*4+.001,send_s=pos*4+.01,end_s=pos*4+3,
            memory_some_us=0,io_some_us=0,ttft_ms=300))
    return rows


def series():
    return [dict(size=48, hint=h, rows=fake_rows(i, h)) for i, h in enumerate(ORDER)]


class MixedSession(unittest.TestCase):
    def test_pairs(self):
        off, on = requests(False), requests(True)
        self.assertEqual(len(off), 17)
        self.assertIs(on[1][1].pop("shared_prefix_opener"), True)
        self.assertEqual(on, off)
        self.assertEqual([a for _, _, a in off[1:9]],
                         ["2369", "120", "120", "8369", "120", "3369", "120", "4369"])
        self.assertEqual(off[2][1], off[3][1])
        self.assertEqual(off[5][1], off[7][1])
        for i, (name, body, answer) in enumerate(off[1:9], 1):
            self.assertEqual(off[i+8], ("truth_"+name, dict(body, cache_prompt=False), answer))

    def test_rendered_prefix(self):
        data = pins()
        self.assertEqual([r["lcp"] for r in data], [0]+[16,574,596,443,574,16,16,16]*2)
        self.assertEqual([r["total"] for r in data], [33]+[570,596,596,570,596,570,596,570]*2)
        for hint in (False, True):
            verify_tokens(data, hint)
        for row in data:
            row["lcp"] += 1
            with self.assertRaisesRegex(ValueError, "prefix"):
                verify_tokens(data, False)
            row["lcp"] -= 1

    def test_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)/"changed.json"
            p.write_bytes(Path(__file__).with_name("r122-tokens.json").read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError, "token digest"):
                pins(p)

    def test_replay(self):
        arms = series()
        replay(arms)
        with self.assertRaises(ValueError):
            replay(arms[:3])
        for idx in (0, 1):
            for row in arms[idx]["rows"]:
                events = row["evidence"]["events"]
                for j in range(len(events)):
                    item = events.pop(j)
                    with self.assertRaises(ValueError):
                        replay(arms)
                    events.insert(j, item)

    def test_controls_and_truth(self):
        for pos in (6, 7, 8, *range(9, 17)):
            arms = series()
            arms[1]["rows"][pos]["text"] = "stale"
            with self.assertRaisesRegex(ValueError, "answer"):
                replay(arms)


if __name__ == "__main__":
    unittest.main()
