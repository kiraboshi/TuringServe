import unittest

from r120_replay import ORDER, KINDS, PADS, fixture, signature, digest, replay
from test_r118_replay import log_text


def fake_rows(i, hint, case):
    pad = PADS[case]
    rows=[]
    live=[]
    for pos,kind in enumerate(KINDS):
        body,answer=fixture(case,hint,pos)
        length = {0:570,1:571,2:572}[pad]
        target = length-128 if hint else length
        restored = {0:442,1:443,2:13}[pad] if hint else 13
        count = (0,0,restored,13 if restored==13 else 0,0,0)[pos]
        total = 33 if pos in (0,3) else length
        evidence=dict(task=str(pos),cache=int(pos in (1,2,3)),hint=int(pos==1 and hint),disk=0,
            tail=None,lcp=(0,16,443,16,16,443)[pos],total=total,
            created=([29],[13,target],[length],[33] if count else [13,33],[length-128],[length-128])[pos],
            restored=[[count,count]] if count else [])
        events=[['restore',count,count]] if count else []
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
            wall=1000+i*200+pos*11,start_s=pos*11+.001,send_s=pos*11+.01,end_s=pos*11+10,
            memory_some_us=0,io_some_us=0,ttft_ms=300))
    return rows

def series(case):
    return [dict(size=48, hint=h, rows=fake_rows(i, h, case)) for i, h in enumerate(ORDER)]


def logs(arms):
    return [log_text(a["rows"]) for a in arms]


class BoundaryReplay(unittest.TestCase):
    def test_isolated_cases(self):
        for case in PADS:
            arms = series(case)
            replay(arms, logs(arms), case)
            for other in PADS:
                if other != case:
                    mixed = series(case)
                    mixed[1] = series(other)[1]
                    with self.assertRaisesRegex(ValueError, "request parity"):
                        replay(mixed, logs(mixed), case)

    def test_incomplete_and_reused(self):
        arms = series("C")
        for bad in (arms[:1], arms[::-1], [arms[0], arms[1], arms[1], arms[3]]):
            with self.assertRaises(ValueError):
                replay(bad, logs(bad), "C")
        arms[0]["rows"] = arms[0]["rows"][:4]
        with self.assertRaises(ValueError):
            replay(arms, logs(arms), "C")

    def test_boundary_and_control(self):
        for case in PADS:
            for i in (0, 1):
                for delta in (-1, 1):
                    arms = series(case)
                    arms[i]["rows"][2]["evidence"]["lcp"] += delta
                    with self.assertRaisesRegex(ValueError, "rendered prefix"):
                        replay(arms, logs(arms), case)
                for pos in (2, 3, 4, 5):
                    arms = series(case)
                    row = arms[i]["rows"][pos]
                    bad = 0 if row["timings"]["cache_n"] else 13
                    row["timings"].update(cache_n=bad, prompt_n=row["evidence"]["total"]-bad)
                    with self.assertRaisesRegex(ValueError, "token counts"):
                        replay(arms, logs(arms), case)

    def test_restore_and_eviction(self):
        for case in PADS:
            for i in (0, 1):
                arms = series(case)
                e = arms[i]["rows"][2]["evidence"]
                e["restored"][0][1] -= 1
                e["events"][0][2] -= 1
                with self.assertRaisesRegex(ValueError, "restore bound"):
                    replay(arms, logs(arms), case)
        arms = series("C")
        arms[1]["rows"][2]["evidence"]["events"][1][1] = 443
        with self.assertRaisesRegex(ValueError, "non-FIFO"):
            replay(arms, logs(arms), "C")

    def test_raw_log_and_truth(self):
        arms = series("C")
        raw = logs(arms)
        raw[1] = raw[1].replace("n_past = 443", "n_past = 444")
        with self.assertRaisesRegex(ValueError, "log mismatch"):
            replay(arms, raw, "C")
        for key, value in (("text", "2369"), ("request_sha256", "wrong"), ("done", False),
                           ("io_some_us", 300000)):
            arms = series("C")
            arms[0]["rows"][5][key] = value
            with self.assertRaises(ValueError):
                replay(arms, logs(arms), "C")
