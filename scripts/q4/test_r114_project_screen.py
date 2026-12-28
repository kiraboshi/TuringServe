import copy
import json
import tempfile
import unittest
from pathlib import Path

from r114_project_screen import FIXED, score, summarize_prefix


from r114_opener import ORDER,KINDS,fixture,signature,digest

def fake_rows(i,hint):
    rows=[]
    live=[]
    for pos,kind in enumerate(KINDS):
        body,answer=fixture(48,hint,pos)
        target=442 if hint else 570
        count=(0,0,442 if hint else 13,442 if hint else 13,570,0)[pos]
        total=(33,570,570,570,603,33)[pos]
        evidence=dict(task=str(pos),cache=int(pos!=0),hint=int(pos==1 and hint),disk=0,
            lcp=(0,16,560,570,574,16)[pos],total=total,
            created=([29],[13,target],[570],[570],[603],[33])[pos],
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
            text_sha256=digest(answer),finish='stop',match=True,done=True,evidence=evidence,
            timings=dict(cache_n=count,prompt_n=total-count,predicted_n=len(answer)+1,prompt_ms=250,predicted_ms=50),
            wall=1000+i*200+pos*11,start_s=pos*11+.001,send_s=pos*11+.01,end_s=pos*11+10,
            memory_some_us=0,io_some_us=0,ttft_ms=300))
    return rows

def log_text(rows):
    lines=[]
    for row in rows:
        e=row['evidence']
        prefix='id  0 | task '+e['task']+' | '
        lines.extend([prefix+'processing task, is_child = 0',prefix+'r114 cache={cache} hint={hint} tokens={total} lcp={lcp} disk=0'.format(**e)])
        for op,n,x in e['events']:
            label={'save':f'created context checkpoint {x} of 2','restore':'restored context checkpoint',
                   'invalidate':'erased invalidated context checkpoint','evict':'erasing old context checkpoint'}[op]
            extra={'restore':f'n_past = {x}, ','invalidate':f'n_swa = 0, pos_next = {x}, '}.get(op,'')
            lines.append(prefix+f'{label} (pos_min = {n-1}, pos_max = {n-1}, n_tokens = {n}, {extra}size = 63 MiB)')
    return chr(10).join(lines)+chr(10)

class NapScreen(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"screen.jsonl"
        self.arms = []
        for i,hint in enumerate(ORDER):
            project=2
            rows=fake_rows(i,hint)
            env = {"TURINGSERVE_Q4_"+k: str(v) for k,v in dict(FIXED, PROJECT=project).items()}
            env["TURINGSERVE_Q4_DEMAND_MAP"] = "1"
            env["TURINGSERVE_EXPERT_CACHE_MB"] = "4500"
            before = dict(pid=555, start_ticks=100+i*20000, utime=200, stime=100,
                          begin_s=10.95, end_s=10.96)
            after = dict(before, utime=1200+i, stime=200, begin_s=65.01, end_s=65.02)
            self.arms.append(dict(size=48,hint=hint,env=env, slots=10920, pinned_mib=12656, guards_ok=True,
                                  launch_s=80+i*200, cleanup_s=170+i*200, origin_wall=1000+i*200,
                                  clk_tck=100, origin_s=100+i*200, before=before, after=after,
                                  preflight=dict(seconds=5, memory_some_us=0, io_some_us=0), rows=rows))

    def evaluate(self, arms):
        self.path.write_text("".join(json.dumps(a)+"\n" for a in arms))
        return score(self.path)

    def test_sessions(self):
        self.assertEqual(self.evaluate(self.arms)['verdict'],'inconclusive')
        for a in self.arms[1:3]:
            a['rows'][2]['end_s']-=1
            a['rows'][4]['ttft_ms']+=10
        result=self.evaluate(self.arms)
        self.assertEqual(result['verdict'],'hint faster in both orders')
        self.assertAlmostEqual(result['hint_minus_default'][0]['session_s'],-1)
        self.assertAlmostEqual(result['hint_minus_default'][0]['secondary_three_s'],-1)
        self.assertAlmostEqual(result['arms'][0]['secondary_three_s'],29.997)
        self.assertEqual(result['hint_minus_default'][1]['ttft_ms']['append'],10)
        self.arms[1]['rows'][1]['end_s']+=1
        self.assertEqual(self.evaluate(self.arms)['verdict'],'inconclusive')

    def test_replay_and_deadlines(self):
        for change in ("copy", "shift", "late", "equal", "wall"):
            arms = copy.deepcopy(self.arms)
            if change == "copy":
                arms[2]["rows"] = arms[1]["rows"]
            elif change == "shift":
                for key in ("launch_s", "origin_s", "origin_wall", "cleanup_s"):
                    arms[3][key] += 1000
                for row in arms[3]["rows"]:
                    row["wall"] += 1000
            elif change == "late":
                arms[0]["cleanup_s"] = 261
            elif change == "equal":
                arms[0]["before"]["end_s"] = 11.001
            else:
                arms[1]["rows"][2]["wall"] += 0.1
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.evaluate(arms)

    def test_prefix_validation(self):
        for n in range(1, 5):
            self.assertEqual(len(summarize_prefix(self.arms[:n])), n)
        pending = [dict(a, guards_ok=False) for a in self.arms]
        self.assertEqual(len(summarize_prefix(pending, pending=True)), 4)
        with self.assertRaises(ValueError):
            self.evaluate(pending)
        for bad in ([], self.arms*2, self.arms[:1]*2, self.arms[1:2]):
            with self.assertRaises(ValueError):
                summarize_prefix(bad)
        with self.assertRaises(ValueError):
            self.evaluate(self.arms[:2])

    def test_rejections(self):
        for path, value in [
                (("env", "TURINGSERVE_Q4_DEMAND_MAP"), "0"), (("env", "TURINGSERVE_Q4_NAP_US"), "100"), (("env", "TURINGSERVE_Q4_PROJECT"), "0"), (("clk_tck",), 1000),
                (("rows",2,"evidence","restored"),[[561,13]]), (("rows",2,"evidence","hint"),1),
                (("rows",1,"evidence","created"),[13,442]),(("rows",3,"evidence","lcp"),569),
                (("rows",4,"timings","cache_n"),580),(("rows",5,"evidence","lcp"),200),
                (("rows",0,"evidence","disk"),1),(("rows",0,"evidence","cache"),1),
                (("rows",2,"timings","predicted_n"),6),(("rows",4,"request_sha256"),"wrong"),
                (("guards_ok",), False), (("origin_s",), 10), (("slots",), 8730),
                (("before", "end_s"), 11.1), (("after", "start_ticks"), 12),
                (("after", "pid"), 444), (("after", "stime"), 90),
                (("after", "utime"), True), (("after", "begin_s"), 42.9),
                (("preflight", "memory_some_us"), 50000), (("rows", 0, "io_some_us"), 200000),
                (("rows", 1, "send_s"), 11.18), (("rows", 3, "text_sha256"), "wrong"), (("rows", 2, "done"), False)]:
            arms = copy.deepcopy(self.arms)
            obj = arms[3]
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.evaluate(arms)
        with self.assertRaises(ValueError):
            self.evaluate(self.arms[:3])
