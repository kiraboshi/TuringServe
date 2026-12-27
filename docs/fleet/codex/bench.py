"""Loopback TuringServe screen. Run with python3 bench.py NAME.jsonl [--port 1236]."""
import argparse, hashlib, json, os, subprocess, threading, time, signal
from pathlib import Path
from urllib.request import Request, urlopen
from contextlib import contextmanager

PROMPTS = (
    "Explain how a transformer language model generates text, from tokens through attention to output. Give a detailed answer of at least 250 words.",
    "Describe in depth how a modern computer manages memory. Include examples of paging, caching, and memory allocation in at least 250 words.",
    "Write a long, detailed tutorial on building an efficient inference service for local language models.",
)
ANCHORS = ["dcfecd29158aa85fda35ec0c85a57e91f29f3eb62f4af63788aea226fc73296a",
           "97ecc9342eeebead4c762745223d664ad1a82879d9510b972c9bb0fcf459ffd7"]
LOCK = Path.home() / "Documents/deepseek-harness/default-workspace/fleet/GPU_BENCH.lock"

@contextmanager
def claim():
    with LOCK.open('x') as owner:
        owner.write(f'codex PID {os.getpid()} benchmark {time.time()}\n')
        owner.flush()
        try:
            yield
        finally:
            if LOCK.exists() and LOCK.stat().st_ino == os.fstat(owner.fileno()).st_ino:
                LOCK.unlink()

def sensors():
    hw = next(p for p in Path('/sys/class/hwmon').glob('hwmon*') if (p/'name').read_text().strip()=='coretemp')
    g = subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,power.draw,memory.free,utilization.gpu,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown','--format=csv,noheader,nounits'],text=True,timeout=4).strip().split(', ')
    return dict(cpu=int((hw/'temp1_input').read_text())/1000,gpu=float(g[0]),watts=float(g[1]),
                free_mb=int(g[2]),util=int(g[3]),slow='Active' in g[4:],
                throttle=int(Path('/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count').read_text()))

def api(path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    return urlopen(Request(f'http://127.0.0.1:{args.port}/'+path,data,{'Content-Type':'application/json'}),timeout=90)

def decode(index, n, abort):
    with api('slots') as f:
        if any(slot['is_processing'] for slot in json.load(f)): raise RuntimeError('busy slot')
    payload=dict(model=args.model,stream=True,temperature=0,seed=42,cache_prompt=False,max_tokens=n,
                 messages=[dict(role='user',content=PROMPTS[index])])
    start=time.monotonic()
    first=last=timing=None
    chunks=[]
    with api('v1/chat/completions',payload) as response:
        for line in response:
            if abort.is_set(): raise RuntimeError('thermal or sampling guard')
            if not line.startswith(b'data: '): continue
            if line.strip()==b'data: [DONE]': break
            part=json.loads(line[6:])
            if 'error' in part or part.get('model',args.model)!=args.model: raise RuntimeError('unexpected response')
            if part.get('timings'): timing=part['timings']
            for choice in part.get('choices',[]):
                content=choice.get('delta',{}).get('content')
                if content:
                    last=time.monotonic()
                    if first is None: first=last
                    chunks.append(content)
    if not timing or first is None or last<=first: raise RuntimeError('missing timings or visible output')
    count=timing['predicted_n']
    digest=hashlib.sha256(''.join(chunks).encode()).hexdigest()
    anchor=ANCHORS[index] if index<len(ANCHORS) and n==384 and args.model=='Qwen4-35B-A3B' else None
    return dict(index=index,requested=n,tokens=count,server_tps=count*1000/timing['predicted_ms'],
                stream_tps=(count-1)/(last-first),span=last-first,ttft_ms=(first-start)*1000,
                sha256=digest,anchor_match=(digest==anchor if anchor else None),timings=timing)

def run(log):
    stop,abort=threading.Event(),threading.Event()
    def emit(event,**row):
        log.write(json.dumps(dict(event=event,wall=time.time(),**row))+'\n')
        log.flush()
    def sample():
        try:
            s=sensors()
            emit('sample',**s)
            if s['cpu']>=97 or s['gpu']>=85 or s['slow']: abort.set()
        except Exception as e:
            abort.set()
            emit('error',error=str(e))
    def monitor():
        while not stop.wait(1): sample()
    with api('v1/models') as f:
        if args.model not in [x['id'] for x in json.load(f)['data']]: raise RuntimeError('model mismatch')
    emit('config',model=args.model,port=args.port,temperature=0,seed=42,cache_prompt=False)
    sample()
    if abort.is_set(): raise RuntimeError('initial guard')
    thread=threading.Thread(target=monitor,daemon=True)
    thread.start()
    try:
        emit('warmup',**decode(0,16,abort))
        rows=[]
        for index in range(3):
            if abort.is_set(): raise RuntimeError('thermal guard')
            row=decode(index,args.tokens,abort)
            rows.append(row)
            emit('request',**row)
    finally:
        stop.set()
        thread.join()
    sample()
    tokens=sum(r['tokens'] for r in rows)
    result=dict(tokens=tokens,server_tps=tokens*1000/sum(r['timings']['predicted_ms'] for r in rows),
                stream_tps=(tokens-len(rows))/sum(r['span'] for r in rows),
                speed_pass=not abort.is_set() and all(r['server_tps']>=50 and r['tokens']>=384 and not r['timings'].get('cache_n') for r in rows),
                hashes_ok=all(r['anchor_match'] for r in rows[:2]) if rows[0]['anchor_match'] is not None else None)
    emit('summary',**result)
    print(result)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--model',default='Qwen4-35B-A3B')
    parser.add_argument('--port',type=int,default=1236)
    parser.add_argument('--tokens',type=int,default=384)
    args=parser.parse_args()
    signal.signal(signal.SIGTERM,lambda *_: exit(143))
    with claim(),args.output.open('x') as f: run(f)
