"""Run only during an allocated GPU window with the production model already unloaded.
Does not manage any service. A0 and A1 use the same experimental binary with one flag changed.
"""
import argparse,csv,hashlib,json,os,re,statistics,subprocess,time
from pathlib import Path
from bench import sensors,claim

home=Path.home()
root=home/'Documents/Codex/2026-12-27/can-y'
base=root/'outputs/TuringServe'
fleet=home/'Documents/deepseek-harness/default-workspace/fleet/codex'
model,=(base/'models').glob('Qwen4-35B-A3B-UD-Q2_K_XL/*00001-of-00002.gguf')
continuation=root/'work/pilot/continuation.txt'
lib=fleet/'verify-v2/libggml-cuda.so.0'
exe=fleet/'verify'
def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def gpu_users():
    return set(subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=5).split())

def summary(directory):
    result={}
    for name in ('A0','A1'):
        with (directory/(name+'.csv')).open() as f: rows=list(csv.DictReader(f))
        keys=[(r['round'],r['position'],int(r['width'])) for r in rows]
        if name=='A0': reference=keys
        if keys!=reference or len(keys)!=90: raise ValueError('incomplete or mismatched trials')
        log=(directory/(name+'.log')).read_text()
        pin=re.search(r'q4-pin: (\d+) tensors, (\d+) MiB registered',log)
        slots=re.search(r'allocated [\d.]+ MiB \((\d+) slots, pools=1 slabs=1',log)
        if not pin or int(pin[1])<1 or not slots: raise ValueError('pin or cache allocation missing')
        t={}
        for w in (1,2,3,4,6,8):
            ms=[float(r['ms']) for r in rows if int(r['width'])==w]
            if len(ms)!=15 or min(ms)<=0: raise ValueError('incomplete width')
            t[w]=dict(median_ms=statistics.median(ms),mean_ms=statistics.mean(ms))
        result[name]=dict(widths=t,sha256=digest(directory/(name+'.bin')),allocation=[*pin.groups(),slots[1]])
    if result['A0']['allocation']!=result['A1']['allocation']: raise ValueError('different cache or pins')
    result['exact']=result['A0']['sha256']==result['A1']['sha256']
    result['width8_ms_saved']=result['A0']['widths'][8]['mean_ms']-result['A1']['widths'][8]['mean_ms']
    return result

def trial(directory,mode,env,allow):
    name='A'+str(mode)
    def sample(f):
        s=sensors()
        print(json.dumps(dict(wall=time.time(),**s)),file=f,flush=True)
        return s
    with (directory/(name+'.thermal')).open('x') as thermal:
        for i in range(60):
            if gpu_users()-allow: raise RuntimeError('GPU busy')
            s=sample(thermal)
            if s['cpu']<88 and s['gpu']<78 and s['free_mb']>6500 and not s['slow']: break
            time.sleep(2)
        else: raise RuntimeError('no cool window')
        with (directory/(name+'.log')).open('x') as log,(directory/(name+'.csv')).open('x') as out:
            p=subprocess.Popen([exe,model,continuation,directory/(name+'.bin')],stdout=out,stderr=log,
                               env=dict(env,TURINGSERVE_Q4_VERIFY_DMA=str(mode)))
            try:
                deadline=time.monotonic()+150
                while p.poll() is None:
                    s=sample(thermal)
                    if s['cpu']>=97 or s['gpu']>=85 or s['slow']: raise RuntimeError('thermal guard')
                    if time.monotonic()>deadline or gpu_users()-allow-{str(p.pid)}: raise RuntimeError('timeout or contention')
                    time.sleep(1)
                if p.returncode: raise RuntimeError(f'{name} failed {p.returncode}')
            finally:
                if p.poll() is None:
                    p.terminate()
                    try: p.wait(8)
                    except subprocess.TimeoutExpired: p.kill(); p.wait()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,help='new directory, only with idle GPU')
    parser.add_argument('--idle-voice-pid',type=int)
    args=parser.parse_args()
    env=dict(os.environ,LD_LIBRARY_PATH=str(lib.parent)+':'+os.getenv('LD_LIBRARY_PATH',''),
             TURINGSERVE_Q4_PIN_MB='12900',TURINGSERVE_Q4_NAP_US='150',TURINGSERVE_Q4_PROJECT='0',
             TURINGSERVE_Q4_POOLS='1',TURINGSERVE_Q4_SLABS='1',TURINGSERVE_Q4_ADMIT='0',
             TURINGSERVE_Q4_CACHE_LAYERS='40',TURINGSERVE_EXPERT_CACHE_MB='2880',TURINGSERVE_Q4_WIDE='1',
             TURINGSERVE_Q4_DMA='0',TURINGSERVE_Q4_IO='0',TURINGSERVE_FUSE_EXPERTS='1')
    assert digest(lib)=='c374361107d83557f022bb23d9aa525a18c559a2efe4f87c778b84bd2b8de2af'
    linked=subprocess.check_output(['ldd','-r',exe],env=env,text=True,stderr=subprocess.STDOUT)
    assert str(lib) in linked and 'undefined symbol' not in linked and 'not found' not in linked
    assert continuation.is_file()
    print('Preflight OK',sensors(),gpu_users())
    if args.run:
        allow=set()
        if args.idle_voice_pid:
            assert b'gpu_voice.py' in Path(f'/proc/{args.idle_voice_pid}/cmdline').read_bytes()
            allow.add(str(args.idle_voice_pid))
        with claim():
            args.run.mkdir(exist_ok=False)
            for mode in (0,1): trial(args.run,mode,env,allow)
            result=summary(args.run)
            (args.run/'summary.json').write_text(json.dumps(result,indent=2))
            print(result)
            if not result['exact']: raise RuntimeError('logit mismatch')
