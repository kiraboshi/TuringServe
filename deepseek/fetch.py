"""Resume and verify the pinned five-shard Unsloth model, using bounded memory."""
import concurrent.futures, fcntl, hashlib, json, os, shutil, subprocess, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = json.loads((ROOT/'model.json').read_text())
DEST = ROOT.parent/'models'/MODEL['repo'].split('/')[1]/'UD-IQ1_S'

def checksum(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def fetch(spec):
    path = DEST/spec['name']
    tmp = path.with_suffix('.gguf.part')
    url = f"https://huggingface.co/{MODEL['repo']}/resolve/{MODEL['revision']}/UD-IQ1_S/{path.name}"
    size = spec['size']
    if not path.exists():
        for attempt in range(30):
            offset = tmp.stat().st_size if tmp.exists() else 0
            if offset >= size:
                break
            print(path.name, 'resume at', offset, flush=True)
            cmd = ['curl','-fsSL','--proto','=https','--connect-timeout','30','--speed-limit','1024',
                   '--speed-time','120','-C','-','--max-filesize',str(size),'-o',str(tmp),
                   url+f'?download=true&start={offset}']
            status = subprocess.run(cmd).returncode
            if tmp.exists() and tmp.stat().st_size == size:
                break
            print('retry',path.name,status,flush=True)
            time.sleep(min(120, 3*(attempt+1)))
    source = path if path.exists() else tmp
    if source.stat().st_size != size or checksum(source) != spec['sha256']:
        raise ValueError(f'Unexpected length or SHA256 for {source}. Inspect before retrying.')
    if source != path:
        os.replace(tmp,path)
    print('verified',path.name,flush=True)

if __name__ == '__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    with (DEST/'.fetch.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need = sum(max(0,s['size']-sum(p.stat().st_size for p in (DEST/s['name'],DEST/(s['name']+'.part')) if p.exists())) for s in MODEL['files'])
        if shutil.disk_usage(DEST).free < need+12*1024**3:
            raise SystemExit('Insufficient space including 12 GiB reserve')
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            list(pool.map(fetch,MODEL['files']))
