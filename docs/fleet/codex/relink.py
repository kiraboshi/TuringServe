"""Relink an isolated VERIFY_DMA backend using a matching production object set."""
from pathlib import Path
import hashlib, shlex, subprocess, sys
base,variant,dest=[Path(p).resolve() for p in sys.argv[1:]]
obj='ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/ggml-cuda.cu.o'
def check(path):
    commands=subprocess.check_output(['ninja','-t','commands','ggml-cuda'],cwd=path/'build-cuda',text=True).splitlines()
    compile_cmd,=[c for c in commands if c.endswith(' -o '+obj)]
    link,=[c for c in commands if ' -shared ' in c and ' -o bin/libggml-cuda.so.' in c]
    return compile_cmd.replace(str(path),'ROOT'),link
cmd,link=check(base)
assert cmd==check(variant)[0]
def manifest(path):
    return {str(p.relative_to(path)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (path/'ggml').rglob('*') if p.is_file()}
a,b=manifest(base),manifest(variant)
assert set(a)==set(b) and [k for k in a if a[k]!=b[k]]==['ggml/src/ggml-cuda/moe_cache.cuh']
source=variant/'build-cuda'/obj
assert source.stat().st_mtime_ns >= (variant/'ggml/src/ggml-cuda/moe_cache.cuh').stat().st_mtime_ns
assert b'TURINGSERVE_Q4_VERIFY_DMA' in source.read_bytes()
dest.mkdir(exist_ok=False)
lib=dest/'libggml-cuda.so.0'
args=shlex.split(link)
assert args[:2]==[':','&&'] and args[-2:]==['&&',':'] and args.count(obj)==1
args=args[2:-2]
args[args.index(obj)]=str(source)
args[args.index('-o')+1]=str(lib)
args=[v for v in args if not v.startswith('-Wl,--dependency-file=')]
subprocess.run(args,cwd=base/'build-cuda',check=True)
print(hashlib.sha256(lib.read_bytes()).hexdigest(),lib)
