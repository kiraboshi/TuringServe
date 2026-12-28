"""Linux synthetic rehearsal only. No evidence paths, launch or approval API."""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
import sys

from counters import check_arm
from overhead import PIN, require
from validate import _validate_records, parse

if sys.platform.startswith('linux'):
    import fcntl

NAMES=('pending.json','private.jsonl','events.json','server.log')
ORDER=tuple((i,name) for i in range(16) for name in NAMES)


def seal_mask():
    return (fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW |
            fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL)


def identity(fd):
    st=os.fstat(fd)
    return (st.st_dev,st.st_ino)


def _scope(design,tier):
    require(design in ('null','primed') and type(tier) is str
            and tier in ('extra','safety-only'),'synthetic tier')
    require(design!='null' or tier=='extra','reserved null tier')


def completion(design, batch, manifest, identities, *, tier='extra'):
    """Simulated supervisor receipt. Its digest must be supplied separately."""
    _scope(design,tier)
    return json.dumps(dict(version=1,design=design,batch=batch,tier=tier,
                           schedule=PIN,complete=True,manifest=manifest,objects=identities),
                      separators=(',',':'),sort_keys=True).encode()


class SyntheticReader:
    """Retain private duplicate handles from one completed synthetic handoff."""
    def __init__(self,design,batch,manifest,handles,receipt,trusted_digest,*,tier='extra'):
        _scope(design,tier)
        require(design in ('null','primed') and type(batch) is str and batch,'scope')
        require(type(receipt) is bytes and sha256(receipt).hexdigest()==trusted_digest,
                'untrusted completion')
        self._scope=(design,tier)
        self.records={}
        self.stack=ExitStack()
        with ExitStack() as cleanup:
            objects=[]
            for key,entry,source in zip(ORDER,manifest,handles,strict=True):
                i,name,length,digest=entry
                require(type(i) is int and type(name) is str and (i,name)==key
                        and type(length) is int and length>0,'manifest order or size')
                fd=os.dup(source)
                cleanup.callback(os.close,fd)
                obj=identity(fd)
                require(obj not in objects,'duplicate object')
                objects.append(obj)
                self.records[key]=(fd,obj,length,digest)
            require(receipt==completion(design,batch,manifest,objects,tier=tier),'incomplete or mismatched handoff')
            self._verify_all()
            self.stack=cleanup.pop_all()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.records.clear()
        self.stack.close()

    def _read(self,key):
        fd,obj,length,digest=self.records[key]
        # A temporary duplicate pins this read even if a descriptor number is rebound.
        local=os.dup(fd)
        try:
            require(identity(local)==obj,'object replacement')
            require(fcntl.fcntl(local,fcntl.F_GET_SEALS)&seal_mask()==seal_mask(),'incomplete seals')
            require(os.fstat(local).st_size==length,'size mismatch')
            raw=os.pread(local,length,0)
            require(len(raw)==length and sha256(raw).hexdigest()==digest,'digest mismatch')
            return raw
        finally:
            os.close(local)

    def _verify_all(self):
        for key in ORDER:
            self._read(key)

    def _arm(self,index):
        return {name:self._read((index,name)) for name in NAMES}

    def rehearse(self):
        return [len(samples) for samples in self.details()['samples']]

    def details(self):
        design,tier=self._scope
        extra=tier if design=='primed' and tier!='safety-only' else None
        arms=_validate_records(self._arm,design,tier,extra)
        return dict(arms=arms,samples=self._counters(arms))

    def _counters(self,arms):
        samples=[]
        for index,arm in enumerate(arms):
            raw=self._arm(index)
            require(arm['hashes']=={k:sha256(v).hexdigest() for k,v in raw.items()},'pass drift')
            pending=parse(raw['pending.json'])
            stream=[parse(line) for line in raw['private.jsonl'].splitlines()]
            samples.append(check_arm(arm,pending,stream))
        self._verify_all()
        return samples
