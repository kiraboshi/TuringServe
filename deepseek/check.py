"""Regression test for the pinned model. Does not download anything."""
import argparse
import json
import math
import subprocess
from pathlib import Path
from fetch import DEST, MODEL

EXPECTED_ROWS = [
    3761254, 21423064, 43393830, 59167612, 66856340, 90760256,
    102713626, 124208887, 132299707, 156046147, 166659144, 190151656,
    205908595, 221799995, 229652790, 242885025, 266402222, 272635247,
    292721101, 318767571, 330799586, 340849153, 367210763, 383388297,
    399720305, 403715510, 424519351, 443727606, 461333647, 470359963,
    485013349, 508374185, 514936378, 530648676, 559211138, 574642549,
    588659453, 602129445, 613961989, 628587153, 650379949, 659705602,
    677641837, 696762171, 713555669, 732381611, 744097420, 754678048,
]

def validate(binary, root):
    for item in MODEL['files']:
        if (root/item['name']).stat().st_size != item['size']:
            raise ValueError('Unexpected shard length: '+item['name'])
    run = subprocess.run([binary, root, '--smoke'], check=True, text=True, stdout=subprocess.PIPE)
    lines = run.stdout.strip().splitlines()
    if len(lines)!=5 or lines[0]!='deepseek41 tensors=1043 routed_projections=120':
        raise ValueError('Unexpected tensor inventory')
    if list(map(int,lines[1].split()[1:])) != EXPECTED_ROWS:
        raise ValueError('Engram indexing mismatch')
    norms = [float(row.split('=')[-1]) for row in lines[2:]]
    # Captured on CPU. These are regression anchors, not an independent logits oracle.
    for actual, expected in zip(norms,[98.7641,0.392021,0.297691]):
        if not math.isclose(actual,expected,rel_tol=1e-4):
            raise ValueError(f'Norm mismatch {actual} vs {expected}')
    return {'revision':MODEL['revision'],'rows_checked':48,'norms':norms,'component_test':'passed'}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary',type=Path,default=Path('build/deepseek/bin/turingserve-deepseek'))
    p.add_argument('--model',type=Path,default=DEST)
    a=p.parse_args()
    print(json.dumps(validate(a.binary,a.model)))
