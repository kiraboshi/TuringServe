"""Independent NumPy check for BOS block zero. Requires numpy and gguf==0.19.0."""

import numpy as np
import gguf
import argparse
import subprocess
from pathlib import Path
from fetch import ROOT, DEST, MODEL

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", type=Path, default=DEST)
parser.add_argument(
    "--binary", type=Path, default=ROOT.parent / "build/deepseek/bin/test-deepseek"
)
args = parser.parse_args()
f = args.model / MODEL["files"][1]["name"]
ts = {t.name: t for t in gguf.GGUFReader(str(f)).tensors}


def row(name, slot=None):
    t = ts[name]
    d = t.data
    if slot is not None:
        d = d[slot]
    return gguf.dequantize(d, t.tensor_type).astype(np.float32)


def w(k):
    return row("blk.0." + k + ".weight")


def rms(x):
    return x / np.sqrt((x * x).mean() + 1e-20)


def sigmoid(x):
    return np.exp(-np.logaddexp(-x, 0))


def mix(x, k):
    a = w("hc_" + k + "_fn") @ rms(x.flatten())
    s = w("hc_" + k + "_scale")
    b = w("hc_" + k + "_base")
    a = a * np.repeat(s, [4, 4, 16]) + b
    z = a[8:].reshape(4, 4)
    z = np.exp(z - z.max(axis=-1, keepdims=True))
    z = z / z.sum(axis=1, keepdims=True) + 1e-6
    z = z / (z.sum(axis=0) + 1e-6)
    for _ in range(19):
        z = z / (z.sum(axis=1, keepdims=True) + 1e-6)
        z = z / (z.sum(axis=0) + 1e-6)
    return sigmoid(a[:4]) + 1e-6, 2 * sigmoid(a[4:8]), z


h = np.tile(row("token_embd.weight", 0), (4, 1))
pre, post, z = mix(h, "attn")
x = rms(h[0]) * w("attn_norm")
q = (w("attn_q_b") @ (rms(w("attn_q_a") @ x) * w("attn_q_a_norm"))).reshape(64, 512)
kv = rms(w("attn_kv") @ x) * w("attn_kv_a_norm")
y = (sigmoid(q @ kv / np.sqrt(512) - w("attn_sinks"))[:, None] * kv).reshape(8, 4096)
o = np.einsum("ijk,ik->ij", w("attn_output_a").reshape(8, 1024, 4096), y)
h = post[:, None] * (w("attn_output_b") @ o.flatten()) + z.T @ h
_, post, z = mix(h, "ffn")
x = rms(pre @ h) * w("ffn_norm")
s = np.sqrt(np.logaddexp(w("ffn_gate_inp") @ x, 0))
ids = np.argsort(-(s + row("blk.0.exp_probs_b.bias")))[:6]
print("numpy first layer routes", ids, flush=True)


def exp(id=None):
    def proj(k):
        return row(
            "blk.0.ffn_" + k + ("_shexp.weight" if id is None else "_exps.weight"), id
        )

    gate = np.minimum(proj("gate") @ x, 10)
    return proj("down") @ (gate * sigmoid(gate) * np.clip(proj("up") @ x, -10, 10))


f = exp()
for i in ids:
    f += exp(i) * (1.5 * s[i] / s[ids].sum())
h = post[:, None] * f + z.T @ h
print("block0", np.linalg.norm(h))

buf = subprocess.check_output([args.binary, args.model, "--block0"])
actual = np.frombuffer(buf, dtype=np.float32).reshape(h.shape)
error = np.linalg.norm(actual - h) / np.linalg.norm(h)
print("block0 relative L2", error)
if not error < 0.05:
    raise ValueError("First block exceeded the packed-dot error tolerance")
