"""Fit bounded-memory affine ridge models from opt-in Qwen4 CPU traces."""
import argparse
import csv
from pathlib import Path
import struct
import numpy as np

D = 2048
RECORD = np.dtype([('ids', '<i4', 8), ('x', '<f4', D), ('y', '<f4', (8, D))])


def fit(x, y, ranks):
    # Dual ridge with a PCA output subspace. Solve in sample space.
    mx, my = x.mean(0), y.mean(0)
    x, y = x - mx, y - my
    gram = x @ x.T
    ridge = max(1e-6, np.trace(gram) / len(x) * 0.15)
    gram.flat[::len(x) + 1] += ridge
    values, vectors = np.linalg.eigh(y @ y.T)
    basis = (vectors[:, ::-1][:, :max(ranks)].T @ y)
    basis /= np.sqrt(np.maximum(values[::-1][:len(basis)], 1e-9))[:, None]
    projection = np.linalg.solve(gram, y @ basis.T).T @ x
    for rank in ranks:
        v, u = projection[:rank], basis[:rank]
        yield rank, my - (v @ mx) @ u, v, u


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--skip', type=int, required=True, help='discard warmup records per layer')
    p.add_argument('--train', type=int, required=True, help='length of training partition after warmup')
    p.add_argument('--max-samples', type=int, default=128)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'errors.csv').open('w') as stats:
        writer = csv.writer(stats)
        writer.writerow(['layer', 'expert', 'rank', 'train', 'validation', 'relative_rmse'])
        for path in sorted(args.trace.glob('layer-*.bin')):
            with path.open('rb') as f:
                assert f.read(8) == b'Q4TRACE1'
                key = f.read(32)
            il, width, experts, *rest = struct.unpack('<6IQ', key)
            assert (width, experts) == (D, 256)
            assert (path.stat().st_size - 40) % RECORD.itemsize == 0
            rows = np.memmap(path, RECORD, 'r', offset=40)[args.skip:]
            assert 0 < args.train < len(rows)
            files = {}
            for rank in (4, 8, 16):
                folder = args.out / str(rank)
                folder.mkdir(exist_ok=True)
                f = (folder / path.name).open('wb')
                f.write(b'Q4RIDGE1' + key + struct.pack('<I', rank))
                files[rank] = f
            for expert in range(256):
                t, s = np.where(rows['ids'] == expert)
                train = np.where(t < args.train)[0]
                check = np.where(t >= args.train)[0][:64]
                if len(train) < 16 or len(check) < 4:
                    continue
                train = train[np.linspace(0, len(train)-1, min(len(train), args.max_samples), dtype=int)]
                x, y = rows['x'][t[train]], rows['y'][t[train], s[train]]
                xt, yt = rows['x'][t[check]], rows['y'][t[check], s[check]]
                for rank, b, v, u in fit(x, y, files):
                    if len(train) < 4 * rank:
                        continue
                    error = np.linalg.norm(b + (xt @ v.T) @ u - yt) / max(np.linalg.norm(yt), 1e-12)
                    writer.writerow([il, expert, rank, len(train), len(check), float(error)])
                    if not np.isfinite(error) or error >= 1.0:
                        continue
                    f = files[rank]
                    f.write(struct.pack('<IIIf', expert, len(train), len(check), error))
                    for part in [b, v, u]:
                        f.write(part.astype('<f4').tobytes())
            for f in files.values():
                f.close()
            print('layer', il, 'records', len(rows), flush=True)


if __name__ == '__main__':
    main()
