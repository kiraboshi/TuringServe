"""Fetch optional v0.3.0 LocalMaxxer assets. No remote code is executed."""

import os
import subprocess

from fetch import DEST, checksum

ASSETS = {
    "standins": (
        708771840,
        "e6bbd2464a29f26971c7a973a436104425282833c0231edeb4e0a3dbde5f05ce",
    ),
    "drafter": (
        2139521024,
        "c004f05a7b42c60f64a940122ba08bc460556b40178c2e9c3d5a02f814d5e167",
    ),
}


def verify(name, download=False):
    size, digest = ASSETS[name]
    folder = DEST.parent / "aux"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (name + ".bin")
    src = path if path.exists() else path.with_suffix(".part")
    if download and src != path and (not src.exists() or src.stat().st_size < size):
        url = f"https://github.com/LocalMaxxer/LocalMaxxer/releases/download/v0.3.0/deepseek-v4.1-flash-{name}.bin"
        subprocess.run(
            [
                "curl",
                "--proto",
                "=https",
                "-fsSL",
                "--retry",
                "4",
                "-C",
                "-",
                "--max-filesize",
                str(size),
                "-o",
                src,
                url,
            ],
            check=True,
        )
    if src.stat().st_size != size or checksum(src) != digest:
        raise ValueError(f"Invalid {name} asset")
    if src != path:
        os.replace(src, path)
    print("Verified", name, flush=True)


if __name__ == "__main__":
    for name in ASSETS:
        verify(name, True)
