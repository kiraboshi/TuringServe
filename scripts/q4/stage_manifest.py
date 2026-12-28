"""Static audit for two fresh Linux Ninja Release builds from one clean checkout.

python3 scripts/q4/stage_manifest.py SOURCE OFF_BUILD ON_BUILD > pair.json
Repeat with --verify pair.json against the same builds to detect replacement.
Requires Git, Ninja and GNU readelf. Never loads or runs a build product.
Hashes and timestamps detect drift, not provenance or actual runtime selection.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

TRACE = "GGML_CUDA_Q4_STAGE_TRACE"
MARKERS = (b"TURINGSERVE_Q4_STAGE_TRACE", b"q4-stage layer=", b"gap1=%d gap2=%d")
OBJECT = "ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/ggml-cuda.cu.o"
SERVER = "bin/turing-serve"
CHAIN = ("libggml.so.0", "libggml-cuda.so.0", "libggml-base.so.0")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tool(directory, *args):
    return subprocess.check_output(args, cwd=directory, text=True, env=dict(os.environ, LC_ALL="C"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def local(root, name):
    path = (root / name).resolve(strict=True)
    require(path.is_relative_to(root) and path.is_file() and path.stat().st_nlink == 1,
            f"external or shared artifact: {name}")
    return path


def check_cache(source, build, enabled):
    data = local(build, "CMakeCache.txt").read_text()
    for key, value in {"CMAKE_HOME_DIRECTORY": str(source), "CMAKE_CACHEFILE_DIR": str(build),
                       "CMAKE_BUILD_TYPE": "Release", "CMAKE_CUDA_ARCHITECTURES": "75",
                       "BUILD_SHARED_LIBS": "ON", "GGML_BACKEND_DL": "OFF",
                       "GGML_CUDA": "ON", TRACE: "ON" if enabled else "OFF"}.items():
        require(re.findall(rf"^{key}:[^=\n]+=(.*)$", data, re.M) == [value], key)
    return digest(data.encode())


def objects(source, build, enabled):
    plan = tool(build, "ninja", "-t", "commands", SERVER)
    deps = tool(build, "ninja", "-t", "deps")
    records = {part.split(": ", 1)[0]: part.splitlines() for part in deps.split("\n\n") if part}
    flags, hashes = {}, {}
    for line in plan.splitlines():
        if " -c " not in line:
            continue
        argv = shlex.split(line)
        name = argv[argv.index("-o")+1]
        require(name.endswith(".o") and name not in flags, "unexpected compile plan")
        cuda = "/ggml-cuda.dir/" in name
        switches = [arg for arg in argv if TRACE in arg]
        require(switches == (["-D"+TRACE] if enabled and cuda else []), "trace define")
        unit = Path(argv[argv.index("-c")+1])
        if name == OBJECT:
            require(unit == source/"ggml/src/ggml-cuda/ggml-cuda.cu"
                    and "compute_75,sm_75" in line, "CUDA source or architecture")
        flags[name] = [arg.replace(str(build), "@BUILD@") for arg in argv if arg not in switches]
        path = local(build, name)
        record = records.get(name, [])
        require(record and record[0].endswith("(VALID)") and len(record) > 1, f"stale object: {name}")
        stamp = path.stat().st_mtime_ns
        inputs = [build / item.strip() for item in record[1:]]
        require(unit in inputs, f"missing source dependency: {name}")
        require(all(p.stat().st_mtime_ns <= stamp for p in inputs), f"newer dependency: {name}")
        require((source/"ggml/src/ggml-q4-stage-trace.h" in inputs) == (enabled and name == OBJECT),
                "trace header dependency")
        hashes[name] = markers(path, enabled and name == OBJECT)
    require(OBJECT in flags and "server/CMakeFiles/turing-serve.dir/main.cpp.o" in flags,
            "incomplete server plan")
    return digest(json.dumps(flags, sort_keys=True).encode()), hashes


def markers(path, expected):
    data = path.read_bytes()
    require(all((marker in data) == expected for marker in MARKERS), f"trace markers: {path.name}")
    return digest(data)


def inspect(source, build, enabled):
    cache = check_cache(source, build, enabled)
    flags, hashes = objects(source, build, enabled)
    obj = local(build, OBJECT)
    files = {}
    paths = []
    for i, name in enumerate((SERVER, *("bin/"+x for x in CHAIN))):
        path = local(build, name)
        require(path.parent == build/"bin" and path not in paths, "mixed artifact paths")
        paths.append(path)
        dynamic = tool(build, "readelf", "-dW", str(path))
        needed = re.findall(r"\(NEEDED\).*?\[(.*?)\]", dynamic)
        soname = re.findall(r"\(SONAME\).*?\[(.*?)\]", dynamic)
        require(soname == ([CHAIN[i-1]] if i else []), f"SONAME: {name}")
        if i < len(CHAIN):
            require(needed.count(CHAIN[i]) == 1, f"missing dependency: {name}")
        for entry in re.findall(r"\((?:RUNPATH|RPATH)\).*?\[(.*?)\]", dynamic):
            for part in entry.split(":"):
                if part.rstrip("/").endswith("/bin") or part.startswith("$ORIGIN"):
                    require(part in ("$ORIGIN", str(build/"bin")), "foreign build search path")
        files[name] = dict(file=path.name, needed=needed, sha256=markers(path, enabled and i == 2))
    server, registry, backend, base = paths
    require(server.stat().st_mtime_ns >= registry.stat().st_mtime_ns >= backend.stat().st_mtime_ns
            >= max(base.stat().st_mtime_ns, obj.stat().st_mtime_ns), "stale link")
    require(server.stat().st_mtime_ns >= max((build/n).stat().st_mtime_ns for n in hashes),
            "server predates object")
    return dict(trace=enabled, cache_sha256=cache, flags_sha256=flags, objects=hashes, files=files)


def audit(source, off, on):
    require(off != on and off not in on.parents and on not in off.parents, "overlapping builds")
    require(not tool(source, "git", "status", "--porcelain"), "dirty checkout")
    revision = tool(source, "git", "rev-parse", "HEAD").strip()
    a, b = inspect(source, off, False), inspect(source, on, True)
    require(a["flags_sha256"] == b["flags_sha256"], "mixed compiler flags")
    for name in a["files"]:
        require(a["files"][name]["needed"] == b["files"][name]["needed"]
                and a["files"][name]["file"] == b["files"][name]["file"], "mixed library set")
    return dict(schema=1, revision=revision, off=a, on=b)


def verify(result, path):
    require(json.loads(path.read_text()) == result, "manifest mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "off", "on"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    try:
        result = audit(*(p.resolve(strict=True) for p in (args.source, args.off, args.on)))
        if args.verify:
            verify(result, args.verify)
        print(json.dumps(result, sort_keys=True, indent=2))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
