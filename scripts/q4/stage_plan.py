"""Read-only preflight for the Linux Ninja pair in prefill-handoff.md.

Run after both configurations and before building. Only Ninja query tools run.
The planned path arguments do not prove the emitted ELF tags or loader selection.
"""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess

from stage_manifest import SERVER, TRACE, check_cache, local, require, tool

LIBS = {"ggml-base", "ggml-cpu", "ggml-cuda", "ggml", "llama", "llama-common", "mtmd"}
OUTPUTS = LIBS | {"turing-serve"}


def check_install(cache, targets, scripts):
    require(re.findall(r"^CMAKE_SKIP_INSTALL_RULES:[^=\n]+=(.*)$", cache, re.M) == ["ON"],
            "installation rules must be disabled")
    require(not re.search(r"^(?:[^:\n]+/)?install(?:/[^:\n]+)?:", targets, re.M)
            and not scripts, "install target or script present")


def check_links(lines, cuda, peer):
    paths = {}
    seen = set()
    require("stubs" not in cuda.parts and not cuda.is_relative_to(peer)
            and not any(c in str(cuda) for c in ":;,$"), "stub or peer toolkit")
    for line in lines:
        if " -o bin/" not in line:
            continue
        argv = shlex.split(line)
        require(argv.count("-o") == 1, "ambiguous output")
        name = argv[argv.index("-o")+1]
        match = re.fullmatch(r"bin/lib([\w-]+)\.so(?:\.\d+)*", name)
        key = match[1] if match else ("turing-serve" if name == SERVER else None)
        require(key in OUTPUTS and key not in seen, f"unexpected or duplicate output: {name}")
        require(not re.search(re.escape(str(peer)) + r"(?=/|[,:\s]|$)", line),
                f"peer build input: {name}")
        # Accept the exact CMake shell quoting. An unescaped $ORIGIN would expand.
        flags = [arg for arg in argv if "rpath" in arg.lower() or arg.startswith("-Wl,-R")]
        expected = "$ORIGIN" + (":"+str(cuda) if key == "ggml-cuda" else "")
        quoted = '-Wl,-rpath,"\\' + expected + '"'
        require(len(flags) == 1 and quoted in line.split()
                and flags[0] == "-Wl,-rpath,\\" + expected, f"missing, duplicate or unsafe RPATH: {name}")
        seen.add(key)
        paths[name] = expected.split(":")
    require(seen == OUTPUTS, "incomplete output set")
    return paths


def inspect(source, build, peer, enabled):
    _, toolkit = check_cache(source, build, enabled)
    cache = local(build, "CMakeCache.txt").read_text()
    targets = tool(build, "ninja", "-t", "targets", "all")
    check_install(cache, targets, any(build.rglob("cmake_install.cmake")))
    runtime = re.findall(r"^CUDA_CUDART:FILEPATH=(.+)$", cache, re.M)
    require(len(runtime) == 1, "missing or duplicate CUDA_CUDART")
    library = Path(runtime[0])
    cuda = library.parent
    require(library.is_absolute() and library.is_file() and cuda.resolve() in toolkit
            and not library.resolve().is_relative_to(peer) and "stubs" not in library.resolve().parts,
            "unverified CUDA runtime")
    lines = tool(build, "ninja", "-t", "commands", SERVER).splitlines()
    paths = check_links(lines, cuda, peer)
    commands = []
    for line in lines:
        if " -c " in line:
            args = shlex.split(line)
            cuda_unit = "/ggml-cuda.dir/" in line
            switches = [a for a in args if TRACE in a]
            require(switches == (["-D"+TRACE] if enabled and cuda_unit else []), "trace define")
            commands.append([a.replace(str(build), "@BUILD@") for a in args if a not in switches])
    require(any("ggml-cuda.cu.o" in a for row in commands for a in row), "missing CUDA plan")
    return paths, sorted(commands)


def audit(source, off, on):
    require(off != on and off not in on.parents and on not in off.parents, "overlapping builds")
    paths, commands = inspect(source, off, on, False)
    other, flags = inspect(source, on, off, True)
    require(paths == other and commands == flags, "different paired plans")
    return dict(arms=2, compile_commands_per_arm=len(commands), paths_per_arm=paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "off", "on"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(audit(*(p.resolve(strict=True) for p in (args.source, args.off, args.on)))))
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
