"""Synthetic files and tool responses only. No build products run."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from stage_manifest import audit, verify, CHAIN, MARKERS, OBJECT, SERVER, TRACE

MAIN = "server/CMakeFiles/turing-serve.dir/main.cpp.o"


class Manifest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name).resolve()
        self.off, self.on = self.source/"off", self.source/"on"
        self.header = self.source/"ggml/src/ggml-q4-stage-trace.h"
        self.header.parent.mkdir(parents=True)
        self.header.touch()
        self.cu = self.source/"ggml/src/ggml-cuda/ggml-cuda.cu"
        self.cu.parent.mkdir()
        self.cu.touch()
        self.replies = {}
        self.replies[self.source, "git", "status", "--porcelain"] = ""
        self.replies[self.source, "git", "rev-parse", "HEAD"] = "a"*40
        for build in (self.off, self.on):
            enabled = build == self.on
            (build/"bin").mkdir(parents=True)
            opts = dict(CMAKE_HOME_DIRECTORY=self.source, CMAKE_CACHEFILE_DIR=build,
                        CMAKE_BUILD_TYPE="Release", CMAKE_CUDA_ARCHITECTURES=75,
                        BUILD_SHARED_LIBS="ON", GGML_BACKEND_DL="OFF", GGML_CUDA="ON",
                        GGML_CUDA_Q4_STAGE_TRACE="ON" if enabled else "OFF")
            (build/"CMakeCache.txt").write_text("".join(f"{k}:STRING={v}\n" for k,v in opts.items()))
            define = "-D"+TRACE if enabled else ""
            self.replies[build, "ninja", "-t", "commands", SERVER] = (
                f"nvcc compute_75,sm_75 {define} -c {self.cu} -o {OBJECT}\n"
                f"c++ -c {self.cu} -o {MAIN}\n")
            header = f"    {self.header}\n" if enabled else ""
            self.replies[build, "ninja", "-t", "deps"] = (
                f"{OBJECT}: #deps (VALID)\n    {self.cu}\n{header}\n"
                f"{MAIN}: #deps (VALID)\n    {self.cu}\n")
            for name in (OBJECT, MAIN, *("bin/"+x for x in reversed(CHAIN)), SERVER):
                p = build/name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b" ".join(MARKERS) if enabled and name in (OBJECT, "bin/"+CHAIN[1]) else b"x")
                if name.startswith("bin/"):
                    i = 0 if name == SERVER else CHAIN.index(p.name)+1
                    self.replies[build, "readelf", "-dW", str(p)] = (
                        (f"(SONAME) [{p.name}]\n" if i else "") +
                        (f"(NEEDED) [{CHAIN[i]}]\n" if i < 3 else "") +
                        f"(RUNPATH) [{build}/bin]\n")
        mock = patch("stage_manifest.tool", side_effect=lambda *a: self.replies[a])
        mock.start()
        self.addCleanup(mock.stop)

    def check(self):
        return audit(self.source, self.off, self.on)

    def test_pair_and_drift(self):
        first = self.check()
        saved = self.source/"pair.json"
        saved.write_text(json.dumps(first))
        verify(self.check(), saved)
        self.assertEqual(first["off"]["files"][SERVER]["sha256"], first["on"]["files"][SERVER]["sha256"])
        (self.on/SERVER).write_bytes(b"replacement")
        with self.assertRaisesRegex(ValueError, "manifest mismatch"):
            verify(self.check(), saved)

    def test_leaked_marker(self):
        (self.off/SERVER).write_bytes(MARKERS[0])
        with self.assertRaisesRegex(ValueError, "markers"):
            self.check()

    def test_partial_backend(self):
        (self.on/"bin"/CHAIN[1]).write_bytes(b" ".join(MARKERS[:2]))
        with self.assertRaisesRegex(ValueError, "markers"):
            self.check()

    def test_stale_dependencies(self):
        key = self.on, "ninja", "-t", "deps"
        self.replies[key] = self.replies[key].replace("VALID", "STALE")
        with self.assertRaisesRegex(ValueError, "stale object"):
            self.check()

    def test_newer_header(self):
        future = (self.on/OBJECT).stat().st_mtime_ns + 10**10
        os.utime(self.header, ns=(future, future))
        with self.assertRaisesRegex(ValueError, "newer dependency"):
            self.check()

    def test_stale_link(self):
        os.utime(self.on/SERVER, (1, 1))
        with self.assertRaisesRegex(ValueError, "stale link"):
            self.check()

    def test_mixed_flags(self):
        key = self.on, "ninja", "-t", "commands", SERVER
        self.replies[key] = self.replies[key].replace("nvcc ", "nvcc -O0 ")
        with self.assertRaisesRegex(ValueError, "mixed compiler"):
            self.check()

    def test_missing_define(self):
        key = self.on, "ninja", "-t", "commands", SERVER
        self.replies[key] = self.replies[key].replace("-D"+TRACE, "")
        with self.assertRaisesRegex(ValueError, "trace define"):
            self.check()

    def test_broken_chain(self):
        for name in (SERVER, "bin/"+CHAIN[0], "bin/"+CHAIN[1]):
            key = self.on, "readelf", "-dW", str(self.on/name)
            with self.subTest(name=name), patch.dict(self.replies, {key: self.replies[key].replace("NEEDED","OTHER")}):
                with self.assertRaisesRegex(ValueError, "missing dependency"):
                    self.check()

    def test_foreign_runpath(self):
        key = self.on, "readelf", "-dW", str(self.on/SERVER)
        self.replies[key] = self.replies[key].replace(str(self.on), str(self.off))
        with self.assertRaisesRegex(ValueError, "foreign"):
            self.check()

    def test_cross_build_symlink(self):
        p = self.on/"bin"/CHAIN[0]
        p.unlink()
        p.symlink_to(self.off/"bin"/CHAIN[0])
        with self.assertRaisesRegex(ValueError, "external"):
            self.check()

    def test_same_build(self):
        with self.assertRaisesRegex(ValueError, "overlapping"):
            audit(self.source, self.off, self.off)

    def test_foreign_paths(self):
        alias = self.source/"alias"
        alias.symlink_to(self.off)
        key = self.on, "readelf", "-dW", str(self.on/SERVER)
        for part in (f"{self.off}/lib:", f"{self.off}/odd/subdirectory",
                     "$ORIGIN/../../off/lib", "${ORIGIN}/../../off/lib64", f"{alias}/other"):
            for tag in ("RPATH", "RUNPATH"):
                with self.subTest(part=part, tag=tag), patch.dict(
                        self.replies, {key: self.replies[key] + f"({tag}) [{part}]\n"}):
                    with self.assertRaisesRegex(ValueError, "foreign"):
                        self.check()

    def test_empty_and_toolkit(self):
        cuda = self.source/"cuda/lib"
        cuda.mkdir(parents=True)
        (cuda/"libcudart.so").touch()
        with (self.on/"CMakeCache.txt").open("a") as f:
            f.write(f"CUDA_CUDART:FILEPATH={cuda}/libcudart.so\n")
        key = self.on, "readelf", "-dW", str(self.on/SERVER)
        self.replies[key] = self.replies[key].replace(f"{self.on}/bin", f":$ORIGIN::{cuda}:")
        result = self.check()["on"]
        self.assertEqual([x["kind"] for x in result["files"][SERVER]["search_paths"]],
                         ["empty", "local", "empty", "toolkit", "empty"])
        self.assertEqual(len(result["warnings"]), 3)
        self.assertIn("RUNPATH[4] empty", result["warnings"][-1])

    def test_unknown_external(self):
        key = self.on, "readelf", "-dW", str(self.on/SERVER)
        self.replies[key] += "(RPATH) [/unverified/cuda/lib]\n"
        with self.assertRaisesRegex(ValueError, "unrecognized external"):
            self.check()

    def test_other_cuda_object_newer_than_backend(self):
        other = OBJECT.replace("ggml-cuda.cu.o", "acc.cu.o")
        for build in (self.off, self.on):
            key = build, "ninja", "-t", "commands", SERVER
            self.replies[key] += self.replies[key].splitlines()[0].replace(OBJECT, other) + "\n"
            self.replies[build, "ninja", "-t", "deps"] += f"\n{other}: #deps (VALID)\n    {self.cu}\n"
            (build/other).write_bytes(b"acc")
            stamp = (build/OBJECT).stat().st_mtime_ns
            os.utime(build/other, ns=(stamp, stamp))
        self.check()
        stamp = (self.on/SERVER).stat().st_mtime_ns + 10**10
        for path in (self.on/other, self.on/SERVER):
            os.utime(path, ns=(stamp, stamp))
        with self.assertRaisesRegex(ValueError, "backend predates"):
            self.check()
