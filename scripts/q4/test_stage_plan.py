from pathlib import Path
import unittest
from unittest.mock import patch

from stage_plan import LIBS, audit, check_install, check_links

CUDA = Path("/toolkit/lib")
PEER = Path("/pair/OFF")
FLAG = r'-Wl,-rpath,"\$ORIGIN"'


def plan():
    lines = ["c++ -o bin/turing-serve " + FLAG]
    for lib in sorted(LIBS):
        flag = FLAG.replace('IN"', 'IN:/toolkit/lib"') if lib == "ggml-cuda" else FLAG
        lines.append(f"c++ -o bin/lib{lib}.so.0.13.1 {flag} /toolkit/stubs/libcuda.so")
    return lines


class StagePlan(unittest.TestCase):
    def test_all_outputs(self):
        lines = plan()
        self.assertEqual(len(check_links(lines, CUDA, PEER)), 8)
        for i in range(8):
            for bad in (lines[:i]+lines[i+1:], lines+[lines[i]],
                        lines[:i]+[lines[i].split(" -Wl")[0]]+lines[i+1:],
                        lines[:i]+[lines[i]+" "+FLAG]+lines[i+1:]):
                with self.assertRaises(ValueError):
                    check_links(bad, CUDA, PEER)

    def test_foreign_or_malformed(self):
        for suffix in (":", ":$ORIGIN", ":/pair/OFF/lib", ":/toolkit/stubs", ":/unknown"):
            lines = plan()
            lines[0] = lines[0][:-1]+suffix+'"'
            with self.assertRaises(ValueError):
                check_links(lines, CUDA, PEER)
        for extra in (" /pair/OFF/lib/old.a", " -Wl,-R,/tmp", " -Wl,--rpath=/tmp"):
            with self.assertRaises(ValueError):
                check_links([plan()[0]+extra]+plan()[1:], CUDA, PEER)

    def test_wrong_toolkit(self):
        for cuda in (Path("/toolkit/stubs"), PEER/"lib", Path("/other/lib")):
            lines = [x.replace("/toolkit/lib", str(cuda)) for x in plan()]
            with self.assertRaises(ValueError):
                check_links(lines, cuda if cuda.name == "stubs" or PEER in cuda.parents else CUDA, PEER)

    def test_shell_expansion(self):
        with self.assertRaises(ValueError):
            check_links([x.replace(r"\$", "$") for x in plan()], CUDA, PEER)

    def test_install_rules(self):
        cache = "CMAKE_SKIP_INSTALL_RULES:BOOL=ON"
        check_install(cache, "bin/turing-serve: linker", False)
        for args in ((cache, "install: phony", False), (cache, "ggml/install/local: phony", False),
                     (cache, "", True), ("", "", False), (cache.replace("ON", "OFF"), "", False)):
            with self.assertRaises(ValueError):
                check_install(*args)

    def test_mixed_arms(self):
        for second in (({}, ["a"]), ({"x": []}, ["b"])):
            with patch("stage_plan.inspect", side_effect=[({"x": []}, ["a"]), second]):
                with self.assertRaisesRegex(ValueError, "different paired"):
                    audit(Path("/src"), PEER, Path("/pair/ON"))
