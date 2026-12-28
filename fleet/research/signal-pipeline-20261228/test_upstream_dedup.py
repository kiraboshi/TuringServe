import json
import os
import tempfile
import unittest
from pathlib import Path

from upstream_dedup import (
    Candidate,
    extract_refs,
    check_candidate,
    load_index,
    load_triage,
    parse_candidate,
)


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


class CandidateParsing(unittest.TestCase):
    def test_repo_number(self):
        self.assertEqual(
            parse_candidate("ggml-org/llama.cpp#34310"),
            Candidate("ggml-org/llama.cpp", 34310, "pull"),
        )

    def test_github_pull_url(self):
        self.assertEqual(
            parse_candidate("https://github.com/ggml-org/llama.cpp/pull/34310"),
            Candidate("ggml-org/llama.cpp", 34310, "pull"),
        )

    def test_github_issue_url(self):
        self.assertEqual(
            parse_candidate("https://github.com/ggml-org/llama.cpp/issues/34310"),
            Candidate("ggml-org/llama.cpp", 34310, "issue"),
        )

    def test_explicit_keys(self):
        self.assertEqual(
            parse_candidate("pr:ggml-org/llama.cpp#34310"),
            Candidate("ggml-org/llama.cpp", 34310, "pull"),
        )
        self.assertEqual(
            parse_candidate("issue:ggml-org/llama.cpp#34310"),
            Candidate("ggml-org/llama.cpp", 34310, "issue"),
        )

    def test_bare_number_with_repo(self):
        self.assertEqual(
            parse_candidate("34310", repo="ggml-org/llama.cpp"),
            Candidate("ggml-org/llama.cpp", 34310, "pull"),
        )
        self.assertEqual(
            parse_candidate("#34310", repo="ggml-org/llama.cpp", kind="issue"),
            Candidate("ggml-org/llama.cpp", 34310, "issue"),
        )

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            parse_candidate("34310")
        with self.assertRaises(ValueError):
            parse_candidate("ggml-org/llama.cpp#0")
        with self.assertRaises(ValueError):
            parse_candidate(
                "https://github.com/ggml-org/llama.cpp/pull/34310", kind="issue"
            )
        with self.assertRaises(ValueError):
            parse_candidate("not a reference")


class TriageMatching(unittest.TestCase):
    def test_reference_boundaries(self):
        base = "https://github.com/ggml-org/llama.cpp/pull/34310"
        for bad in (base.replace("github", "notgithub"), base + "abc", base + "-other",
                    "other/ggml-org/llama.cpp#34310", "https://example.org/" + base):
            with self.subTest(bad=bad):
                self.assertEqual(extract_refs(bad, "triage", "test"), [])
        for good in ("[PR](" + base + ")", base + "/files", base + "#discussion", base + ".",
                     "pr:ggml-org/llama.cpp#34310", "ggml-org/llama.cpp#34310"):
            with self.subTest(good=good):
                ref, = extract_refs(good, "triage", "test")
                self.assertEqual((ref.repo, ref.kind, ref.number), ("ggml-org/llama.cpp", "pull", 34310))

    def test_ambiguous_destinations(self):
        base = "https://github.com/ggml-org/llama.cpp/pull/34310"
        for url in (base + "/../34311", base + "/files/../../34311", base + "/%2e%2e/34311",
                    base + ";suffix", base + ",suffix", "https://example.org/search?q=" + base,
                    "https://example.org/?ref=ggml-org/llama.cpp#34310"):
            with self.subTest(url=url):
                self.assertEqual(extract_refs(f"[entry]({url})", "triage", "test"), [])
        for suffix in ("/", "/files#diff-a", "/commits/abcdef1234", "?w=1", ", see above", "; next"):
            with self.subTest(suffix=suffix):
                ref, = extract_refs(base + suffix, "triage", "test")
                self.assertEqual(ref.number, 34310)

    def test_detects_three_published_examples(self):
        text = "\n".join(
            [
                "[llama.cpp PR 34310](https://github.com/ggml-org/llama.cpp/pull/34310)",
                "- **Watch [#36126](https://github.com/ggml-org/llama.cpp/pull/36126) at 57649fa for fusion tests.**",
                "[PR 36050](https://github.com/ggml-org/llama.cpp/pull/36050)",
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            triage = _write(Path(tmp) / "triage.md", text)
            for number, expected_line in ((34310, 1), (36126, 2), (36050, 3)):
                result = check_candidate(
                    parse_candidate(f"ggml-org/llama.cpp#{number}"),
                    triage_paths=[triage],
                )
                self.assertTrue(result["covered"], number)
                self.assertEqual(result["covered_by"], ["triage"])
                self.assertEqual(len(result["triage_hits"]), 1)
                self.assertEqual(result["triage_hits"][0]["line"], expected_line)

    def test_ignores_unrelated_same_number_references(self):
        text = "\n".join(
            [
                "https://github.com/ggml-org/llama.cpp/issues/34310",
                "https://github.com/other/repo/pull/34310",
                "https://github.com/ggml-org/llama.cpp/pull/343100",
                "Unrelated issue #34310 in another tracker.",
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            triage = _write(Path(tmp) / "triage.md", text)

            pull = check_candidate(
                parse_candidate("ggml-org/llama.cpp#34310"),
                triage_paths=[triage],
            )
            self.assertFalse(pull["covered"])

            issue = check_candidate(
                parse_candidate("ggml-org/llama.cpp#34310", kind="issue"),
                triage_paths=[triage],
            )
            self.assertTrue(issue["covered"])
            self.assertEqual(issue["triage_hits"][0]["kind"], "issue")

            other_repo = check_candidate(
                parse_candidate("other/repo#34310"),
                triage_paths=[triage],
            )
            self.assertTrue(other_repo["covered"])

            longer = check_candidate(
                parse_candidate("ggml-org/llama.cpp#343100"),
                triage_paths=[triage],
            )
            self.assertTrue(longer["covered"])

    def test_bare_number_in_prose_is_not_a_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            triage = _write(
                Path(tmp) / "triage.md",
                "Unrelated issue #34310 in another tracker.\n",
            )
            result = check_candidate(
                parse_candidate("ggml-org/llama.cpp#34310"),
                triage_paths=[triage],
            )
            self.assertFalse(result["covered"])


class IndexMatching(unittest.TestCase):
    def test_state_json_index(self):
        data = {
            "seen_keys": [
                "pr:ggml-org/llama.cpp#34719",
                "pr:other/repo#34310",
                "issue:ggml-org/llama.cpp#34310",
                "code:some/repo",
                "commit:some/repo@abc123",
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            index = _write(Path(tmp) / "state.json", json.dumps(data))

            known = check_candidate(
                parse_candidate("ggml-org/llama.cpp#34719"),
                index_paths=[index],
            )
            self.assertTrue(known["covered"])
            self.assertEqual(known["index_hits"][0]["key"], "pr:ggml-org/llama.cpp#34719")

            not_in_llama = check_candidate(
                parse_candidate("ggml-org/llama.cpp#34310"),
                index_paths=[index],
            )
            self.assertFalse(not_in_llama["covered"])

            issue = check_candidate(
                parse_candidate("ggml-org/llama.cpp#34310", kind="issue"),
                index_paths=[index],
            )
            self.assertTrue(issue["covered"])

            other_repo = check_candidate(
                parse_candidate("other/repo#34310"),
                index_paths=[index],
            )
            self.assertTrue(other_repo["covered"])

    def test_markdown_index(self):
        text = "\n".join(
            [
                "- Evaluated `ggml-org/llama.cpp#34719` (fused gate/up MMQ).",
                "https://github.com/ggml-org/llama.cpp/pull/35995",
                "https://github.com/ggml-org/llama.cpp/issues/34310",
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            index = _write(Path(tmp) / "IDEA-INDEX.md", text)

            known = check_candidate(
                parse_candidate("ggml-org/llama.cpp#34719"),
                index_paths=[index],
            )
            self.assertTrue(known["covered"])

            linked = check_candidate(
                parse_candidate("ggml-org/llama.cpp#35995"),
                index_paths=[index],
            )
            self.assertTrue(linked["covered"])

            issue = check_candidate(
                parse_candidate("ggml-org/llama.cpp#34310", kind="issue"),
                index_paths=[index],
            )
            self.assertTrue(issue["covered"])

            pull = check_candidate(
                parse_candidate("ggml-org/llama.cpp#34310"),
                index_paths=[index],
            )
            self.assertFalse(pull["covered"])


class ActualWorkspaceIndex(unittest.TestCase):
    def setUp(self):
        self.research = Path(os.environ.get("RESEARCH_INDEX_DIR", Path(__file__).resolve().parents[1]))

    def test_state_index_has_34719(self):
        state = self.research / "state.json"
        if not state.exists():
            self.skipTest("fleet/research/state.json not present")
        result = check_candidate(
            parse_candidate("ggml-org/llama.cpp#34719"),
            index_paths=[state],
        )
        self.assertTrue(result["covered"])
        self.assertEqual(result["index_hits"][0]["key"], "pr:ggml-org/llama.cpp#34719")

    def test_idea_index_has_34719(self):
        idea = self.research / "IDEA-INDEX.md"
        if not idea.exists():
            self.skipTest("fleet/research/IDEA-INDEX.md not present")
        result = check_candidate(
            parse_candidate("ggml-org/llama.cpp#34719"),
            index_paths=[idea],
        )
        self.assertTrue(result["covered"])

    def test_published_triage_if_configured(self):
        raw = os.environ.get("UPSTREAM_TRIAGE_PATH", Path(__file__).resolve().parents[2] / "tools/signal-crawler/ops/upstream-triage-20261228.md")
        if not raw:
            self.skipTest("UPSTREAM_TRIAGE_PATH not set")
        triage = Path(raw)
        if not triage.exists():
            self.skipTest(f"UPSTREAM_TRIAGE_PATH not found: {triage}")
        for number in (34310, 36126, 36050):
            result = check_candidate(
                parse_candidate(f"ggml-org/llama.cpp#{number}"),
                triage_paths=[triage],
            )
            self.assertTrue(result["covered"], number)
            self.assertEqual(result["covered_by"], ["triage"])


if __name__ == "__main__":
    unittest.main()
