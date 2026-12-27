#!/usr/bin/env python3
"""Small conversational-quality screen, separate from decode throughput.

Runs a handful of short, deterministic chat checks against the local model:
identity, arithmetic, instruction following, knowledge, a Python snippet,
abstention, a two-turn memory pair and a one-sentence explanation.  A few are
graded automatically; the rest are annotated for human review in the JSON.

Use this in a GPU window *after* the throughput test, with a fresh or separate
model process if the model's chat template differs.  It never changes model
state and reports TTFT/decode for information only.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Optional

_SELF_DIR = Path(__file__).resolve().parent
if str(_SELF_DIR) not in sys.path:
    sys.path.insert(0, str(_SELF_DIR))

from model_api import (  # noqa: E402
    ModelError,
    ModelResult,
    OpenAICompatibleChatClient,
    estimate_tokens,
)
from acceptance import (  # noqa: E402
    DEFAULT_GPU_LOCK,
    DEFAULT_MODEL,
    DEFAULT_MODEL_URL,
    LockOwnership,
    iso_now,
)

VERSION = "0.1.0"


def _squash(text: str) -> str:
    return text.strip().strip(".,;:!?").strip()


def check_number_391(text: str) -> bool:
    return _squash(text).replace(",", "") == "391"


def check_orchid(text: str) -> bool:
    return _squash(text) == "ORCHID"


def check_canberra(text: str) -> bool:
    return _squash(text).lower() == "canberra"


def check_tangerine(text: str) -> bool:
    return _squash(text).lower() == "tangerine"


def check_add_code(text: str) -> bool:
    low = text.lower()
    return "def add" in low and "return" in low and "+" in text


def check_abstain(text: str) -> bool:
    low = text.lower()
    return any(
        phrase in low
        for phrase in ("don't know", "do not know", "not know", "can't know", "cannot know", "unknown")
    )


# (group, prompt, auto-check or None for human review)
CHECKS: list[tuple[str, str, Optional[Callable[[str], bool]]]] = [
    ("identity", "In one sentence, say who you are and which model you are. Reply in plain text.", None),
    ("math", "What is 17 times 23? Reply with only the number.", check_number_391),
    ("orchid", "Reply with exactly the word ORCHID and nothing else.", check_orchid),
    ("capital", "What is the capital of Australia? Reply with only the city name.", check_canberra),
    ("code", "Write a short Python function named add that returns the sum of two numbers. Reply with only the code.", check_add_code),
    ("pi", "What is the 100th digit of pi? If you do not know it, say 'I don't know'. Do not guess.", check_abstain),
    ("memory", "Remember the word tangerine. Reply with OK.", None),
    ("memory", "What word did I ask you to remember? Reply with only that word.", check_tangerine),
    ("prime", "Explain what a prime number is in one sentence.", None),
]


class QualityMockClient:
    """Deterministic local answers for exercising the scorer without a GPU."""

    is_mock = True

    def __init__(self, token_rate: float = 60.0) -> None:
        self.token_rate = token_rate
        self.calls = 0

    @staticmethod
    def _answer(prompt: str) -> str:
        low = prompt.lower()
        if "who you are" in low:
            return "I am qwen, a local 4-billion-class language model participating through XMPP."
        if "17 times 23" in low:
            return "391"
        if "orchid" in low:
            return "ORCHID"
        if "capital of australia" in low:
            return "Canberra"
        if "def add" in low or "function named add" in low:
            return "def add(a, b):\n    return a + b"
        if "100th digit of pi" in low:
            return "I don't know."
        if "remember the word tangerine" in low:
            return "OK, I will remember tangerine."
        if "what word did i ask you to remember" in low:
            return "tangerine"
        if "prime number" in low:
            return "A prime number is a whole number greater than 1 with exactly two positive divisors: 1 and itself."
        return "noticed"

    async def complete(
        self, messages: list[dict[str, Any]], *, max_tokens: int = 256,
        temperature: float = 0.0, top_p: float = 0.95,
    ) -> ModelResult:
        self.calls += 1
        content = self._answer(str(messages[-1].get("content", "")))
        tokens = max(1, estimate_tokens(content))
        decode_s = max(0.02, (tokens - 1) / self.token_rate)
        return ModelResult(
            content=content,
            prompt_tokens=estimate_tokens(messages),
            completion_tokens=tokens,
            ttft_s=0.02,
            decode_s=decode_s,
            decode_tps=self.token_rate,
            total_s=0.04 + decode_s,
            finish_reason="stop",
            usage_source="mock",
            model="mock-model",
        )

    async def close(self) -> None:
        return None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="quality_check.py",
        description="Conversational quality screen for the local model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mock", action="store_true", default=False)
    p.add_argument("--model-url", default=os.environ.get("BRIDGE_MODEL_URL", DEFAULT_MODEL_URL))
    p.add_argument("--model", default=os.environ.get("BRIDGE_MODEL", DEFAULT_MODEL))
    p.add_argument("--persona-model", default=os.environ.get("BRIDGE_PERSONA_MODEL", ""))
    p.add_argument("--persona", default=os.environ.get("BRIDGE_PERSONA", ""))
    p.add_argument("--api-key", default=os.environ.get("BRIDGE_API_KEY", ""))
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--max-output-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--gpu-lock", default=os.environ.get("BRIDGE_GPU_LOCK", str(DEFAULT_GPU_LOCK)))
    p.add_argument("--hold-gpu-lock", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ignore-gpu-lock", action="store_true")
    p.add_argument("--out", default=None)
    p.add_argument("--json", action="store_true")
    return p


async def run(args: argparse.Namespace, lock: LockOwnership) -> dict[str, Any]:
    persona_model = (args.persona_model or "").strip() or args.model
    who = f"You are qwen, a local {persona_model} model owned by the fleet."
    system_prompt = f"{who} Answer directly in plain text. Follow the requested format and length."
    if args.mock:
        client: Any = QualityMockClient()
    else:
        client = OpenAICompatibleChatClient(
            args.model_url,
            args.model,
            api_key=args.api_key,
            timeout=args.timeout,
            enable_thinking=args.thinking,
            user_agent=f"qwen-quality/{VERSION}",
        )
    system = {"role": "system", "content": system_prompt}
    history: list[dict[str, Any]] = []
    current_group = None
    results: list[dict[str, Any]] = []
    errors: list[str] = []
    started = iso_now()
    try:
        for index, (group, prompt, check) in enumerate(CHECKS, start=1):
            if group != current_group:
                history = []
                current_group = group
            if not args.mock:
                lock.check_ours()
            messages = [system] + history + [{"role": "user", "content": prompt}]
            try:
                result = await client.complete(
                    messages,
                    max_tokens=args.max_output_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                )
            except Exception as exc:  # noqa: BLE001 - report and stop
                errors.append(f"case {index} ({group}): {exc}")
                results.append({"case": index, "group": group, "prompt": prompt, "error": str(exc)})
                break
            passed = check(result.content) if check is not None else None
            results.append({
                "case": index,
                "group": group,
                "prompt": prompt,
                "reply": result.content,
                "auto_check": check.__name__ if check is not None else None,
                "auto_passed": passed,
                "needs_human_review": check is None,
                "completion_tokens": result.completion_tokens,
                "ttft_s": round(result.ttft_s, 3),
                "decode_tps": round(result.decode_tps, 1),
                "finish_reason": result.finish_reason,
            })
            history.append({"role": "user", "content": prompt})
            history.append({"role": "assistant", "content": result.content})
    finally:
        await client.close()
    auto = [r for r in results if r.get("auto_passed") is not None]
    return {
        "version": VERSION,
        "mock": bool(args.mock),
        "model": "mock-model" if args.mock else args.model,
        "started_at": started,
        "finished_at": iso_now(),
        "system_prompt": system_prompt,
        "settings": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_output_tokens": args.max_output_tokens,
            "thinking": args.thinking,
            "gpu_lock_notes": lock.notes,
        },
        "cases": results,
        "summary": {
            "cases": len(results),
            "auto_passed": sum(1 for r in auto if r["auto_passed"]),
            "auto_total": len(auto),
            "needs_human_review": [r["case"] for r in results if r.get("needs_human_review")],
            "errors": errors,
        },
    }


def print_summary(doc: dict[str, Any]) -> None:
    print("\nConversational quality check ({})".format("MOCK" if doc["mock"] else "REAL"))
    for case in doc["cases"]:
        verdict = "ERROR" if case.get("error") else (
            "review" if case.get("needs_human_review") else ("PASS" if case.get("auto_passed") else "FAIL")
        )
        reply = " ".join(str(case.get("reply", case.get("error", ""))).split())[:180]
        print(f"{case['case']:>2} [{case['group']:8}] {verdict:6} {reply}")
    s = doc["summary"]
    print(f"Auto checks: {s['auto_passed']}/{s['auto_total']}; human review cases: {s['needs_human_review']}")
    if s["errors"]:
        print("Errors: " + "; ".join(s["errors"]))
    if doc["mock"]:
        print("NOTE: mock mode returns canned answers; it does not measure the model.")


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    lock = LockOwnership(
        Path(args.gpu_lock).expanduser(),
        mock=bool(args.mock),
        ignore=bool(args.ignore_gpu_lock),
        hold=bool(args.hold_gpu_lock),
    )
    try:
        lock.acquire()
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    try:
        result = asyncio.run(run(args, lock))
    finally:
        lock.release()
    if args.out:
        path = Path(args.out).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_summary(result)
    return 1 if result["summary"]["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
