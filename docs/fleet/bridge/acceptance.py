#!/usr/bin/env python3
"""Multi-turn chat acceptance test for the local OpenAI-compatible model.

It sends a fixed scripted conversation to ``/v1/chat/completions`` with
streaming enabled and reports, per turn:

    prompt tokens, completion tokens, TTFT, decode seconds, decode tok/s,
    and whether the turn's decode rate met the target (default 50 tok/s).

Sustained >=50 tok/s means: every turn with at least ``--min-decode-tokens``
generated tokens (default 16) decoded at >= 50 tok/s, and at least
``--min-qualifying-turns`` such turns were measured.  Short turns are reported
but excluded from the sustained verdict.

``--mock`` uses the deterministic mock backend and never opens a socket, so the
script can be validated without touching the GPU or port 1236.

Run with --help for all options.  The bridge's API/URL/model defaults are
shared through model_api.py.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import secrets
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

_SELF_DIR = Path(__file__).resolve().parent
if str(_SELF_DIR) not in sys.path:
    sys.path.insert(0, str(_SELF_DIR))

from model_api import (  # noqa: E402
    MockChatClient,
    ModelError,
    ModelResult,
    OpenAICompatibleChatClient,
    estimate_prompt_tokens,
    gpu_lock_present,
)

VERSION = "0.1.0"
FLEET_DIR = _SELF_DIR.parent
DEFAULT_GPU_LOCK = FLEET_DIR / "GPU_BENCH.lock"
DEFAULT_MODEL_URL = "http://127.0.0.1:1236/v1/chat/completions"
DEFAULT_MODEL = "Qwen4-35B-A3B"

def make_system_prompt(persona_model: str, persona: str = "", concise: bool = True) -> str:
    persona = (persona or "").strip()
    if persona:
        who = f"You are qwen, {persona.rstrip('.')}."
    else:
        who = f"You are qwen, a local {persona_model or 'local model'} model owned by the fleet."
    if concise:
        return (
            f"{who} Answer the user's request directly, completely, and concisely in "
            "plain text."
        )
    return (
        f"{who} Answer the user's request directly and completely in plain text. "
        "Follow any requested length or format."
    )

# Scripted conversation: long-enough replies exercise sustained decode; the
# last turn checks literal instruction following (short, so not a throughput
# sample).
SCRIPTED_TURNS = [
    "Introduce yourself in two concise sentences.",
    "Explain in about three sentences why a single-slot local model benefits from its bridge queue.",
    "List three things a chat bridge should avoid doing. Keep each item short.",
    "Write a short paragraph (about 50 words) explaining what XMPP MAM is.",
    "What is 17 * 23? Then explain the multiplication in one sentence.",
    "用两句话介绍你自己，并说明你正在通过 XMPP 聊天。",
    "Reply with exactly the token ACCEPTANCE-OK and nothing else.",
]

# Long-turn profile: deliberately asks for replies of >=128 tokens so a
# sustained decode measurement is not dominated by short answers.
LONG_TURNS = [
    "Write a detailed explanation of why the sky is blue. Use at least 160 words of plain text.",
    "Explain how a CPU and a GPU can cooperate to run a mixture-of-experts model whose weights do not fit in GPU memory. Use at least 160 words of plain text.",
    "Building on your previous two answers, explain in at least 160 words what those two processes have in common.",
]


def load_prompts(args: argparse.Namespace) -> list[str]:
    path = (getattr(args, "turns_file", "") or "").strip()
    if path:
        data = json.loads(Path(path).expanduser().read_text())
        if isinstance(data, dict):
            data = data.get("prompts")
        if not isinstance(data, list) or not data or not all(
            isinstance(p, str) and p.strip() for p in data
        ):
            raise ValueError("turns-file must be a non-empty JSON array of prompt strings")
        return [p.strip() for p in data]
    if args.prompt_set == "long":
        return list(LONG_TURNS)
    return list(SCRIPTED_TURNS)


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None else value


def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on", "y")


def env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    try:
        return float(value)
    except ValueError:
        return default


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    try:
        return int(value)
    except ValueError:
        return default


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="acceptance.py",
        description="Multi-turn scripted chat acceptance for the local model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    p.add_argument("--mock", action="store_true", default=env_bool("ACCEPTANCE_MOCK", False),
                   help="use the deterministic mock backend; no GPU/port 1236 access")
    p.add_argument("--model-url", default=env_str("BRIDGE_MODEL_URL", DEFAULT_MODEL_URL))
    p.add_argument("--model", default=env_str("BRIDGE_MODEL", DEFAULT_MODEL))
    p.add_argument("--persona-model", default=env_str("BRIDGE_PERSONA_MODEL", ""),
                   help="model description used in the system prompt (default: --model alias)")
    p.add_argument("--persona", default=env_str("BRIDGE_PERSONA", ""),
                   help="full persona phrase used in the system prompt")
    p.add_argument("--api-key", default=env_str("BRIDGE_API_KEY", ""))
    p.add_argument("--timeout", type=float, default=env_float("ACCEPTANCE_TIMEOUT", 180.0),
                   help="per-request timeout in seconds")
    p.add_argument("--max-output-tokens", type=int, default=env_int("ACCEPTANCE_MAX_OUTPUT_TOKENS", None),
                   help="completion cap (default: 128 standard, 384 for long turns)")
    p.add_argument("--max-prompt-tokens", type=int, default=env_int("ACCEPTANCE_MAX_PROMPT_TOKENS", 1500),
                   help="conservative prompt-token budget; oldest turns are trimmed above it")
    p.add_argument("--temperature", type=float, default=env_float("ACCEPTANCE_TEMPERATURE", 0.0))
    p.add_argument("--top-p", type=float, default=env_float("ACCEPTANCE_TOP_P", 0.95))
    p.add_argument("--thinking", action=argparse.BooleanOptionalAction,
                   default=env_bool("ACCEPTANCE_THINKING", False),
                   help="enable Qwen thinking (default off: decode is content-only and TTFT is meaningful)")

    p.add_argument("--threshold", type=float, default=env_float("ACCEPTANCE_THRESHOLD", 50.0),
                   help="target decode tok/s")
    p.add_argument("--min-decode-tokens", type=int, default=env_int("ACCEPTANCE_MIN_DECODE_TOKENS", None),
                   help="turns with fewer decode tokens than this do not count toward sustained rate (default: 16 standard, 128 long)")
    p.add_argument("--min-qualifying-turns", type=int,
                   default=env_int("ACCEPTANCE_MIN_QUALIFYING_TURNS", 3))
    p.add_argument("--prompt-set", choices=("standard", "long"),
                   default=env_str("ACCEPTANCE_PROMPT_SET", "standard"),
                   help="built-in scripted prompt set; 'long' asks for >=160-word replies")
    p.add_argument("--turns-file", default=env_str("ACCEPTANCE_TURNS_FILE", ""),
                   help="JSON array of prompt strings; overrides --prompt-set")
    p.add_argument("--require-50", action="store_true",
                   help="exit non-zero when sustained >= threshold is not achieved")

    p.add_argument("--gpu-lock", default=env_str("BRIDGE_GPU_LOCK", str(DEFAULT_GPU_LOCK)),
                   help="GPU_BENCH.lock path; ignored in --mock mode")
    p.add_argument("--hold-gpu-lock", action=argparse.BooleanOptionalAction, default=True,
                   help="in real mode, create the lock for this benchmark run and remove it afterwards")
    p.add_argument("--ignore-gpu-lock", action="store_true",
                   help="proceed even if GPU_BENCH.lock exists (only when you own the benchmark)")

    p.add_argument("--mock-ttft", type=float, default=env_float("ACCEPTANCE_MOCK_TTFT", 0.20))
    p.add_argument("--mock-token-rate", type=float, default=env_float("ACCEPTANCE_MOCK_TOKEN_RATE", 60.0))
    p.add_argument("--out", default=None, help="write the full JSON result to this path")
    p.add_argument("--json", action="store_true", help="print JSON only (no table)")
    return p


class LockOwnership:
    """Handle the fleet's GPU_BENCH.lock convention for a real benchmark run.

    The acceptance script acts as the benchmark holder: it refuses to start if
    somebody else's lock exists, optionally creates its own lock for the run,
    and removes only a lock it created (verified by content token).  Mock mode
    never touches the lock.
    """

    def __init__(self, path: Path, *, mock: bool, ignore: bool, hold: bool) -> None:
        self.path = Path(path)
        self.mock = mock
        self.ignore = ignore
        self.hold = hold
        self.token: Optional[str] = None
        self.owned = False
        self.notes: list[str] = []

    def acquire(self) -> None:
        if self.mock:
            self.notes.append("mock mode: GPU lock not inspected or created")
            return
        if self.ignore:
            if gpu_lock_present(self.path):
                self.notes.append(
                    f"--ignore-gpu-lock: proceeding although {self.path} exists"
                )
            else:
                self.notes.append("--ignore-gpu-lock: lock not created; relying on the operator")
            return
        if gpu_lock_present(self.path):
            raise RuntimeError(
                f"{self.path} already exists; another benchmark appears to own the GPU. "
                "Wait for it to clear, or pass --ignore-gpu-lock if you are certain you "
                "own this benchmark window."
            )
        if not self.hold:
            self.notes.append("--no-hold-gpu-lock: lock not created; will abort if one appears")
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.token = f"pid={os.getpid()} purpose=acceptance token={secrets.token_hex(8)} started={iso_now()}"
        fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        try:
            os.write(fd, (self.token + "\n").encode("utf-8"))
        finally:
            os.close(fd)
        self.owned = True
        self.notes.append(f"created {self.path} for this run")

    def check_ours(self) -> None:
        if self.mock or self.ignore:
            return
        if self.owned:
            return
        if gpu_lock_present(self.path):
            raise RuntimeError(
                f"{self.path} appeared during the run; another benchmark may own the GPU now. Aborting."
            )

    def release(self) -> None:
        if not self.owned or self.token is None:
            return
        try:
            current = self.path.read_text(errors="replace")
            if self.token in current:
                self.path.unlink()
                self.notes.append(f"removed {self.path}")
            else:
                self.notes.append(
                    f"left {self.path} in place because its content changed (not ours anymore)"
                )
        except FileNotFoundError:
            self.notes.append(f"{self.path} was already removed")
        except OSError as exc:
            self.notes.append(f"could not remove {self.path}: {exc}")


def _trim_messages(messages: list[dict[str, Any]], budget: int) -> list[dict[str, Any]]:
    """Drop oldest turns until the estimate fits; keeps system + newest user."""
    messages = list(messages)
    while len(messages) > 2 and estimate_prompt_tokens(messages) > budget:
        del messages[1]
    return messages


def _fmt_row(turn: dict[str, Any]) -> str:
    if turn.get("error"):
        return (
            f"{turn['turn']:>3}  {'-':>10}  {'-':>14}  {'-':>9}  {'-':>8}  {'-':>11}  "
            f"{'-':>8}  ERROR: {turn['error']}"
        )
    return (
        f"{turn['turn']:>3}  {turn['prompt_tokens']:>10}  {turn['completion_tokens']:>14}  "
        f"{turn['decode_tokens']:>9}  {turn['decode_s']:>8.3f}  {turn['decode_tps']:>11.1f}  "
        f"{turn['ttft_s']:>8.3f}  {'yes' if turn['meets_threshold'] else 'no':>3}"
        f"{'*' if not turn['qualifies'] else ' '}"
    )


async def run_acceptance(args: argparse.Namespace, lock: LockOwnership) -> dict[str, Any]:
    mock = bool(args.mock)
    started_at = iso_now()
    start_wall = time.time()
    persona_model = (args.persona_model or "").strip() or args.model
    prompts = load_prompts(args)
    long_mode = args.prompt_set == "long" or bool((args.turns_file or "").strip())
    system_prompt = make_system_prompt(persona_model, args.persona, concise=not long_mode)
    if mock:
        client: Any = MockChatClient(
            ttft_s=args.mock_ttft,
            decode_tps=args.mock_token_rate,
            model="mock-model",
            persona_model=persona_model,
        )
    else:
        client = OpenAICompatibleChatClient(
            args.model_url,
            args.model,
            api_key=args.api_key,
            timeout=args.timeout,
            enable_thinking=args.thinking,
            user_agent=f"qwen-acceptance/{VERSION}",
        )

    system = {"role": "system", "content": system_prompt}
    history: list[dict[str, Any]] = []
    turns: list[dict[str, Any]] = []
    errors: list[str] = []

    for index, prompt in enumerate(prompts, start=1):
        if not mock:
            lock.check_ours()
        messages = [system] + history + [{"role": "user", "content": prompt}]
        messages = _trim_messages(messages, args.max_prompt_tokens)
        # Keep history aligned with what the model actually saw (oldest dropped).
        history = messages[1:-1]
        prompt_est = estimate_prompt_tokens(messages)
        result: Optional[ModelResult] = None
        try:
            result = await client.complete(
                messages,
                max_tokens=args.max_output_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
            )
        except ModelError as exc:
            errors.append(f"turn {index}: {exc}")
            turns.append({"turn": index, "prompt": prompt, "prompt_estimate": prompt_est, "error": str(exc)})
            break
        except Exception as exc:  # noqa: BLE001 - report and stop cleanly
            errors.append(f"turn {index}: {exc!r}")
            turns.append({"turn": index, "prompt": prompt, "prompt_estimate": prompt_est, "error": repr(exc)})
            break

        decode_tokens = max(int(result.completion_tokens) - 1, 0)
        qualifies = decode_tokens >= args.min_decode_tokens
        meets = bool(qualifies and result.decode_tps >= args.threshold)
        turn = {
            "turn": index,
            "prompt": prompt,
            "prompt_estimate": prompt_est,
            "prompt_tokens": int(result.prompt_tokens),
            "completion_tokens": int(result.completion_tokens),
            "decode_tokens": decode_tokens,
            "decode_s": float(result.decode_s),
            "decode_tps": float(result.decode_tps),
            "ttft_s": float(result.ttft_s),
            "total_s": float(result.total_s),
            "finish_reason": result.finish_reason,
            "usage_source": result.usage_source,
            "qualifies": qualifies,
            "meets_threshold": meets,
            "content_excerpt": " ".join(result.content.split())[:240],
            "content": result.content[:2000],
        }
        if result.reasoning_tokens:
            turn["reasoning_tokens"] = result.reasoning_tokens
        turns.append(turn)

        if not result.content.strip():
            errors.append(f"turn {index}: empty completion content")
            turn["error"] = "empty completion content"
            break
        history.append({"role": "assistant", "content": result.content})

    await client.close()
    finished_at = iso_now()

    successful = [t for t in turns if not t.get("error")]
    qualifying = [t for t in successful if t.get("qualifies")]
    decode_tokens_total = sum(int(t.get("decode_tokens", 0)) for t in successful)
    decode_s_total = sum(float(t.get("decode_s", 0.0)) for t in successful)
    aggregate_tps = decode_tokens_total / decode_s_total if decode_s_total > 0 else 0.0
    min_tps = min((t["decode_tps"] for t in qualifying), default=0.0)
    below = [t["turn"] for t in qualifying if not t.get("meets_threshold")]
    sustained = (
        len(qualifying) >= args.min_qualifying_turns
        and not below
        and all(t.get("meets_threshold") for t in qualifying)
    )
    if len(qualifying) < args.min_qualifying_turns:
        detail = (
            f"only {len(qualifying)} qualifying turn(s) with >= {args.min_decode_tokens} "
            f"decode tokens; need >= {args.min_qualifying_turns}"
        )
    elif below:
        detail = f"turns below {args.threshold:.0f} tok/s: {below}"
    else:
        detail = (
            f"all {len(qualifying)} qualifying turn(s) >= {args.threshold:.0f} tok/s "
            f"(min {min_tps:.1f}, aggregate {aggregate_tps:.1f} tok/s)"
        )

    summary = {
        "turns_requested": len(prompts),
        "turns_completed": len(successful),
        "prompt_tokens_total": sum(int(t.get("prompt_tokens", 0)) for t in successful),
        "completion_tokens_total": sum(int(t.get("completion_tokens", 0)) for t in successful),
        "decode_tokens_total": decode_tokens_total,
        "decode_s_total": round(decode_s_total, 6),
        "aggregate_decode_tps": round(aggregate_tps, 2),
        "mean_ttft_s": round(
            sum(float(t.get("ttft_s", 0.0)) for t in successful) / len(successful), 4
        )
        if successful
        else None,
        "qualifying_turns": len(qualifying),
        "min_qualifying_decode_tps": round(min_tps, 2) if qualifying else None,
        "turns_below_threshold": below,
        "threshold_tps": args.threshold,
        "min_decode_tokens": args.min_decode_tokens,
        "min_qualifying_turns": args.min_qualifying_turns,
        "sustained_50": bool(sustained),
        "sustained_detail": detail,
        "errors": errors,
    }
    return {
        "version": VERSION,
        "mock": mock,
        "model": "mock-model" if mock else args.model,
        "model_url": None if mock else args.model_url,
        "api_key_set": bool(args.api_key and not mock),
        "started_at": started_at,
        "finished_at": finished_at,
        "duration_s": round(time.time() - start_wall, 3),
        "system_prompt": system_prompt,
        "settings": {
            "max_output_tokens": args.max_output_tokens,
            "max_prompt_tokens_estimate_budget": args.max_prompt_tokens,
            "prompt_set": args.prompt_set,
            "turns_file": args.turns_file,
            "long_mode": long_mode,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "thinking": args.thinking,
            "mock_ttft_s": args.mock_ttft if mock else None,
            "mock_token_rate": args.mock_token_rate if mock else None,
            "persona": args.persona,
            "persona_model": persona_model,
            "gpu_lock": str(args.gpu_lock),
            "gpu_lock_notes": lock.notes,
        },
        "turns": turns,
        "summary": summary,
    }


def print_table(result: dict[str, Any]) -> None:
    print("")
    print("Multi-turn acceptance ({} mode)".format("MOCK" if result["mock"] else "REAL"))
    print(f"model: {result['model']}    started: {result['started_at']}    finished: {result['finished_at']}")
    print(
        "turn  prompt_tok  completion_tok  decode_tok  decode_s  decode_tok/s   TTFT_s  >=target"
    )
    print("-" * 100)
    for turn in result["turns"]:
        print(_fmt_row(turn))
    print("-" * 100)
    s = result["summary"]
    print(
        "Totals: prompt_tokens={} completion_tokens={} decode_tokens={} decode_s={:.3f} "
        "aggregate_decode_tps={:.1f}".format(
            s["prompt_tokens_total"],
            s["completion_tokens_total"],
            s["decode_tokens_total"],
            s["decode_s_total"],
            s["aggregate_decode_tps"],
        )
    )
    print(
        "Sustained >= {:.0f} tok/s: {} — {}".format(
            s["threshold_tps"],
            "YES" if s["sustained_50"] else "NO",
            s["sustained_detail"],
        )
    )
    if s["errors"]:
        print("Errors:")
        for err in s["errors"]:
            print("  - " + err)
    if result["mock"]:
        print("NOTE: MOCK mode uses estimated token counts and simulated timings; it does NOT measure the GPU.")
    else:
        print("NOTE: decode tok/s = (completion_tokens - 1) / decode_s; decode_s spans first-to-last streamed token.")
        print("      usage_source per turn is 'usage' when the server returned token counts, else 'estimated'.")
        for note in result["settings"]["gpu_lock_notes"]:
            print("      lock: " + note)


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    long_mode = args.prompt_set == "long" or bool((args.turns_file or "").strip())
    if args.max_output_tokens is None:
        args.max_output_tokens = 384 if long_mode else 128
    if args.min_decode_tokens is None:
        args.min_decode_tokens = 128 if long_mode else 16
    try:
        load_prompts(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: cannot load prompts: {exc}", file=sys.stderr)
        return 2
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
        result = asyncio.run(run_acceptance(args, lock))
    finally:
        lock.release()

    if args.out:
        out_path = Path(args.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_table(result)
        if args.out:
            print(f"\nFull JSON written to {args.out}")

    if result["summary"]["errors"]:
        return 1
    if args.require_50 and not result["summary"]["sustained_50"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
