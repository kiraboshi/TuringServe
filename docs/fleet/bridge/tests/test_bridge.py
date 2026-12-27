#!/usr/bin/env python3
"""Offline unit tests for the bridge logic (no XMPP, no GPU/network calls).

Run from the bridge directory:
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import bridge  # noqa: E402
from model_api import (  # noqa: E402
    MockChatClient,
    ModelError,
    ModelResult,
    classify_http_error,
    estimate_tokens,
    gpu_lock_present,
)


class BridgeTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="qwen-bridge-test-")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def settings(self, extra: list[str] | None = None):
        parser = bridge.build_parser()
        argv = [
            "--identity", "qwen",
            "--room", "bridge-selftest",
            "--mock",
            "--dry-run",
            "--state-dir", str(self.tmp / "state"),
            "--accounts-file", str(self.tmp / "accounts.json"),
            "--gpu-lock", str(self.tmp / "GPU_BENCH.lock"),
            *(extra or []),
        ]
        return bridge.make_settings(parser.parse_args(argv))


class TriggerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.m = bridge.TriggerMatcher("qwen", ["hey qwen"])

    def test_mention_positions_and_boundaries(self) -> None:
        self.assertEqual(self.m.match("@qwen hello"), "mention")
        self.assertEqual(self.m.match("hello @qwen"), "mention")
        self.assertEqual(self.m.match("@Qwen, ping"), "mention")
        self.assertEqual(self.m.match("mail x@qwen.com"), "")
        self.assertEqual(self.m.match("@qwen-local hi"), "")
        self.assertEqual(self.m.match("no mention"), "")

    def test_extra_trigger(self) -> None:
        self.assertEqual(self.m.match("hey qwen what's up"), "trigger")
        self.assertEqual(self.m.match("they qwen asked"), "")  # not a boundary

    def test_strip_removes_address_only(self) -> None:
        self.assertNotIn("@qwen", self.m.strip("@qwen hello"))
        self.assertIn("hello", self.m.strip("@qwen hello"))

    def test_acks(self) -> None:
        for body in ["ok", "@qwen ok", "thanks!", "好的", "👍", "@qwen", "ok @qwen", "hey qwen", "Thank you very much."]:
            self.assertTrue(bridge.is_pure_ack(body, self.m), body)
        for body in ["ok, let's deploy now", "yes", "hello", "thanks, but please explain the failure"]:
            self.assertFalse(bridge.is_pure_ack(body, self.m), body)


class MiscTests(unittest.TestCase):
    def test_identity_and_room_normalization(self) -> None:
        self.assertEqual(bridge.normalize_agent_name("@Qwen-Local"), "qwen-local")
        self.assertEqual(bridge.normalize_room("#Bridge-SelfTest", "conference.localhost"),
                         "bridge-selftest@conference.localhost")
        self.assertEqual(bridge.normalize_room("bridge-selftest@conference.localhost", "conference.localhost"),
                         "bridge-selftest@conference.localhost")

    def test_error_classification(self) -> None:
        err = classify_http_error(400, '{"error": {"message": "the context length exceeded"}}')
        self.assertTrue(err.context_overflow)
        self.assertFalse(err.retryable)
        err2 = classify_http_error(503, "busy, try again")
        self.assertTrue(err2.retryable)
        self.assertFalse(err2.context_overflow)
        err3 = classify_http_error(400, "bad request")
        self.assertFalse(err3.context_overflow)

    def test_token_estimate(self) -> None:
        self.assertGreaterEqual(estimate_tokens("a" * 300), 100)
        self.assertEqual(estimate_tokens(""), 0)

    def test_gpu_lock_detection(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "GPU_BENCH.lock"
            self.assertFalse(gpu_lock_present(p))
            p.write_text("benchmark")
            self.assertTrue(gpu_lock_present(p))


class SettingsTests(unittest.TestCase):
    def test_reserved_identity_rejected(self) -> None:
        parser = bridge.build_parser()
        args = parser.parse_args(["--identity", "lead", "--mock", "--dry-run"])
        with self.assertRaises(ValueError):
            bridge.make_settings(args)

    def test_prompt_budget_validation(self) -> None:
        parser = bridge.build_parser()
        args = parser.parse_args(["--max-prompt-tokens", "1700", "--mock", "--dry-run"])
        with self.assertRaises(ValueError):
            bridge.make_settings(args)
        args = parser.parse_args(["--max-prompt-tokens", "1600", "--max-output-tokens", "500",
                                  "--mock", "--dry-run"])
        with self.assertRaises(ValueError):
            bridge.make_settings(args)

    def test_default_budget_fits_context(self) -> None:
        parser = bridge.build_parser()
        settings = bridge.make_settings(parser.parse_args(["--mock", "--dry-run"]))
        self.assertLessEqual(settings.max_prompt_tokens, 1600)
        self.assertLessEqual(settings.max_prompt_tokens + settings.max_output_tokens, 1950)
        self.assertFalse(settings.preserve_user_turns)
        self.assertEqual(settings.rooms, ["general@conference.localhost"])
        self.assertIn("GPU_BENCH.lock", str(settings.gpu_lock))

    def test_preserve_user_turns_flag(self) -> None:
        parser = bridge.build_parser()
        settings = bridge.make_settings(parser.parse_args(["--mock", "--dry-run",
                                                           "--preserve-user-turns"]))
        self.assertTrue(settings.preserve_user_turns)


class PromptTests(BridgeTestBase):
    def test_prompt_fits_budget_and_keeps_newest(self) -> None:
        settings = self.settings(["--max-prompt-tokens", "320", "--max-output-tokens", "64",
                                  "--max-context-messages", "20"])
        b = bridge.Bridge(settings)
        state = b._ensure_state("room", "bridge-selftest@conference.localhost")
        for i in range(20):
            sender = "qwen" if i % 3 == 0 else "lead"
            role = "assistant" if sender == "qwen" else "user"
            state.add(role, sender, f"message-{i} " + "x" * 200, key=f"k{i}")
        messages, estimate = b._build_prompt(state, "room")
        self.assertLessEqual(estimate, settings.max_prompt_tokens)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("message-19", messages[-1]["content"])
        self.assertIn("message-19", messages[-1]["content"])
        # Every non-system message has one of the allowed roles.
        for m in messages[1:]:
            self.assertIn(m["role"], ("user", "assistant"))

    def _three_topic_state(self, b: bridge.Bridge):
        state = b._ensure_state("room", "bridge-selftest@conference.localhost")
        state.add("user", "lead", "Write a detailed explanation of why the sky is blue. "
                  "Use at least 160 words of plain text.")
        state.add("assistant", "qwen",
                  "The sky looks blue because of Rayleigh scattering. " + "x" * 1180)
        state.add("user", "lead", "Explain how a CPU and a GPU can cooperate to run a "
                  "mixture-of-experts model whose weights do not fit in GPU memory. "
                  "Use at least 160 words of plain text.")
        state.add("assistant", "qwen",
                  "A CPU and GPU cooperate on a mixture-of-experts model by offloading "
                  "experts. " + "y" * 1510)
        state.add("user", "lead", "Building on your previous two answers, explain in at "
                  "least 160 words what those two processes have in common.")
        return state

    def test_preserve_user_turns_trims_assistants_not_topics(self) -> None:
        extra = ["--max-prompt-tokens", "1182", "--max-output-tokens", "768",
                 "--max-context-messages", "20", "--max-message-chars", "4000",
                 "--preserve-user-turns"]
        settings = self.settings(extra)
        b = bridge.Bridge(settings)
        messages, estimate = b._build_prompt(self._three_topic_state(b), "room")
        self.assertLessEqual(estimate, settings.max_prompt_tokens)
        users = [m["content"] for m in messages if m["role"] == "user"]
        assistants = [m["content"] for m in messages if m["role"] == "assistant"]
        self.assertEqual(len(users), 3)
        self.assertTrue(any("sky is blue" in u for u in users))
        self.assertTrue(any("mixture-of-experts" in u for u in users))
        self.assertTrue(any("in common" in u for u in users))
        self.assertTrue(any("Rayleigh" in a for a in assistants))
        self.assertTrue(any("mixture-of-experts" in a for a in assistants))
        self.assertTrue(any("…" in a for a in assistants))

        # The default policy drops the oldest user+assistant turn at this budget.
        default = bridge.Bridge(self.settings([
            "--max-prompt-tokens", "1182", "--max-output-tokens", "768",
            "--max-context-messages", "20", "--max-message-chars", "4000",
        ]))
        default_messages, _ = default._build_prompt(self._three_topic_state(default), "room")
        self.assertFalse(any("sky is blue" in m["content"] for m in default_messages))

    def test_preserve_user_turns_falls_back_when_users_alone_exceed_budget(self) -> None:
        settings = self.settings(["--max-prompt-tokens", "300", "--max-output-tokens", "64",
                                  "--max-context-messages", "20", "--preserve-user-turns"])
        b = bridge.Bridge(settings)
        state = b._ensure_state("room", "bridge-selftest@conference.localhost")
        for i in range(20):
            state.add("user", "lead", f"topic-{i} " + "z" * 100)
        messages, estimate = b._build_prompt(state, "room")
        self.assertLessEqual(estimate, settings.max_prompt_tokens)
        self.assertIn("topic-19", messages[-1]["content"])
        self.assertLess(len(messages), 21)


class IncomingFlowTests(BridgeTestBase):
    def test_mention_queued_unaddressed_and_ack_skipped(self) -> None:
        settings = self.settings()
        b = bridge.Bridge(settings)
        b.accepting = True
        b.session_token = "test-token"
        room = "bridge-selftest@conference.localhost"

        plain = b._make_incoming("room", room, "lead", "selftest-driver@localhost",
                                 "just chatting, no mention", "m-plain")
        b._handle_incoming(plain)
        self.assertEqual(b.queue.qsize(), 0)

        ack = b._make_incoming("room", room, "lead", "selftest-driver@localhost",
                               "@qwen ok", "m-ack")
        b._handle_incoming(ack)
        self.assertEqual(b.queue.qsize(), 0)

        trigger = b._make_incoming("room", room, "lead", "selftest-driver@localhost",
                                   "@qwen hello there", "m-hello")
        b._handle_incoming(trigger)
        self.assertEqual(b.queue.qsize(), 1)

        # Same id again must not queue a second turn.
        duplicate = b._make_incoming("room", room, "lead", "selftest-driver@localhost",
                                     "@qwen hello there", "m-hello")
        b._handle_incoming(duplicate)
        self.assertEqual(b.queue.qsize(), 1)

        state = b.states[b._state_key("room", room)]
        self.assertTrue(any("just chatting" in m.content for m in state.messages))
        self.assertTrue(any("hello there" in m.content for m in state.messages))

    def test_dm_message_is_directed_and_ack_is_skipped(self) -> None:
        settings = self.settings()
        b = bridge.Bridge(settings)
        b.accepting = True
        b.session_token = "test-token"
        peer = "selftest-driver@localhost"

        hello = b._make_incoming("dm", peer, "selftest-driver", peer, "hello qwen", "dm-1")
        b._handle_incoming(hello)
        self.assertEqual(b.queue.qsize(), 1)

        thanks = b._make_incoming("dm", peer, "selftest-driver", peer, "thanks", "dm-2")
        b._handle_incoming(thanks)
        self.assertEqual(b.queue.qsize(), 1)

    def test_ignored_sender(self) -> None:
        settings = self.settings(["--ignore-sender", "noisybot"])
        b = bridge.Bridge(settings)
        b.accepting = True
        b.session_token = "test-token"
        room = "bridge-selftest@conference.localhost"
        msg = b._make_incoming("room", room, "noisybot", "noisybot@localhost",
                               "@qwen hello", "m-ignored")
        b._handle_incoming(msg)
        self.assertEqual(b.queue.qsize(), 0)

    def test_mock_ignores_gpu_lock_real_honours_it(self) -> None:
        mock_settings = self.settings(["--mock"])
        lock = Path(mock_settings.gpu_lock)
        lock.write_text("benchmark in progress")
        b_mock = bridge.Bridge(mock_settings)
        self.assertFalse(b_mock._gpu_blocked())

        real_settings = self.settings([])
        b_real = bridge.Bridge(real_settings)
        # b_real.settings.mock was set by --mock in the helper; rebuild without it.
        parser = bridge.build_parser()
        real_settings2 = bridge.make_settings(parser.parse_args([
            "--identity", "qwen", "--room", "bridge-selftest", "--dry-run",
            "--state-dir", str(self.tmp / "state2"),
            "--accounts-file", str(self.tmp / "accounts.json"),
            "--gpu-lock", str(lock),
        ]))
        b_real2 = bridge.Bridge(real_settings2)
        self.assertTrue(b_real2._gpu_blocked())


class FakeOverflowModel:
    """First call reports context overflow; second call succeeds."""

    is_mock = True

    def __init__(self) -> None:
        self.calls = 0
        self.prompts: list[list[dict]] = []

    async def complete(self, messages, *, max_tokens=256, temperature=0.5, top_p=0.9):
        self.calls += 1
        self.prompts.append(list(messages))
        if self.calls == 1:
            raise ModelError("context length exceeded", status=400, context_overflow=True)
        return ModelResult(
            content="short reply after reset",
            prompt_tokens=7,
            completion_tokens=4,
            ttft_s=0.01,
            decode_s=0.05,
            decode_tps=60.0,
            total_s=0.06,
            finish_reason="stop",
            usage_source="mock",
            model="fake",
        )

    async def close(self) -> None:
        return None


class StableReplyModel:
    """Always returns the same reply so duplicate-reply handling can be tested."""

    is_mock = True

    def __init__(self, reply: str = "Stable answer") -> None:
        self.reply = reply
        self.calls = 0

    async def complete(self, messages, *, max_tokens=256, temperature=0.5, top_p=0.9):
        self.calls += 1
        return ModelResult(
            content=self.reply,
            prompt_tokens=12,
            completion_tokens=2,
            ttft_s=0.01,
            decode_s=0.02,
            decode_tps=50.0,
            total_s=0.03,
            finish_reason="stop",
            usage_source="mock",
            model="fake",
        )

    async def close(self) -> None:
        return None


class WorkerLogicTests(BridgeTestBase, unittest.IsolatedAsyncioTestCase):
    async def test_identical_reply_to_different_trigger_is_sent(self) -> None:
        settings = self.settings()
        b = bridge.Bridge(settings)
        b.ready_event.set()
        b.model = StableReplyModel()
        room = "bridge-selftest@conference.localhost"
        state = b._ensure_state("room", room)
        state.add("user", "lead", "@qwen introduce yourself", key="u1")
        state.add("assistant", "qwen", "Stable answer", key="a1")
        incoming = b._make_incoming("room", room, "lead", "selftest-driver@localhost",
                                    "@qwen now repeat exactly what you just said", "m-repeat")
        state.add("user", "lead", incoming.body, key=incoming.key)

        await b._process_candidate(incoming)

        self.assertEqual(b.counters["ignored_duplicate_reply"], 0)
        self.assertEqual(b.counters["replies_simulated"], 1)
        self.assertEqual(state.messages[-1].role, "assistant")

    async def test_identical_reply_to_repeated_trigger_is_suppressed(self) -> None:
        settings = self.settings()
        b = bridge.Bridge(settings)
        b.ready_event.set()
        b.model = StableReplyModel()
        room = "bridge-selftest@conference.localhost"
        state = b._ensure_state("room", room)
        state.add("user", "lead", "@qwen introduce yourself", key="u1")
        state.add("assistant", "qwen", "Stable answer", key="a1")
        incoming = b._make_incoming("room", room, "lead", "selftest-driver@localhost",
                                    "@qwen introduce yourself", "m-repeat2")
        state.add("user", "lead", incoming.body, key=incoming.key)

        await b._process_candidate(incoming)

        self.assertEqual(b.counters["ignored_duplicate_reply"], 1)
        self.assertEqual(b.counters["replies_simulated"], 0)

    async def test_context_overflow_resets_and_retries_once(self) -> None:
        settings = self.settings()
        b = bridge.Bridge(settings)
        b.ready_event.set()
        room = "bridge-selftest@conference.localhost"
        state = b._ensure_state("room", room)
        for i in range(5):
            state.add("user", "lead", f"older message {i}", key=f"old{i}")
        incoming = b._make_incoming("room", room, "lead", "selftest-driver@localhost",
                                    "@qwen please explain the failure", "m-overflow")
        state.add("user", "lead", incoming.body, key=incoming.key)
        fake = FakeOverflowModel()
        b.model = fake

        await b._process_candidate(incoming)

        self.assertEqual(fake.calls, 2)
        self.assertEqual(b.counters["context_resets"], 1)
        self.assertEqual(b.counters["replies_simulated"], 1)
        # The first attempt carried the old context; the retry carried system + trigger only.
        self.assertGreater(len(fake.prompts[0]), 3)
        self.assertEqual(len(fake.prompts[1]), 2)
        self.assertIn("please explain", fake.prompts[1][-1]["content"])
        self.assertEqual(len(state.messages), 2)  # trigger + generated reply
        self.assertEqual(state.messages[-1].role, "assistant")

    async def test_mock_metrics_and_reply_routing(self) -> None:
        client = MockChatClient(ttft_s=0.005, decode_tps=60.0)
        result = await client.complete(
            [{"role": "user", "content": "Introduce yourself in two sentences."}],
            max_tokens=128,
        )
        self.assertGreater(result.completion_tokens, 10)
        self.assertGreaterEqual(result.decode_tps, 50.0)
        self.assertEqual(result.usage_source, "mock")
        self.assertTrue(result.content)
        exact = await client.complete(
            [{"role": "user", "content": "Reply with exactly: ACCEPTANCE-OK"}],
            max_tokens=16,
        )
        self.assertEqual(exact.content, "ACCEPTANCE-OK")


class CleaningTests(BridgeTestBase):
    def test_reply_cleaning(self) -> None:
        b = bridge.Bridge(self.settings())
        self.assertEqual(b._clean_reply("  Qwen: hello\x00 world  "), "hello world")
        self.assertEqual(b._clean_reply("qwen：你好"), "你好")
        self.assertEqual(b._clean_reply("hello"), "hello")

    def test_outbound_cap_is_configurable_and_logged(self) -> None:
        b = bridge.Bridge(self.settings(["--max-outbound-chars", "12"]))
        with self.assertLogs("qwen_bridge", level="WARNING") as logs:
            clipped = b._clean_reply("x" * 30)
        self.assertEqual(clipped, "x" * 11 + "…")
        self.assertEqual(b.counters["outbound_clips"], 1)
        self.assertIn("Outbound reply clipped", logs.output[0])

        unlimited = bridge.Bridge(self.settings(["--max-outbound-chars", "0"]))
        long_text = "y" * 2500
        self.assertEqual(unlimited._clean_reply(long_text), long_text)

        default = bridge.Bridge(self.settings())
        self.assertEqual(len(default._clean_reply("z" * 2100)), 2000)
        self.assertEqual(default._clean_reply("z" * 2100)[-1], "…")

    def test_negative_outbound_cap_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.settings(["--max-outbound-chars", "-1"])


class PersonaTests(BridgeTestBase):
    def test_persona_model_defaults_to_model_alias(self) -> None:
        settings = self.settings(["--model", "Qwen3.5-4B"])
        b = bridge.Bridge(settings)
        prompt = b._system_prompt("room", "#test")
        self.assertIn("Qwen3.5-4B", prompt)
        self.assertNotIn("Qwen4-35B-A3B", prompt)

    def test_full_persona_override(self) -> None:
        settings = self.settings([
            "--persona", "a local Qwen3.5-4B assistant owned by the fleet",
        ])
        b = bridge.Bridge(settings)
        prompt = b._system_prompt("dm", "lead")
        self.assertIn("a local Qwen3.5-4B assistant owned by the fleet", prompt)
        self.assertNotIn("language-model participant", prompt)
        self.assertIn("1:1 XMPP chat", prompt)

    def test_reply_word_cap_is_optional(self) -> None:
        default = bridge.Bridge(self.settings())._system_prompt("room", "#test")
        self.assertNotIn("about 60 words", default)
        self.assertIn("unless the user asks for detail", default)

        capped = bridge.Bridge(self.settings(["--max-reply-words", "120"]))
        prompt = capped._system_prompt("room", "#test")
        self.assertIn("about 120 words", prompt)


if __name__ == "__main__":
    unittest.main()
