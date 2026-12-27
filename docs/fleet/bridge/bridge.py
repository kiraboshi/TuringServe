#!/usr/bin/env python3
"""qwen XMPP chat bridge for the fleet's local model.

Connects a dedicated XMPP identity (default ``qwen``) to one or more MUC rooms
(default ``general@conference.localhost``), optionally handles 1:1 DMs, and
chats to the local TuringServe OpenAI-compatible endpoint through
``model_api.OpenAICompatibleChatClient``.

Safety properties:
  * single model request at a time (one worker, one queue);
  * never sends a model request while the GPU benchmark lock file exists;
  * only answers messages that mention ``@<identity>`` (or a configured
    trigger phrase) in rooms, or DMs; pure acknowledgements are ignored;
  * ignores its own messages, dedupes message ids, rate limits replies;
  * marks MAM catch-up history as already seen and does not answer it;
  * ``--mock`` replaces the model with a deterministic local mock (no socket to
    the GPU server); ``--dry-run`` logs replies without sending them.

Run ``--help`` or see README.md for the exact commands.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import fcntl
import hashlib
import io
import json
import logging
import os
import random
import re
import secrets
import signal
import sys
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

# slixmpp prints a noisy notice at import time when its pure-Python stringprep
# is used.  Keep stderr clean for the bridge log.
with contextlib.redirect_stderr(io.StringIO()):
    import slixmpp
    from slixmpp import JID
    from slixmpp.exceptions import IqError
    from slixmpp.xmlstream import ET
    from slixmpp.xmlstream.handler import Collector
    from slixmpp.xmlstream.matcher import MatchXMLMask

_SELF_DIR = Path(__file__).resolve().parent
if str(_SELF_DIR) not in sys.path:
    sys.path.insert(0, str(_SELF_DIR))

from model_api import (  # noqa: E402  (after sys.path adjustment)
    MockChatClient,
    ModelError,
    ModelResult,
    OpenAICompatibleChatClient,
    classify_http_error,
    estimate_prompt_tokens,
    gpu_lock_present,
)

VERSION = "0.1.0"

BRIDGE_DIR = _SELF_DIR
FLEET_DIR = BRIDGE_DIR.parent
DEFAULT_GPU_LOCK = FLEET_DIR / "GPU_BENCH.lock"
DEFAULT_STATE_DIR = BRIDGE_DIR / "state"
DEFAULT_MODEL_URL = "http://127.0.0.1:1236/v1/chat/completions"
DEFAULT_MODEL = "Qwen4-35B-A3B"
DEFAULT_XMPP_HOST = "127.0.0.1"
DEFAULT_XMPP_PORT = 5222
DEFAULT_DOMAIN = "localhost"

# Identities that belong to other agents / the lead.  Refuse to silently take
# them over; a deliberate override is possible for unusual test setups.
RESERVED_IDENTITIES = frozenset({"lead", "codex", "gemini", "kimi", "antigravity", "agent"})

# Conservative ack-only detector.  Anything with an empty normal form (e.g. a
# bare mention, punctuation, or a single emoji) counts as an ack as well.
ACK_PHRASES = frozenset(
    {
        "ok",
        "okay",
        "k",
        "kk",
        "ok thanks",
        "okay thanks",
        "ok thank you",
        "okay thank you",
        "thanks",
        "thank you",
        "thank you very much",
        "thanks a lot",
        "many thanks",
        "thx",
        "ty",
        "cheers",
        "got it",
        "got it thanks",
        "got it thank you",
        "ack",
        "acked",
        "acknowledged",
        "received",
        "noted",
        "roger",
        "copy",
        "copy that",
        "lgtm",
        "sounds good",
        "sound good",
        "sgtm",
        "perfect",
        "great",
        "nice",
        "cool",
        "np",
        "no problem",
        "no worries",
        "youre welcome",
        "yw",
        "sure",
        "will do",
        "on it",
        "done",
        "alright",
        "all right",
        "cool thanks",
        "appreciate it",
        "好的",
        "好",
        "谢谢",
        "多谢",
        "收到",
        "知道了",
        "明白了",
        "了解",
        "没问题",
    }
)

# --- logging ---------------------------------------------------------------

log = logging.getLogger("qwen_bridge")
_XMPP_STATUS_DEFAULT = {
    "rooms": {},
    "reconnects": 0,
    "last_connected_at": None,
    "last_disconnected_at": None,
    "last_disconnect_reason": None,
    "last_error": None,
}


def setup_logging(level: str) -> None:
    numeric = getattr(logging, str(level).upper(), logging.INFO)
    logging.basicConfig(
        level=numeric,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stderr,
        force=True,
    )
    # slixmpp and aiohttp are chatty at INFO/DEBUG.
    logging.getLogger("slixmpp").setLevel(max(numeric, logging.WARNING))
    logging.getLogger("aiohttp").setLevel(logging.WARNING)


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def parse_iso(value: str) -> Optional[datetime]:
    if not value:
        return None
    try:
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


# --- normalization ---------------------------------------------------------

def normalize_agent_name(name: str) -> str:
    raw = str(name).strip().lstrip("@")
    if "@" in raw:
        raw = raw.split("@", 1)[0]
    cleaned = re.sub(r"[^a-z0-9._-]", "-", raw.lower()).strip(".-")
    if not cleaned:
        raise ValueError(f"Invalid identity: {name!r}")
    return cleaned


def normalize_room(channel: str, muc_domain: str) -> str:
    raw = str(channel).strip().lstrip("#")
    if "@" in raw:
        local, domain = raw.split("@", 1)
        local = re.sub(r"[^a-z0-9._-]", "-", local.lower()).strip(".-")
        if not local or not domain:
            raise ValueError(f"Invalid room: {channel!r}")
        return f"{local}@{domain.lower()}"
    local = re.sub(r"[^a-z0-9._-]", "-", raw.lower()).strip(".-")
    if not local:
        raise ValueError(f"Invalid room: {channel!r}")
    return f"{local}@{muc_domain.lower()}"


def env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None else value


def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on", "y")


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    try:
        return int(value)
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    try:
        return float(value)
    except ValueError:
        return default


def env_list(name: str) -> list[str]:
    value = os.environ.get(name, "")
    return [item.strip() for item in value.split(",") if item.strip()]


# --- credentials (same store as the agent-xmpp CLI) ------------------------

def default_accounts_file() -> Path:
    explicit = os.environ.get("BRIDGE_ACCOUNTS_FILE")
    if explicit:
        return Path(explicit).expanduser()
    config_dir = os.environ.get("AGENT_XMPP_CONFIG_DIR")
    if config_dir:
        return Path(config_dir).expanduser() / "accounts.json"
    return Path.home() / ".config" / "agent-xmpp" / "accounts.json"


def load_or_create_credentials(
    identity: str, domain: str, accounts_file: Path
) -> tuple[str, str, bool]:
    """Return (jid, password, is_new).  Mirrors agent_xmpp.py's file locking."""
    user = normalize_agent_name(identity)
    jid = f"{user}@{domain.lower()}"
    accounts_file = Path(accounts_file).expanduser()
    config_dir = accounts_file.parent
    config_dir.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(config_dir, 0o700)
    lock_path = config_dir / ".accounts.lock"

    with open(lock_path, "w") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        accounts: dict[str, str] = {}
        if accounts_file.exists():
            try:
                loaded = json.loads(accounts_file.read_text())
                if isinstance(loaded, dict):
                    accounts = {str(k): str(v) for k, v in loaded.items()}
                else:
                    log.warning("%s is not a JSON object; ignoring it", accounts_file)
            except (json.JSONDecodeError, OSError) as exc:
                log.warning("Could not read %s (%s); ignoring it", accounts_file, exc)
        if jid in accounts:
            return jid, accounts[jid], False

        password = secrets.token_urlsafe(18)
        accounts[jid] = password
        tmp = accounts_file.with_name(f".{accounts_file.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(accounts, indent=2, sort_keys=True) + "\n")
        os.chmod(tmp, 0o600)
        tmp.replace(accounts_file)
        return jid, password, True


# --- triggers / acknowledgement heuristics ---------------------------------

_IDENT_CHARS = r"[a-z0-9_.-]"


class TriggerMatcher:
    """Match ``@identity`` mentions and configured trigger phrases."""

    def __init__(self, identity: str, triggers: Iterable[str] = ()) -> None:
        ident = normalize_agent_name(identity)
        self.identity = ident
        self.identity_re = re.compile(
            rf"(?<!{_IDENT_CHARS})@{re.escape(ident)}(?!{_IDENT_CHARS})", re.IGNORECASE
        )
        self.trigger_res: list[re.Pattern[str]] = []
        for raw in triggers:
            phrase = str(raw).strip()
            if not phrase:
                continue
            left = rf"(?<!{_IDENT_CHARS})" if phrase[0].isalnum() else ""
            right = rf"(?!{_IDENT_CHARS})" if phrase[-1].isalnum() else ""
            self.trigger_res.append(
                re.compile(left + re.escape(phrase) + right, re.IGNORECASE)
            )

    def match(self, body: str) -> str:
        if self.identity_re.search(body):
            return "mention"
        for pattern in self.trigger_res:
            if pattern.search(body):
                return "trigger"
        return ""

    def strip(self, body: str) -> str:
        text = self.identity_re.sub(" ", body)
        for pattern in self.trigger_res:
            text = pattern.sub(" ", text)
        return text


def normalize_ack_text(text: str) -> str:
    text = text.lower().replace("’", "'").replace("'", "")
    text = re.sub(r"[^\w+]+", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def is_pure_ack(body: str, matcher: Optional[TriggerMatcher] = None) -> bool:
    if matcher is not None:
        body = matcher.strip(body)
    normalized = normalize_ack_text(body)
    if not normalized:
        return True
    return normalized in ACK_PHRASES


# --- settings --------------------------------------------------------------

@dataclass
class Settings:
    identity: str
    jid: str
    rooms: list[str]
    dm_enabled: bool
    triggers: list[str]
    ignore_senders: list[str]
    xmpp_host: str
    xmpp_port: int
    domain: str
    muc_domain: str
    accounts_file: Path
    model_url: str
    model_name: str
    persona: str
    persona_model: str
    api_key: str
    model_timeout: float
    max_output_tokens: int
    temperature: float
    top_p: float
    enable_thinking: bool
    max_prompt_tokens: int
    max_context_messages: int
    max_message_chars: int
    max_outbound_chars: int
    max_reply_words: int
    preserve_user_turns: bool
    catchup_messages: int
    max_model_retries: int
    mock: bool
    dry_run: bool
    min_reply_interval: float
    max_message_age: float
    max_replies_per_sender: int
    sender_window: float
    max_queue: int
    reply_prefix: bool
    error_reply: bool
    gpu_lock: Path
    state_dir: Path
    status_interval: float
    health_max_age: float
    connect_timeout: float
    reconnect_min: float
    reconnect_max: float
    log_level: str
    mock_ttft: float
    mock_token_rate: float
    force_reserved_identity: bool = False


def make_settings(args: argparse.Namespace) -> Settings:
    identity = normalize_agent_name(args.identity)
    domain = str(args.domain).strip().lower() or DEFAULT_DOMAIN
    muc_domain = str(args.muc_domain).strip().lower() or f"conference.{domain}"

    if identity in RESERVED_IDENTITIES and not args.force_reserved_identity:
        raise ValueError(
            f"identity {identity!r} is reserved for another agent; choose qwen/qwen-local "
            "or pass --force-reserved-identity deliberately"
        )

    raw_rooms = args.rooms if args.rooms is not None else (env_list("BRIDGE_ROOMS") or ["general"])
    rooms: list[str] = []
    for raw in raw_rooms:
        room = normalize_room(raw, muc_domain)
        if room not in rooms:
            rooms.append(room)
    if not rooms:
        raise ValueError("at least one room is required")

    triggers = (
        list(args.triggers)
        if args.triggers is not None
        else env_list("BRIDGE_TRIGGERS")
    )
    ignore_senders = (
        list(args.ignore_senders)
        if args.ignore_senders is not None
        else env_list("BRIDGE_IGNORE_SENDERS")
    )

    max_prompt = int(args.max_prompt_tokens)
    max_output = int(args.max_output_tokens)
    if max_prompt > 1600:
        raise ValueError("max-prompt-tokens must be <= 1600 (server context is 2048)")
    if max_prompt < 256:
        raise ValueError("max-prompt-tokens must be >= 256")
    if max_output < 1 or max_output > 1024:
        raise ValueError("max-output-tokens must be in 1..1024")
    max_reply_words = int(args.max_reply_words)
    if max_reply_words < 0 or max_reply_words > 2000:
        raise ValueError("max-reply-words must be in 0..2000 (0 = no explicit cap)")
    max_outbound_chars = int(args.max_outbound_chars)
    if max_outbound_chars < 0:
        raise ValueError("max-outbound-chars must be >= 0 (0 = no hard clip)")
    if max_prompt + max_output > 1950:
        raise ValueError(
            "max-prompt-tokens + max-output-tokens must be <= 1950, leaving headroom "
            "inside the server's 2048-token context"
        )

    api_key = args.api_key if args.api_key is not None else env_str("BRIDGE_API_KEY", "")
    model_url = args.model_url if args.model_url else env_str("BRIDGE_MODEL_URL", DEFAULT_MODEL_URL)
    model_name = args.model if args.model else env_str("BRIDGE_MODEL", DEFAULT_MODEL)
    persona = (
        args.persona
        if args.persona is not None
        else env_str("BRIDGE_PERSONA", "")
    ).strip()
    persona_model = (
        args.persona_model
        if args.persona_model is not None
        else env_str("BRIDGE_PERSONA_MODEL", "")
    ).strip() or model_name

    return Settings(
        identity=identity,
        jid=f"{identity}@{domain}",
        rooms=rooms,
        dm_enabled=bool(args.dm),
        triggers=[str(t) for t in triggers if str(t).strip()],
        ignore_senders=[str(s) for s in ignore_senders if str(s).strip()],
        xmpp_host=args.host,
        xmpp_port=int(args.port),
        domain=domain,
        muc_domain=muc_domain,
        accounts_file=Path(args.accounts_file).expanduser(),
        model_url=model_url,
        model_name=model_name,
        persona=persona,
        persona_model=persona_model,
        api_key=api_key,
        model_timeout=float(args.model_timeout),
        max_output_tokens=max_output,
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        enable_thinking=bool(args.thinking),
    max_prompt_tokens=max_prompt,
    max_context_messages=int(args.max_context_messages),
    max_message_chars=int(args.max_message_chars),
    max_outbound_chars=max_outbound_chars,
    max_reply_words=max_reply_words,
    preserve_user_turns=bool(args.preserve_user_turns),
    catchup_messages=int(args.catchup_messages),
        max_model_retries=int(args.max_model_retries),
        mock=bool(args.mock),
        dry_run=bool(args.dry_run),
        min_reply_interval=float(args.min_reply_interval),
        max_message_age=float(args.max_message_age),
        max_replies_per_sender=int(args.max_replies_per_sender),
        sender_window=float(args.sender_window),
        max_queue=int(args.max_queue),
        reply_prefix=bool(args.reply_prefix),
        error_reply=bool(args.error_reply),
        gpu_lock=Path(args.gpu_lock).expanduser(),
        state_dir=Path(args.state_dir).expanduser(),
        status_interval=float(args.status_interval),
        health_max_age=float(args.health_max_age),
        connect_timeout=float(args.connect_timeout),
        reconnect_min=float(args.reconnect_min),
        reconnect_max=float(args.reconnect_max),
        log_level=str(args.log_level),
        mock_ttft=float(args.mock_ttft),
        mock_token_rate=float(args.mock_token_rate),
        force_reserved_identity=bool(args.force_reserved_identity),
    )


def status_path_for(settings: Settings) -> Path:
    return settings.state_dir / f"status-{settings.identity}.json"


def pid_lock_path_for(settings: Settings) -> Path:
    return settings.state_dir / f"bridge-{settings.identity}.lock"


# --- XMPP client -----------------------------------------------------------

class XmppConnectError(Exception):
    pass


class XmppAuthError(XmppConnectError):
    def __init__(self, message: str, *, conflict: bool = False) -> None:
        super().__init__(message)
        self.conflict = conflict


class XmppJoinError(XmppConnectError):
    pass


class BridgeXmppClient(slixmpp.ClientXMPP):
    """slixmpp client configured for the loopback Prosody, adapted from
    agent_xmpp.py (in-band registration + loopback plaintext + MUC + MAM)."""

    def __init__(self, jid: str, password: str, register: bool = False) -> None:
        super().__init__(jid, password)
        self.enable_starttls = False
        self.enable_plaintext = True
        self["feature_mechanisms"].unencrypted_plain = True
        self["feature_mechanisms"].unencrypted_scram = True

        self.register_plugin("xep_0030")  # service discovery
        self.register_plugin("xep_0045")  # multi-user chat
        self.register_plugin("xep_0077")  # in-band registration
        self.register_plugin("xep_0203")  # delayed delivery (for delay stamps)
        self.register_plugin("xep_0313")  # message archive management

        self.ready = asyncio.Event()
        self.auth_failed: Optional[str] = None
        self.reg_error: Optional[str] = None
        self.reg_conflict = False
        self._join_events: dict[str, asyncio.Event] = {}

        if register:
            self["xep_0077"].force_registration = True
            self.add_event_handler("register", self._on_register)

        self.add_event_handler("session_start", self._on_session_start)
        self.add_event_handler("failed_auth", self._on_failed_auth)
        self.add_event_handler("groupchat_presence", self._on_muc_presence)

    async def _on_register(self, _iq: Any) -> None:
        resp = self.Iq()
        resp["type"] = "set"
        resp["register"]["username"] = self.boundjid.user
        resp["register"]["password"] = self.password
        try:
            await resp.send()
        except IqError as exc:
            # "conflict" means an account already exists: let normal auth decide.
            if exc.condition == "conflict":
                self.reg_conflict = True
            else:
                self.reg_error = f"Registration failed ({exc.condition}): {exc.text}"
                self.ready.set()
        except Exception as exc:  # noqa: BLE001 - report and fail the attempt
            self.reg_error = f"Registration failed: {exc}"
            self.ready.set()

    async def _on_session_start(self, _event: Any) -> None:
        self.send_presence()
        self.ready.set()

    def _on_failed_auth(self, event: Any) -> None:
        self.auth_failed = f"Authentication failed for {self.boundjid.bare}: {event}"
        self.ready.set()

    def _on_muc_presence(self, presence: Any) -> None:
        room = presence["from"].bare
        try:
            status_codes = set(presence["muc"].get_status_codes())
        except Exception:  # noqa: BLE001 - malformed presence shouldn't crash us
            status_codes = set()
        if 110 in status_codes and room in self._join_events:
            self._join_events[room].set()

    async def join_channel(
        self,
        room: str,
        nick: str,
        maxhistory: str = "0",
        timeout: float = 15.0,
    ) -> None:
        ev = asyncio.Event()
        self._join_events[room] = ev
        try:
            self.plugin["xep_0045"].join_muc(JID(room), nick, maxhistory=maxhistory)
            await asyncio.wait_for(ev.wait(), timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise XmppJoinError(f"timed out joining {room} as {nick}") from exc
        finally:
            self._join_events.pop(room, None)

    def leave_channel(self, room: str, nick: str) -> None:
        try:
            self.plugin["xep_0045"].leave_muc(JID(room), nick)
        except Exception:  # noqa: BLE001 - best effort on shutdown
            pass


# --- MAM helpers (adapted from agent_xmpp.py) ------------------------------

def extract_mam_entry(stanza: Any, is_muc: bool) -> Optional[dict[str, Any]]:
    forwarded = stanza["mam_result"]["forwarded"]
    msg = forwarded["stanza"]
    if not msg or not msg["body"]:
        return None
    stamp = forwarded["delay"]["stamp"]
    ts = stamp.isoformat() if hasattr(stamp, "isoformat") else (str(stamp) if stamp else None)
    frm = msg["from"]
    entry: dict[str, Any] = {
        "id": stanza["mam_result"]["id"] or msg["id"] or "",
        "timestamp": ts,
        "from": str(frm),
        "to": str(msg["to"]),
        "type": msg["type"],
        "body": msg["body"],
    }
    if is_muc:
        entry["channel"] = frm.bare
        entry["sender"] = frm.resource or frm.bare
    else:
        entry["sender"] = frm.user or frm.bare
    return entry


async def query_mam(
    client: BridgeXmppClient,
    *,
    room_jid: Optional[str] = None,
    limit: int = 20,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    """Fetch the most recent MAM page for a room (or the user's own archive)."""
    if limit <= 0:
        return []
    iq, stanza_mask = client.plugin["xep_0313"]._pre_mam_retrieve(
        jid=JID(room_jid) if room_jid else None,
        start=None,
        with_jid=None,
    )
    iq["mam"]["rsm"]["max"] = str(int(limit))
    # Empty <before/> asks for the last page (most recent messages), XEP-0059.
    ET.SubElement(iq["mam"]["rsm"].xml, "{http://jabber.org/protocol/rsm}before")

    collector = Collector(f"MAM_Results_{iq['id']}", MatchXMLMask(str(stanza_mask)))
    client.register_handler(collector)
    try:
        await asyncio.wait_for(iq.send(timeout=timeout), timeout=timeout)
        results = collector.stop()
    except IqError as exc:
        collector.stop()
        if exc.condition == "item-not-found":
            return []
        raise
    except Exception:
        collector.stop()
        raise

    entries: list[dict[str, Any]] = []
    for item in results:
        entry = extract_mam_entry(item, is_muc=room_jid is not None)
        if entry:
            entries.append(entry)
    return entries


# --- conversation state ----------------------------------------------------

@dataclass
class ChatMessage:
    role: str  # "user" | "assistant"
    sender: str
    content: str
    ts: str = ""
    key: str = ""


class ConversationState:
    def __init__(self, kind: str, conversation: str, title: str, max_messages: int, max_chars: int):
        self.kind = kind
        self.conversation = conversation
        self.title = title
        self.max_chars = max(32, int(max_chars))
        self.messages: deque[ChatMessage] = deque(maxlen=max(1, int(max_messages)))

    def add(
        self, role: str, sender: str, content: str, ts: str = "", key: str = ""
    ) -> ChatMessage:
        content = str(content)
        if len(content) > self.max_chars:
            content = content[: self.max_chars - 1].rstrip() + "…"
        msg = ChatMessage(role=role, sender=str(sender), content=content, ts=ts, key=key)
        self.messages.append(msg)
        return msg

    def has_key(self, key: str) -> bool:
        return bool(key) and any(m.key == key for m in self.messages)

    def clear(self) -> None:
        self.messages.clear()

    def reset_to(self, role: str, sender: str, content: str, ts: str = "", key: str = "") -> None:
        self.clear()
        self.add(role, sender, content, ts=ts, key=key)

    def last_assistant_content(self) -> str:
        for msg in reversed(self.messages):
            if msg.role == "assistant":
                return msg.content
        return ""

    def last_assistant_and_trigger(self) -> tuple[str, str]:
        """Return the latest assistant reply and the user message that prompted it."""
        messages = list(self.messages)
        for index in range(len(messages) - 1, -1, -1):
            if messages[index].role != "assistant":
                continue
            for earlier in range(index - 1, -1, -1):
                if messages[earlier].role == "user":
                    return messages[index].content, messages[earlier].content
            return messages[index].content, ""
        return "", ""


@dataclass
class Incoming:
    kind: str  # "room" | "dm"
    conversation: str
    sender: str
    sender_jid: str
    body: str
    msg_id: str
    received_at: float
    received_wall: str
    addressed: bool = False
    trigger_reason: str = ""
    key: str = ""
    hash: str = ""


# --- bridge ----------------------------------------------------------------

class Bridge:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.log = logging.getLogger("qwen_bridge")
        self.identity = settings.identity
        self.jid = settings.jid
        self.matcher = TriggerMatcher(settings.identity, settings.triggers)
        self.ignore_tokens = {
            token.strip().lower()
            for token in settings.ignore_senders
            if token.strip()
        }
        if settings.mock:
            self.model: Any = MockChatClient(
                ttft_s=settings.mock_ttft,
                decode_tps=settings.mock_token_rate,
                model="mock-model",
                persona_model=settings.persona_model,
            )
        else:
            self.model = OpenAICompatibleChatClient(
                settings.model_url,
                settings.model_name,
                api_key=settings.api_key,
                timeout=settings.model_timeout,
                enable_thinking=settings.enable_thinking,
            )
        self.queue: asyncio.Queue[Incoming] = asyncio.Queue(maxsize=max(1, settings.max_queue))
        self.stop_event = asyncio.Event()
        self.ready_event = asyncio.Event()
        self.session_token: Optional[str] = None
        self.session_end_event: Optional[asyncio.Event] = None
        self.client: Optional[BridgeXmppClient] = None
        self.joined_rooms: set[str] = set()
        self.states: dict[str, ConversationState] = {}
        self.pending: list[Incoming] = []
        self.seed_hashes: set[str] = set()
        self.accepting = False
        self.delivery_events: dict[str, asyncio.Event] = {}
        self.seen_ids: OrderedDict[str, float] = OrderedDict()
        self.seen_hashes: OrderedDict[str, float] = OrderedDict()
        self.last_reply_at = 0.0
        self.last_reply_iso: Optional[str] = None
        self.sender_reply_times: dict[str, deque[float]] = {}
        self.last_model: Optional[dict[str, Any]] = None
        self.last_model_error: Optional[str] = None
        self.model_in_flight = False
        self.last_trigger: Optional[dict[str, Any]] = None
        self.xmpp_status: dict[str, Any] = {
            **_XMPP_STATUS_DEFAULT,
            "rooms": {},
        }
        self.counters: dict[str, int] = {
            "triggers_queued": 0,
            "replies_sent": 0,
            "replies_simulated": 0,
            "outbound_clips": 0,
            "ignored_not_addressed": 0,
            "ignored_ack": 0,
            "ignored_duplicate": 0,
            "ignored_stale": 0,
            "ignored_gpu_lock": 0,
            "ignored_sender": 0,
            "ignored_rate_limit": 0,
            "ignored_loop_guard": 0,
            "ignored_empty_reply": 0,
            "ignored_duplicate_reply": 0,
            "model_requests": 0,
            "model_errors": 0,
            "context_resets": 0,
            "send_failures": 0,
            "errors": 0,
        }
        self.started_wall = time.time()
        self.started_iso = iso_now()
        self.worker_task: Optional[asyncio.Task[Any]] = None
        self.heartbeat_task: Optional[asyncio.Task[Any]] = None
        self._lock_fh: Optional[Any] = None
        self._stopping = False
        self._status_error_logged = False

    # -- keys / hashes / dedupe ------------------------------------------
    @staticmethod
    def _id_key(kind: str, conversation: str, sender: str, msg_id: str) -> str:
        return f"id:{kind}:{conversation}:{sender}|{msg_id}"

    @staticmethod
    def _hash_key(kind: str, conversation: str, sender: str, body: str) -> str:
        digest = hashlib.sha256(
            f"{kind}:{conversation}:{sender}|{body}".encode("utf-8", errors="replace")
        ).hexdigest()[:24]
        return f"h:{digest}"

    def _make_incoming(
        self,
        kind: str,
        conversation: str,
        sender: str,
        sender_jid: str,
        body: str,
        msg_id: str,
    ) -> Incoming:
        return Incoming(
            kind=kind,
            conversation=conversation,
            sender=sender,
            sender_jid=sender_jid,
            body=body,
            msg_id=msg_id or "",
            received_at=time.monotonic(),
            received_wall=iso_now(),
            key=self._id_key(kind, conversation, sender, msg_id) if msg_id else "",
            hash=self._hash_key(kind, conversation, sender, body),
        )

    def _remember_mam(self, incoming: Incoming) -> None:
        now = time.monotonic()
        if incoming.msg_id:
            self.seen_ids[self._id_key(incoming.kind, incoming.conversation, incoming.sender, incoming.msg_id)] = now
            self.seen_ids.move_to_end(
                self._id_key(incoming.kind, incoming.conversation, incoming.sender, incoming.msg_id)
            )
        self.seed_hashes.add(incoming.hash)
        self._prune_seen(now)

    def _mark_seen(self, incoming: Incoming) -> None:
        now = time.monotonic()
        if incoming.key:
            self.seen_ids[incoming.key] = now
            self.seen_ids.move_to_end(incoming.key)
        self.seen_hashes[incoming.hash] = now
        self.seen_hashes.move_to_end(incoming.hash)
        self._prune_seen(now)

    def _prune_seen(self, now: float) -> None:
        while self.seen_ids:
            _, ts = next(iter(self.seen_ids.items()))
            if now - ts <= 3600.0 and len(self.seen_ids) <= 5000:
                break
            self.seen_ids.popitem(last=False)
        while self.seen_hashes:
            _, ts = next(iter(self.seen_hashes.items()))
            if now - ts <= 60.0 and len(self.seen_hashes) <= 5000:
                break
            self.seen_hashes.popitem(last=False)

    def _already_seen(self, incoming: Incoming) -> bool:
        now = time.monotonic()
        self._prune_seen(now)
        if incoming.key and incoming.key in self.seen_ids:
            return True
        if incoming.hash in self.seen_hashes:
            return True
        return False

    # -- history / state --------------------------------------------------
    @staticmethod
    def _state_key(kind: str, conversation: str) -> str:
        return f"{kind}:{conversation}"

    def _state_title(self, kind: str, conversation: str) -> str:
        if kind == "room":
            return "#" + conversation.split("@", 1)[0]
        user = conversation.split("@", 1)[0]
        return user or conversation

    def _ensure_state(self, kind: str, conversation: str) -> ConversationState:
        key = self._state_key(kind, conversation)
        state = self.states.get(key)
        if state is None:
            state = ConversationState(
                kind=kind,
                conversation=conversation,
                title=self._state_title(kind, conversation),
                max_messages=self.settings.max_context_messages,
                max_chars=self.settings.max_message_chars,
            )
            self.states[key] = state
        return state

    def _is_ignored(self, incoming: Incoming) -> bool:
        if not self.ignore_tokens:
            return False
        candidates = {incoming.sender.lower(), incoming.sender_jid.lower()}
        try:
            j = JID(incoming.sender_jid)
            candidates.add(j.bare.lower())
            candidates.add((j.user or "").lower())
            if j.resource:
                candidates.add(j.resource.lower())
        except Exception:  # noqa: BLE001
            pass
        return any(token in candidates for token in self.ignore_tokens)

    # -- prompt building --------------------------------------------------
    def _system_prompt(self, kind: str, title: str) -> str:
        where = (
            f"an XMPP multi-user chat room {title}"
            if kind == "room"
            else f"a 1:1 XMPP chat with {title}"
        )
        persona = self.settings.persona.strip()
        if persona:
            identity_line = f"You are {self.identity}, {persona.rstrip('.')}."
        else:
            identity_line = (
                f"You are {self.identity}, a local {self.settings.persona_model} "
                "language-model participant owned by the fleet."
            )
        style_cap = ""
        if self.settings.max_reply_words > 0:
            style_cap = (
                f" Prefer at most about {self.settings.max_reply_words} words unless the "
                "user explicitly asks for a longer or more detailed answer."
            )
        return (
            f"{identity_line} You are chatting in {where}. You know you are on XMPP. "
            "Be a concise, friendly peer: answer directly in plain text, and keep replies "
            "brief unless the user asks for detail." + style_cap + " Do not use markdown "
            "headings, tables, or long lists. Do not claim to have run tools or accessed files. Do not sign your "
            "name and do not add @mentions. In the history, messages are shown as "
            "'sender: message'; write only your own reply, without a name prefix."
        )

    @staticmethod
    def _estimate_messages(messages: list[dict[str, Any]]) -> int:
        return estimate_prompt_tokens(messages)

    def _build_prompt(
        self, state: ConversationState, kind: str
    ) -> tuple[list[dict[str, Any]], int]:
        system = {"role": "system", "content": self._system_prompt(kind, state.title)}
        messages: list[dict[str, Any]] = [system]
        for msg in state.messages:
            if msg.role == "assistant":
                messages.append({"role": "assistant", "content": msg.content})
            else:
                messages.append({"role": "user", "content": f"{msg.sender}: {msg.content}"})

        budget = self.settings.max_prompt_tokens
        if self.settings.preserve_user_turns:
            return self._build_prompt_preserve_user_turns(messages, budget)
        # Drop oldest conversation turns until the conservative estimate fits.
        while len(messages) > 2 and self._estimate_messages(messages) > budget:
            del messages[1]
        # If even system + newest message is too large, trim only that message.
        guard = 0
        while (
            len(messages) >= 2
            and self._estimate_messages(messages) > budget
            and len(messages[-1]["content"]) > 80
            and guard < 100
        ):
            over = self._estimate_messages(messages) - budget
            cut = max(30, over * 3)
            content = messages[-1]["content"]
            messages[-1]["content"] = content[:-cut].rstrip() + "…"
            guard += 1
        return messages, self._estimate_messages(messages)

    def _build_prompt_preserve_user_turns(
        self, messages: list[dict[str, Any]], budget: int
    ) -> tuple[list[dict[str, Any]], int]:
        """Trial policy: retain user turns, shortening/dropping assistant replies.

        Assistant replies are lower priority than user turns. Trim the oldest
        long assistants first to a small floor, then drop old assistant turns;
        only if the user turns alone still exceed the budget fall back to
        dropping the oldest turns. The newest turn is only trimmed as a last
        resort, as in the default policy.
        """
        min_keep = 120
        trimmed = dropped_assistants = dropped_users = 0
        guard = 0
        # 1. Trim oldest long assistant replies down toward a small floor.
        while self._estimate_messages(messages) > budget and guard < 2000:
            assistant = next(
                (
                    item
                    for item in messages[1:]
                    if item["role"] == "assistant" and len(item["content"]) > min_keep
                ),
                None,
            )
            if assistant is None:
                break
            over = self._estimate_messages(messages) - budget
            cut = max(30, over * 3)
            content = assistant["content"]
            keep = min(max(min_keep, len(content) - cut), len(content) - 2)
            assistant["content"] = content[:keep].rstrip() + "…"
            trimmed += 1
            guard += 1
        # 2. Still over: drop oldest assistant turns entirely.
        while self._estimate_messages(messages) > budget and guard < 4000:
            index = next(
                (i for i, item in enumerate(messages[1:], 1) if item["role"] == "assistant"),
                None,
            )
            if index is None:
                break
            del messages[index]
            dropped_assistants += 1
            guard += 1
        # 3. Unavoidable fallback: user turns themselves exceed the budget.
        while len(messages) > 2 and self._estimate_messages(messages) > budget:
            del messages[1]
            dropped_users += 1
        # 4. Last resort: trim the newest turn if system + newest is too large.
        guard = 0
        while (
            len(messages) >= 2
            and self._estimate_messages(messages) > budget
            and len(messages[-1]["content"]) > 80
            and guard < 100
        ):
            over = self._estimate_messages(messages) - budget
            cut = max(30, over * 3)
            content = messages[-1]["content"]
            messages[-1]["content"] = content[:-cut].rstrip() + "…"
            guard += 1
        estimate = self._estimate_messages(messages)
        if trimmed or dropped_assistants or dropped_users:
            self.log.info(
                "Context preserved: assistant_trims=%d assistant_drops=%d "
                "user_drops=%d estimate=%d/%d",
                trimmed,
                dropped_assistants,
                dropped_users,
                estimate,
                budget,
            )
        return messages, estimate

    # -- handlers ---------------------------------------------------------
    def _accept_or_buffer(self, incoming: Incoming) -> None:
        if not self.accepting or self.session_token is None:
            if len(self.pending) >= 200:
                self.pending.pop(0)
            self.pending.append(incoming)
            return
        self._handle_incoming(incoming)

    def _on_room_message(self, msg: Any, token: str) -> None:
        try:
            mid = msg["id"] or ""
            # Delivery echo for our own sent messages (for send confirmation).
            ev = self.delivery_events.get(mid)
            if ev is not None:
                ev.set()
            if token != self.session_token:
                return
            body = msg["body"]
            if not body:
                return
            room = msg["from"].bare
            if room not in self.settings.rooms:
                return
            if msg["delay"]["stamp"]:
                # MUC history / delayed replay: never answer it.
                return
            sender = msg["from"].resource or msg["from"].bare
            if sender == self.identity:
                return
            incoming = self._make_incoming(
                "room",
                room,
                sender,
                str(msg["from"]),
                str(body),
                mid,
            )
            self._accept_or_buffer(incoming)
        except Exception:  # noqa: BLE001 - a bad stanza must not kill the client
            self.log.exception("Error handling groupchat message")

    def _on_dm_message(self, msg: Any, token: str) -> None:
        try:
            if token != self.session_token:
                return
            if not self.settings.dm_enabled:
                return
            if msg["type"] not in ("chat", "normal"):
                return
            body = msg["body"]
            if not body:
                return
            if msg["delay"]["stamp"]:
                return
            frm_bare = msg["from"].bare
            if not frm_bare or frm_bare == self.jid:
                return
            muc_suffix = "@" + self.settings.muc_domain
            if frm_bare.endswith(muc_suffix) or frm_bare == self.settings.muc_domain:
                return
            sender = msg["from"].user or frm_bare
            if sender == self.identity:
                return
            incoming = self._make_incoming(
                "dm",
                frm_bare,
                sender,
                frm_bare,
                str(body),
                msg["id"] or "",
            )
            self._accept_or_buffer(incoming)
        except Exception:  # noqa: BLE001
            self.log.exception("Error handling direct message")

    def _on_disconnected(self, reason: Any, token: str, end_event: asyncio.Event) -> None:
        if token != self.session_token:
            return
        self.xmpp_status["last_disconnect_reason"] = str(reason)
        self.xmpp_status["last_disconnected_at"] = iso_now()
        self.log.warning("XMPP disconnected: %s", reason)
        self.accepting = False
        self.session_token = None
        self.ready_event.clear()
        end_event.set()

    def _handle_incoming(self, incoming: Incoming) -> None:
        if self.stop_event.is_set():
            return
        if self._is_ignored(incoming):
            self.counters["ignored_sender"] += 1
            return
        if self._is_self_sender(incoming):
            return
        if incoming.hash in self.seed_hashes:
            self.counters["ignored_duplicate"] += 1
            self.log.debug(
                "Skipping message already present in MAM catch-up (%s %s)",
                incoming.kind,
                incoming.conversation,
            )
            return
        if self._already_seen(incoming):
            self.counters["ignored_duplicate"] += 1
            self.log.debug("Skipping duplicate message id/hash from %s", incoming.sender)
            return
        self._mark_seen(incoming)

        state = self._ensure_state(incoming.kind, incoming.conversation)
        state.add(
            role="user",
            sender=incoming.sender,
            content=incoming.body,
            ts=incoming.received_wall,
            key=incoming.key,
        )

        if incoming.kind == "room":
            reason = self.matcher.match(incoming.body)
            if not reason:
                self.counters["ignored_not_addressed"] += 1
                self.log.debug(
                    "Ignoring %s in %s (not addressed)",
                    incoming.sender,
                    incoming.conversation,
                )
                return
        else:
            reason = "dm"

        if is_pure_ack(incoming.body, self.matcher):
            self.counters["ignored_ack"] += 1
            self.log.info(
                "Not replying to pure acknowledgement from %s in %s",
                incoming.sender,
                incoming.conversation,
            )
            return

        incoming.addressed = True
        incoming.trigger_reason = reason
        self.last_trigger = {
            "at": iso_now(),
            "kind": incoming.kind,
            "conversation": incoming.conversation,
            "sender": incoming.sender,
            "trigger": reason,
            "excerpt": " ".join(incoming.body.split())[:120],
        }
        self._enqueue(incoming)

    def _is_self_sender(self, incoming: Incoming) -> bool:
        if incoming.kind == "room":
            return incoming.sender == self.identity
        try:
            return JID(incoming.sender_jid).user == self.identity
        except Exception:  # noqa: BLE001
            return incoming.sender == self.identity

    def _enqueue(self, incoming: Incoming) -> None:
        item = incoming
        try:
            self.queue.put_nowait(item)
        except asyncio.QueueFull:
            try:
                dropped = self.queue.get_nowait()
                self.queue.task_done()
                self.log.warning(
                    "Model queue full; dropped oldest queued trigger from %s in %s",
                    dropped.sender,
                    dropped.conversation,
                )
            except Exception:  # noqa: BLE001
                pass
            try:
                self.queue.put_nowait(item)
            except asyncio.QueueFull:
                self.log.warning("Model queue still full; dropped trigger from %s", incoming.sender)
                return
        self.counters["triggers_queued"] += 1
        self._write_status()

    # -- rate limiting / loop guards -------------------------------------
    async def _sleep_or_stop(self, delay: float) -> None:
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self.stop_event.wait(), timeout=delay)

    def _sender_loop_guard_ok(self, incoming: Incoming) -> bool:
        key = f"{self._state_key(incoming.kind, incoming.conversation)}|{incoming.sender}"
        times = self.sender_reply_times.get(key)
        if not times:
            return True
        now = time.monotonic()
        while times and now - times[0] > self.settings.sender_window:
            times.popleft()
        return len(times) < self.settings.max_replies_per_sender

    def _record_reply(self, incoming: Incoming) -> None:
        self.last_reply_at = time.monotonic()
        self.last_reply_iso = iso_now()
        key = f"{self._state_key(incoming.kind, incoming.conversation)}|{incoming.sender}"
        dq = self.sender_reply_times.setdefault(key, deque())
        dq.append(self.last_reply_at)
        while len(dq) > 50:
            dq.popleft()

    # -- readiness --------------------------------------------------------
    async def _wait_until_ready(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while True:
            if self.ready_event.is_set():
                return True
            if self.stop_event.is_set():
                return False
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(0.1)

    # -- XMPP connection lifecycle ---------------------------------------
    async def _hard_close_client(self, client: BridgeXmppClient) -> None:
        with contextlib.suppress(Exception):
            client.cancel_connection_attempt()
        with contextlib.suppress(Exception):
            client.disconnect(wait=0)

    async def _open_client(
        self, jid: str, password: str, *, register: bool
    ) -> BridgeXmppClient:
        settings = self.settings
        client = BridgeXmppClient(jid, password, register=register)
        try:
            client.connect(host=settings.xmpp_host, port=settings.xmpp_port)
            try:
                await asyncio.wait_for(client.ready.wait(), timeout=settings.connect_timeout)
            except asyncio.TimeoutError as exc:
                raise XmppConnectError(
                    f"timed out after {settings.connect_timeout:g}s connecting/authenticating "
                    f"to {settings.xmpp_host}:{settings.xmpp_port} as {jid}"
                ) from exc
            if client.reg_error:
                raise XmppConnectError(client.reg_error)
            if client.auth_failed:
                conflict = bool(client.reg_conflict)
                detail = client.auth_failed
                if conflict:
                    detail += " (in-band registration reported conflict: account already exists)"
                raise XmppAuthError(detail, conflict=conflict)
            if register and client.reg_conflict and not client.auth_failed:
                # Account existed with the same password: login succeeded.
                self.log.info("In-band registration reported conflict; login succeeded with existing account")
            if not client.is_connected():
                raise XmppConnectError("session started but transport is not connected")
            self.log.info("XMPP connected as %s", client.boundjid.bare)
            return client
        except BaseException:
            await self._hard_close_client(client)
            raise

    async def _connect_with_registration_fallback(
        self, jid: str, password: str, is_new: bool
    ) -> BridgeXmppClient:
        try:
            return await self._open_client(jid, password, register=is_new)
        except XmppAuthError as exc:
            if is_new or exc.conflict:
                raise
            self.log.warning(
                "Authentication failed for %s; account may have been removed. "
                "Retrying with in-band registration.",
                jid,
            )
            return await self._open_client(jid, password, register=True)

    async def _seed_rooms(self, client: BridgeXmppClient, token: str) -> None:
        settings = self.settings
        for room in settings.rooms:
            state = self._ensure_state("room", room)
            try:
                entries = await query_mam(
                    client, room_jid=room, limit=settings.catchup_messages, timeout=10.0
                )
            except Exception as exc:  # noqa: BLE001 - keep the bridge running
                self.log.warning(
                    "MAM catch-up failed for %s: %s (keeping existing context)",
                    room,
                    exc,
                )
                continue
            if token != self.session_token:
                return
            # Successful query: replace this room's context with the MAM tail.
            state.clear()
            for entry in entries:
                sender = entry.get("sender") or ""
                body = entry.get("body") or ""
                if not sender or not body:
                    continue
                ts = entry.get("timestamp") or ""
                role = "assistant" if sender == self.identity else "user"
                mam_incoming = self._make_incoming(
                    "room", room, sender, entry.get("from") or "", body, entry.get("id") or ""
                )
                state.add(
                    role=role,
                    sender=sender,
                    content=body,
                    ts=ts,
                    key=(
                        mam_incoming.key
                        if mam_incoming.key
                        else f"mam:{mam_incoming.hash}"
                    ),
                )
                self._remember_mam(mam_incoming)
            self.xmpp_status["rooms"][room]["seeded"] = True
            self.xmpp_status["rooms"][room]["context_messages"] = len(state.messages)
            self.log.info(
                "MAM catch-up for %s: %d archived message(s), context=%d/%d",
                room,
                len(entries),
                len(state.messages),
                settings.max_context_messages,
            )

    async def _seed_dms(self, client: BridgeXmppClient, token: str) -> None:
        settings = self.settings
        if not settings.dm_enabled:
            return
        try:
            entries = await query_mam(
                client, room_jid=None, limit=settings.catchup_messages, timeout=10.0
            )
        except Exception as exc:  # noqa: BLE001 - DM MAM is optional history
            self.log.warning(
                "User-archive MAM catch-up failed: %s (keeping existing DM context)",
                exc,
            )
            return
        if token != self.session_token:
            return
        # The user archive includes MUC messages too; skip those.  On a
        # successful query replace all DM contexts with the MAM tail.
        for key in [k for k, state in self.states.items() if state.kind == "dm"]:
            self.states.pop(key, None)
        muc_suffix = "@" + settings.muc_domain
        count = 0
        for entry in entries:
            frm = entry.get("from") or ""
            to = entry.get("to") or ""
            try:
                frm_bare = JID(frm).bare
                to_bare = JID(to).bare if to else ""
            except Exception:  # noqa: BLE001
                continue
            if not frm_bare:
                continue
            if frm_bare.endswith(muc_suffix) or (to_bare and to_bare.endswith(muc_suffix)):
                continue
            body = entry.get("body") or ""
            if not body:
                continue
            if frm_bare == self.jid:
                peer = to_bare
                if not peer or peer == self.jid:
                    continue
                role = "assistant"
                sender = self.identity
            else:
                peer = frm_bare
                try:
                    sender = JID(frm).user or frm_bare
                except Exception:  # noqa: BLE001
                    sender = entry.get("sender") or frm_bare
                role = "user"
            state = self._ensure_state("dm", peer)
            dm_incoming = self._make_incoming(
                "dm", peer, sender, frm, body, entry.get("id") or ""
            )
            state.add(
                role=role,
                sender=sender,
                content=body,
                ts=entry.get("timestamp") or "",
                key=(dm_incoming.key if dm_incoming.key else f"mam:{dm_incoming.hash}"),
            )
            self._remember_mam(dm_incoming)
            count += 1
        self.log.info("User-archive MAM catch-up: seeded %d DM message(s)", count)

    async def _run_session(self) -> None:
        settings = self.settings
        jid, password, is_new = load_or_create_credentials(
            self.identity, settings.domain, settings.accounts_file
        )
        self.jid = jid
        client = await self._connect_with_registration_fallback(jid, password, is_new)

        token = secrets.token_hex(8)
        self.client = client
        self.session_token = token
        self.session_end_event = asyncio.Event()
        end_event = self.session_end_event
        self.accepting = False
        self.pending = []
        self.seed_hashes = set()
        self.ready_event.clear()
        self.joined_rooms = set()
        self.xmpp_status["last_connected_at"] = iso_now()
        self.xmpp_status["rooms"] = {}
        for room in settings.rooms:
            state = self.states.get(self._state_key("room", room))
            self.xmpp_status["rooms"][room] = {
                "joined": False,
                "seeded": False,
                "context_messages": len(state.messages) if state else 0,
            }

        def on_group(msg: Any, _token: str = token) -> None:
            self._on_room_message(msg, _token)

        def on_dm(msg: Any, _token: str = token) -> None:
            self._on_dm_message(msg, _token)

        def on_disconnected(reason: Any, _token: str = token, _ev: asyncio.Event = end_event) -> None:
            self._on_disconnected(reason, _token, _ev)

        client.add_event_handler("groupchat_message", on_group)
        client.add_event_handler("message", on_dm)
        client.add_event_handler("disconnected", on_disconnected)

        try:
            for room in settings.rooms:
                self._ensure_state("room", room)
                await client.join_channel(
                    room, self.identity, maxhistory="0", timeout=max(10.0, settings.connect_timeout)
                )
                if token != self.session_token:
                    raise XmppConnectError("connection lost while joining rooms")
                self.joined_rooms.add(room)
                self.xmpp_status["rooms"][room]["joined"] = True
                self.log.info("Joined MUC room %s as %s", room, self.identity)

            await self._seed_rooms(client, token)
            await self._seed_dms(client, token)

            if token != self.session_token or not client.is_connected():
                raise XmppConnectError("connection lost during MAM catch-up")

            self.accepting = True
            pending = self.pending
            self.pending = []
            for incoming in pending:
                self._handle_incoming(incoming)
            self.seed_hashes.clear()
            self.ready_event.set()
            self.log.info(
                "Bridge ready: rooms=%s dm=%s mode=%s dry_run=%s",
                ",".join(settings.rooms),
                "on" if settings.dm_enabled else "off",
                "mock" if settings.mock else "real",
                settings.dry_run,
            )
            self._write_status()

            stop_waiter = asyncio.create_task(self.stop_event.wait())
            end_waiter = asyncio.create_task(end_event.wait())
            try:
                await asyncio.wait({stop_waiter, end_waiter}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for waiter in (stop_waiter, end_waiter):
                    if not waiter.done():
                        waiter.cancel()
                await asyncio.gather(stop_waiter, end_waiter, return_exceptions=True)
        finally:
            self.accepting = False
            self.pending = []
            self.seed_hashes.clear()
            self.ready_event.clear()
            self.session_token = None
            if client.is_connected():
                for room in list(self.joined_rooms):
                    client.leave_channel(room, self.identity)
                with contextlib.suppress(Exception):
                    await asyncio.sleep(0.05)
            await self._hard_close_client(client)
            self.joined_rooms = set()
            self.client = None
            self.xmpp_status["last_disconnected_at"] = iso_now()
            for info in self.xmpp_status.get("rooms", {}).values():
                info["joined"] = False
                info["seeded"] = False
            self._write_status()

    async def _session_loop(self) -> None:
        settings = self.settings
        backoff = max(0.1, settings.reconnect_min)
        while not self.stop_event.is_set():
            started = time.monotonic()
            try:
                await self._run_session()
                self.xmpp_status["last_error"] = None
            except XmppAuthError as exc:
                self._record_xmpp_error(str(exc))
                self.log.error("XMPP authentication failed: %s", exc)
            except XmppConnectError as exc:
                self._record_xmpp_error(str(exc))
                self.log.error("XMPP connection failed: %s", exc)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._record_xmpp_error(repr(exc))
                self.log.exception("Unexpected XMPP session failure")
            if self.stop_event.is_set():
                break
            if time.monotonic() - started > 30.0:
                backoff = max(0.1, settings.reconnect_min)
            jitter = 0.85 + random.random() * 0.3
            wait_s = min(backoff, settings.reconnect_max) * jitter
            self.xmpp_status["reconnects"] = int(self.xmpp_status.get("reconnects", 0)) + 1
            self.log.info("Reconnecting to XMPP in %.1fs", wait_s)
            self._write_status()
            try:
                await asyncio.wait_for(self.stop_event.wait(), timeout=wait_s)
                break
            except asyncio.TimeoutError:
                pass
            backoff = min(max(0.1, backoff * 2.0), max(0.1, settings.reconnect_max))

    def _record_xmpp_error(self, message: str) -> None:
        self.xmpp_status["last_error"] = message
        self.xmpp_status["last_disconnected_at"] = iso_now()
        self._write_status()

    # -- worker -----------------------------------------------------------
    async def _worker_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                incoming = await asyncio.wait_for(self.queue.get(), timeout=0.25)
            except asyncio.TimeoutError:
                continue
            try:
                await self._process_candidate(incoming)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                self.counters["errors"] += 1
                self.log.exception("Unhandled error while processing a chat turn")
                self._write_status()
            finally:
                self.queue.task_done()

    def _gpu_blocked(self) -> bool:
        return (not self.settings.mock) and gpu_lock_present(self.settings.gpu_lock)

    def _note_gpu_block(self, incoming: Incoming) -> None:
        self.counters["ignored_gpu_lock"] += 1
        self.log.info(
            "Skipping model request for %s in %s: GPU benchmark lock %s exists",
            incoming.sender,
            incoming.conversation,
            self.settings.gpu_lock,
        )
        self._write_status()

    async def _process_candidate(self, incoming: Incoming) -> None:
        settings = self.settings
        now = time.monotonic()
        if now - incoming.received_at > settings.max_message_age:
            self.counters["ignored_stale"] += 1
            self.log.info("Dropping stale trigger from %s (%.0fs old)", incoming.sender, now - incoming.received_at)
            return
        if self._gpu_blocked():
            self._note_gpu_block(incoming)
            return

        # Space replies globally (also bounds a bot ping-pong).
        wait_s = settings.min_reply_interval - (time.monotonic() - self.last_reply_at)
        if self.last_reply_at and wait_s > 0:
            if wait_s > settings.max_message_age:
                self.counters["ignored_rate_limit"] += 1
                return
            await self._sleep_or_stop(wait_s)
            if self.stop_event.is_set():
                return
            if time.monotonic() - incoming.received_at > settings.max_message_age:
                self.counters["ignored_stale"] += 1
                return

        if not await self._wait_until_ready(timeout=max(1.0, min(settings.connect_timeout, settings.max_message_age))):
            self.counters["send_failures"] += 1
            self.log.info("Dropping trigger from %s: XMPP session not ready", incoming.sender)
            return

        if self._gpu_blocked():
            self._note_gpu_block(incoming)
            return

        if not self._sender_loop_guard_ok(incoming):
            self.counters["ignored_loop_guard"] += 1
            self.log.warning(
                "Loop guard: too many replies to %s in %s within %.0fs; skipping",
                incoming.sender,
                incoming.conversation,
                settings.sender_window,
            )
            return

        state = self._ensure_state(incoming.kind, incoming.conversation)
        if not state.has_key(incoming.key):
            # The state may have been reset on a previous context overflow while
            # this trigger waited in the queue; re-add the triggering message.
            state.add(
                role="user",
                sender=incoming.sender,
                content=incoming.body,
                ts=incoming.received_wall,
                key=incoming.key,
            )

        messages, prompt_est = self._build_prompt(state, incoming.kind)
        result: Optional[ModelResult] = None
        context_retried = False
        retries_left = max(0, settings.max_model_retries)

        while True:
            if self._gpu_blocked():
                self._note_gpu_block(incoming)
                return
            self.counters["model_requests"] += 1
            try:
                result = await self._call_model(messages)
                break
            except ModelError as exc:
                self.counters["model_errors"] += 1
                self.last_model_error = str(exc)
                self.log.warning(
                    "Model request failed for %s in %s: %s",
                    incoming.sender,
                    incoming.conversation,
                    exc,
                )
                if exc.context_overflow and not context_retried:
                    context_retried = True
                    self.counters["context_resets"] += 1
                    self.log.warning("Context overflow reported by server; resetting %s context and retrying once", incoming.conversation)
                    state.reset_to(
                        role="user",
                        sender=incoming.sender,
                        content=incoming.body,
                        ts=incoming.received_wall,
                        key=incoming.key,
                    )
                    messages, prompt_est = self._build_prompt(state, incoming.kind)
                    continue
                if exc.retryable and retries_left > 0:
                    retries_left -= 1
                    self.log.info("Retrying model request after retryable error (retries left=%d)", retries_left)
                    await self._sleep_or_stop(1.0 + 0.5 * (settings.max_model_retries - retries_left))
                    if self.stop_event.is_set():
                        return
                    continue
                self._write_status()
                await self._maybe_send_error(incoming)
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - protect the worker
                self.counters["model_errors"] += 1
                self.last_model_error = repr(exc)
                self.log.exception(
                    "Unexpected model client error for %s in %s",
                    incoming.sender,
                    incoming.conversation,
                )
                self._write_status()
                await self._maybe_send_error(incoming)
                return

        if result is None:
            return

        self.last_model = {
            "at": iso_now(),
            **result.to_dict(),
        }
        reply = self._clean_reply(result.content)
        if not reply:
            self.counters["ignored_empty_reply"] += 1
            self.last_model["empty_reply"] = True
            self.log.warning(
                "Model returned no visible content for %s (finish=%s, reasoning_tokens=%d)",
                incoming.conversation,
                result.finish_reason,
                result.reasoning_tokens,
            )
            self._write_status()
            return

        # Guard against a bot ping-pong: suppress an identical reply only when
        # the new trigger is also a verbatim repeat of the trigger that
        # produced that reply.  A different question that legitimately yields
        # the same text (e.g. "repeat what you said") must still be sent.
        previous, previous_trigger = state.last_assistant_and_trigger()
        if (
            previous
            and previous_trigger
            and self._norm_for_dup(previous) == self._norm_for_dup(reply)
            and self._norm_for_dup(previous_trigger) == self._norm_for_dup(incoming.body)
        ):
            self.counters["ignored_duplicate_reply"] += 1
            self.log.info(
                "Not sending reply to %s: identical reply to a repeated trigger",
                incoming.sender,
            )
            return

        outgoing = reply
        if settings.reply_prefix and incoming.kind == "room":
            if not outgoing.lower().startswith("@" + incoming.sender.lower()):
                outgoing = f"@{incoming.sender}: {outgoing}"

        if settings.dry_run:
            sent = True
            self.counters["replies_simulated"] += 1
            self.log.info(
                "[dry-run] would reply in %s to %s: %s",
                incoming.conversation,
                incoming.sender,
                outgoing.replace("\n", " ")[:300],
            )
        else:
            sent = await self._send_text(incoming.kind, incoming.conversation, outgoing)
            if not sent:
                self.counters["send_failures"] += 1
                self.log.warning(
                    "Could not send reply for %s in %s (XMPP disconnected?)",
                    incoming.sender,
                    incoming.conversation,
                )
                self._write_status()
                return
            self.counters["replies_sent"] += 1

        state.add(
            role="assistant",
            sender=self.identity,
            content=reply,
            ts=iso_now(),
            key=f"reply:{incoming.key}",
        )
        self._record_reply(incoming)
        self.log.info(
            "Replied to %s in %s: prompt=%d completion=%d ttft=%.3fs decode=%.3fs "
            "decode_tps=%.1f chars=%d finish=%s trigger=%s%s",
            incoming.sender,
            incoming.conversation,
            result.prompt_tokens,
            result.completion_tokens,
            result.ttft_s,
            result.decode_s,
            result.decode_tps,
            len(outgoing),
            result.finish_reason,
            incoming.trigger_reason,
            " (dry-run)" if settings.dry_run else "",
        )
        self._write_status()

    async def _call_model(self, messages: list[dict[str, Any]]) -> ModelResult:
        """Single place that marks a request in flight for status/acceptance."""
        settings = self.settings
        self.model_in_flight = True
        try:
            return await self.model.complete(
                messages,
                max_tokens=settings.max_output_tokens,
                temperature=settings.temperature,
                top_p=settings.top_p,
            )
        finally:
            self.model_in_flight = False

    def _clean_reply(self, text: str) -> str:
        text = str(text or "").strip()
        prefix = re.compile(
            rf"^\s*@?{re.escape(self.identity)}\s*[:：]\s*", re.IGNORECASE
        )
        text = prefix.sub("", text)
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = text.strip()
        cap = int(self.settings.max_outbound_chars)
        if cap > 0 and len(text) > cap:
            original = len(text)
            text = text[: cap - 1].rstrip() + "…"
            self.counters["outbound_clips"] += 1
            self.log.warning(
                "Outbound reply clipped: %d -> %d chars (max-outbound-chars=%d)",
                original,
                len(text),
                cap,
            )
        return text

    @staticmethod
    def _norm_for_dup(text: str) -> str:
        return re.sub(r"\s+", " ", text.lower()).strip()

    async def _maybe_send_error(self, incoming: Incoming) -> None:
        if not self.settings.error_reply or self.settings.dry_run:
            return
        if time.monotonic() - incoming.received_at > self.settings.max_message_age:
            return
        if not await self._wait_until_ready(timeout=10.0):
            return
        text = "My local model request failed; I'll stay quiet until it recovers."
        if await self._send_text(incoming.kind, incoming.conversation, text):
            self.log.info("Sent short error reply to %s in %s", incoming.sender, incoming.conversation)
            self._record_reply(incoming)

    # -- sending ----------------------------------------------------------
    async def _send_text(self, kind: str, conversation: str, text: str) -> bool:
        if self.settings.dry_run:
            return True
        if not await self._wait_until_ready(timeout=10.0):
            return False
        client = self.client
        token = self.session_token
        if client is None or token is None or not client.is_connected():
            return False
        sent_id = f"qwen-{secrets.token_hex(6)}"
        try:
            if kind == "room":
                ev = asyncio.Event()
                self.delivery_events[sent_id] = ev
                try:
                    msg = client.make_message(
                        mto=JID(conversation), mbody=text, mtype="groupchat"
                    )
                    msg["id"] = sent_id
                    msg.send()
                    try:
                        await asyncio.wait_for(ev.wait(), timeout=5.0)
                    except asyncio.TimeoutError:
                        self.log.warning(
                            "No MUC echo for sent message id=%s in %s within 5s; assuming sent",
                            sent_id,
                            conversation,
                        )
                        return client.is_connected()
                finally:
                    self.delivery_events.pop(sent_id, None)
                return True
            # 1:1 message.  No MUC echo; give the socket a moment to flush.
            msg = client.make_message(mto=JID(conversation), mbody=text, mtype="chat")
            msg["id"] = sent_id
            msg.send()
            await asyncio.sleep(0.05)
            return client.is_connected()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            self.log.exception("Failed to send XMPP message to %s %s", kind, conversation)
            return False

    # -- status / health --------------------------------------------------
    def _snapshot(self) -> dict[str, Any]:
        settings = self.settings
        client_connected = bool(self.client is not None and self.client.is_connected())
        rooms = {}
        for room in settings.rooms:
            state = self.states.get(self._state_key("room", room))
            room_info = dict(self.xmpp_status.get("rooms", {}).get(room, {}))
            room_info["joined"] = room in self.joined_rooms
            room_info["context_messages"] = len(state.messages) if state else 0
            rooms[room] = room_info
        dm_contexts = {
            state.conversation: len(state.messages)
            for state in self.states.values()
            if state.kind == "dm" and state.messages
        }
        return {
            "schema": 1,
            "version": VERSION,
            "identity": self.identity,
            "jid": self.jid,
            "mode": "mock" if settings.mock else "real",
            "dry_run": bool(settings.dry_run),
            "pid": os.getpid(),
            "started_at": self.started_iso,
            "updated_at": iso_now(),
            "uptime_s": round(time.time() - self.started_wall, 1),
            "stopped": bool(self._stopping or self.stop_event.is_set()),
            "xmpp": {
                "host": settings.xmpp_host,
                "port": settings.xmpp_port,
                "connected": client_connected,
                "ready": bool(self.ready_event.is_set()),
                "rooms": rooms,
                "dm_contexts": dm_contexts,
                "reconnects": int(self.xmpp_status.get("reconnects", 0)),
                "last_connected_at": self.xmpp_status.get("last_connected_at"),
                "last_disconnected_at": self.xmpp_status.get("last_disconnected_at"),
                "last_disconnect_reason": self.xmpp_status.get("last_disconnect_reason"),
                "last_error": self.xmpp_status.get("last_error"),
            },
            "model": {
                "url": settings.model_url,
                "model": settings.model_name,
                "mock": bool(settings.mock),
                "api_key_set": bool(settings.api_key),
                "in_flight": bool(self.model_in_flight),
                "requests": self.counters["model_requests"],
                "errors": self.counters["model_errors"],
                "context_resets": self.counters["context_resets"],
                "last": self.last_model,
                "last_error": self.last_model_error,
            },
            "chat": {
                "queued": self.queue.qsize(),
                "counters": dict(self.counters),
                "last_reply_at": self.last_reply_iso,
                "last_trigger": self.last_trigger,
                "last_reply_excerpt": (
                    self._last_reply_excerpt()
                ),
            },
            "config": {
                "rooms": list(settings.rooms),
                "dm_enabled": bool(settings.dm_enabled),
                "triggers": list(settings.triggers),
                "ignore_senders": list(settings.ignore_senders),
                "max_prompt_tokens": settings.max_prompt_tokens,
                "max_output_tokens": settings.max_output_tokens,
                "max_context_messages": settings.max_context_messages,
                "max_message_chars": settings.max_message_chars,
                "max_outbound_chars": settings.max_outbound_chars,
                "preserve_user_turns": settings.preserve_user_turns,
                "catchup_messages": settings.catchup_messages,
                "max_replies_per_sender": settings.max_replies_per_sender,
                "sender_window": settings.sender_window,
                "min_reply_interval": settings.min_reply_interval,
                "max_message_age": settings.max_message_age,
                "gpu_lock": str(settings.gpu_lock),
                "persona": settings.persona,
                "persona_model": settings.persona_model,
                "accounts_file": str(settings.accounts_file),
                "state_dir": str(settings.state_dir),
                "reply_prefix": bool(settings.reply_prefix),
                "error_reply": bool(settings.error_reply),
                "enable_thinking": bool(settings.enable_thinking),
            },
        }

    def _last_reply_excerpt(self) -> Optional[str]:
        # Not storing full replies in status; reconstruct from last assistant
        # message of the conversation named in last_trigger when possible.
        if not self.last_trigger:
            return None
        state = self.states.get(
            self._state_key(str(self.last_trigger.get("kind")), str(self.last_trigger.get("conversation")))
        )
        if state is None or not state.messages:
            return None
        for msg in reversed(state.messages):
            if msg.role == "assistant":
                return " ".join(msg.content.split())[:160]
        return None

    def _write_status(self) -> None:
        try:
            self.settings.state_dir.mkdir(parents=True, exist_ok=True)
            path = status_path_for(self.settings)
            tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
            tmp.write_text(
                json.dumps(self._snapshot(), ensure_ascii=False, indent=2, sort_keys=True)
                + "\n"
            )
            with contextlib.suppress(OSError):
                os.chmod(tmp, 0o600)
            tmp.replace(path)
            if self._status_error_logged:
                self.log.info("Status file writes recovered")
            self._status_error_logged = False
        except Exception as exc:  # noqa: BLE001 - never let status I/O kill the bridge
            if not self._status_error_logged:
                self.log.warning("Could not write status file %s: %s", status_path_for(self.settings), exc)
            self._status_error_logged = True

    async def _heartbeat_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                await asyncio.wait_for(self.stop_event.wait(), timeout=self.settings.status_interval)
                break
            except asyncio.TimeoutError:
                self._write_status()

    # -- process lock / lifecycle ----------------------------------------
    def _acquire_process_lock(self) -> None:
        self.settings.state_dir.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(self.settings.state_dir, 0o700)
        path = pid_lock_path_for(self.settings)
        fh = open(path, "a+")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            fh.close()
            raise RuntimeError(
                f"another bridge instance for {self.identity!r} already holds {path}"
            ) from exc
        fh.seek(0)
        fh.truncate()
        fh.write(f"{os.getpid()}\n")
        fh.flush()
        with contextlib.suppress(OSError):
            os.chmod(path, 0o600)
        self._lock_fh = fh

    def _release_process_lock(self) -> None:
        if self._lock_fh is not None:
            with contextlib.suppress(Exception):
                fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_UN)
            with contextlib.suppress(Exception):
                self._lock_fh.close()
            self._lock_fh = None

    def request_stop(self, signame: str) -> None:
        if not self.stop_event.is_set():
            self.log.info("Received %s; shutting down", signame)
            self.stop_event.set()

    def _install_signal_handlers(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self.request_stop, sig.name)
            except (NotImplementedError, RuntimeError):
                pass

    async def run(self) -> None:
        self._acquire_process_lock()
        try:
            self._write_status()
            self.worker_task = asyncio.create_task(self._worker_loop(), name="qwen-bridge-worker")
            self.heartbeat_task = asyncio.create_task(self._heartbeat_loop(), name="qwen-bridge-heartbeat")
            self._install_signal_handlers()
            await self._session_loop()
        finally:
            self._stopping = True
            self.stop_event.set()
            if self.worker_task is not None:
                # Give an in-flight turn a brief chance to finish, then cancel
                # (closing the aiohttp request and releasing the server slot).
                try:
                    await asyncio.wait_for(asyncio.shield(self.worker_task), timeout=5.0)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    self.worker_task.cancel()
                except Exception:  # noqa: BLE001
                    pass
                await asyncio.gather(self.worker_task, return_exceptions=True)
            if self.heartbeat_task is not None:
                self.heartbeat_task.cancel()
                await asyncio.gather(self.heartbeat_task, return_exceptions=True)
            with contextlib.suppress(Exception):
                await self.model.close()
            self.ready_event.clear()
            self.xmpp_status["last_disconnected_at"] = iso_now()
            self._write_status()
            self._release_process_lock()
            self.log.info("Bridge stopped")


# --- CLI -------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bridge.py",
        description="Local Qwen XMPP chat participant bridge (dry-run/mock capable).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Safety: the bridge never calls the model while the GPU benchmark lock "
            f"exists (default {DEFAULT_GPU_LOCK}).  Use --mock for a zero-GPU dry run. "
            "See README.md for deployment and self-test instructions."
        ),
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")

    g = p.add_argument_group("XMPP")
    g.add_argument("--identity", default=env_str("BRIDGE_IDENTITY", "qwen"),
                   help="XMPP localpart (not lead/codex/reserved; default qwen)")
    g.add_argument("--room", action="append", dest="rooms", default=None, metavar="ROOM",
                   help="MUC room (repeatable); defaults to BRIDGE_ROOMS or 'general'")
    g.add_argument("--trigger", "--triggers", action="append", dest="triggers", default=None,
                   metavar="PHRASE",
                   help="extra addressed trigger phrase (repeatable); defaults to BRIDGE_TRIGGERS")
    g.add_argument("--ignore-sender", action="append", dest="ignore_senders", default=None,
                   metavar="NAME_OR_JID", help="sender to ignore (repeatable)")
    g.add_argument("--dm", action=argparse.BooleanOptionalAction, default=env_bool("BRIDGE_DM", True),
                   help="answer 1:1 DMs (--no-dm disables)")
    g.add_argument("--host", default=env_str("AGENT_XMPP_HOST", DEFAULT_XMPP_HOST))
    g.add_argument("--port", type=int, default=env_int("AGENT_XMPP_PORT", DEFAULT_XMPP_PORT))
    g.add_argument("--domain", default=env_str("AGENT_XMPP_DOMAIN", DEFAULT_DOMAIN))
    g.add_argument("--muc-domain", default=env_str("AGENT_XMPP_MUC_DOMAIN", "conference." + env_str("AGENT_XMPP_DOMAIN", DEFAULT_DOMAIN)))
    g.add_argument("--accounts-file", default=str(default_accounts_file()),
                   help="agent-xmpp accounts.json (shared credentials store)")
    g.add_argument("--force-reserved-identity", action="store_true",
                   help="allow an identity reserved for another agent (dangerous)")
    g.add_argument("--connect-timeout", type=float,
                   default=env_float("BRIDGE_XMPP_CONNECT_TIMEOUT", 20.0))
    g.add_argument("--reconnect-min", type=float, default=env_float("BRIDGE_RECONNECT_MIN", 2.0))
    g.add_argument("--reconnect-max", type=float, default=env_float("BRIDGE_RECONNECT_MAX", 60.0))

    m = p.add_argument_group("Model")
    m.add_argument("--model-url", default=env_str("BRIDGE_MODEL_URL", DEFAULT_MODEL_URL))
    m.add_argument("--model", default=env_str("BRIDGE_MODEL", DEFAULT_MODEL))
    m.add_argument("--persona-model", default=env_str("BRIDGE_PERSONA_MODEL", ""),
                   help="model description used in the system prompt (default: --model alias)")
    m.add_argument("--persona", default=env_str("BRIDGE_PERSONA", ""),
                   help="full persona phrase, e.g. 'a local Qwen3.5-4B assistant owned by the fleet' "
                        "(overrides --persona-model in the system prompt)")
    m.add_argument("--api-key", default=env_str("BRIDGE_API_KEY", ""))
    m.add_argument("--model-timeout", type=float, default=env_float("BRIDGE_MODEL_TIMEOUT", 120.0))
    m.add_argument("--max-output-tokens", type=int, default=env_int("BRIDGE_MAX_OUTPUT_TOKENS", 256))
    m.add_argument("--max-reply-words", type=int, default=env_int("BRIDGE_MAX_REPLY_WORDS", 0),
                   help="soft word cap mentioned in the system prompt; 0 = no explicit cap")
    m.add_argument("--temperature", type=float, default=env_float("BRIDGE_TEMPERATURE", 0.5))
    m.add_argument("--top-p", type=float, default=env_float("BRIDGE_TOP_P", 0.9))
    m.add_argument("--thinking", action=argparse.BooleanOptionalAction,
                   default=env_bool("BRIDGE_THINKING", False),
                   help="enable Qwen thinking/reasoning (default off for short chat)")
    m.add_argument("--max-prompt-tokens", type=int, default=env_int("BRIDGE_MAX_PROMPT_TOKENS", 1400),
                   help="conservative prompt-token budget (<=1600)")
    m.add_argument("--preserve-user-turns", action=argparse.BooleanOptionalAction,
                   default=env_bool("BRIDGE_PRESERVE_USER_TURNS", False),
                   help="trial: when over budget, keep user turns and trim/drop older "
                        "assistant replies first")
    m.add_argument("--max-context-messages", type=int, default=env_int("BRIDGE_MAX_CONTEXT_MESSAGES", 12))
    m.add_argument("--max-message-chars", type=int, default=env_int("BRIDGE_MAX_MESSAGE_CHARS", 500))
    m.add_argument("--max-outbound-chars", type=int,
                   default=env_int("BRIDGE_MAX_OUTBOUND_CHARS", 2000),
                   help="hard character cap on a reply before sending (0 = no hard clip; "
                        "clips are logged and counted)")
    m.add_argument("--catchup-messages", type=int, default=env_int("BRIDGE_CATCHUP_MESSAGES", 20))
    m.add_argument("--max-model-retries", type=int, default=env_int("BRIDGE_MAX_MODEL_RETRIES", 1),
                   help="retries for retryable HTTP errors (429/502/503/504)")

    b = p.add_argument_group("Behaviour / safety")
    b.add_argument("--mock", action="store_true", default=env_bool("BRIDGE_MOCK", False),
                   help="use deterministic mock model (never connects to --model-url)")
    b.add_argument("--dry-run", action="store_true", default=env_bool("BRIDGE_DRY_RUN", False),
                   help="never send XMPP messages; log would-be replies")
    b.add_argument("--min-reply-interval", type=float,
                   default=env_float("BRIDGE_MIN_REPLY_INTERVAL", 2.0))
    b.add_argument("--max-message-age", type=float, default=env_float("BRIDGE_MAX_MESSAGE_AGE", 120.0))
    b.add_argument("--max-replies-per-sender", type=int,
                   default=env_int("BRIDGE_MAX_REPLIES_PER_SENDER", 12))
    b.add_argument("--sender-window", type=float, default=env_float("BRIDGE_SENDER_WINDOW", 300.0))
    b.add_argument("--max-queue", type=int, default=env_int("BRIDGE_MAX_QUEUE", 32))
    b.add_argument("--reply-prefix", action="store_true", default=env_bool("BRIDGE_REPLY_PREFIX", False),
                   help="prefix room replies with '@sender:' (off reduces bot ping-pong)")
    b.add_argument("--error-reply", action="store_true", default=env_bool("BRIDGE_ERROR_REPLY", False),
                   help="send a short error when the model fails (default silent)")
    b.add_argument("--gpu-lock", default=env_str("BRIDGE_GPU_LOCK", str(DEFAULT_GPU_LOCK)))
    b.add_argument("--state-dir", default=env_str("BRIDGE_STATE_DIR", str(DEFAULT_STATE_DIR)))
    b.add_argument("--status-interval", type=float, default=env_float("BRIDGE_STATUS_INTERVAL", 5.0))
    b.add_argument("--health-max-age", type=float, default=env_float("BRIDGE_HEALTH_MAX_AGE", 30.0))
    b.add_argument("--mock-ttft", type=float, default=env_float("BRIDGE_MOCK_TTFT", 0.01))
    b.add_argument("--mock-token-rate", type=float, default=env_float("BRIDGE_MOCK_TOKEN_RATE", 200.0))

    c = p.add_argument_group("Status")
    c.add_argument("--print-status", action="store_true", help="print status JSON and exit")
    c.add_argument("--check-health", action="store_true",
                   help="exit 0 iff status file is fresh, ready and PID is alive")
    c.add_argument("--log-level", default=env_str("BRIDGE_LOG_LEVEL", "INFO"),
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return p


def _load_status(settings: Settings) -> Optional[dict[str, Any]]:
    path = status_path_for(settings)
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except Exception as exc:  # noqa: BLE001
        log.error("Could not read status file %s: %s", path, exc)
        return None


def print_status(settings: Settings) -> int:
    status = _load_status(settings)
    if status is None:
        log.error("No status file at %s", status_path_for(settings))
        return 1
    print(json.dumps(status, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def check_health(settings: Settings) -> int:
    status = _load_status(settings)
    reasons: list[str] = []
    if status is None:
        reasons.append(f"missing status file {status_path_for(settings)}")
    else:
        if status.get("stopped"):
            reasons.append("status says stopped")
        updated = parse_iso(str(status.get("updated_at") or ""))
        if updated is None:
            reasons.append("status has no valid updated_at")
        else:
            age = (datetime.now(timezone.utc) - updated).total_seconds()
            if age > settings.health_max_age:
                reasons.append(f"status file stale ({age:.0f}s > {settings.health_max_age:.0f}s)")
        xmpp = status.get("xmpp") or {}
        if not xmpp.get("connected"):
            reasons.append("XMPP not connected")
        if not xmpp.get("ready"):
            reasons.append("XMPP session not ready (not joined+seeded)")
        pid = status.get("pid")
        if not isinstance(pid, int) or pid <= 0:
            reasons.append("no valid pid in status")
        else:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                reasons.append(f"process {pid} is not running")
            except PermissionError:
                pass
            except OSError as exc:
                reasons.append(f"cannot check pid {pid}: {exc}")
    if reasons:
        print("UNHEALTHY: " + "; ".join(reasons))
        return 1
    print(
        "HEALTHY: identity={} jid={} ready={} updated_at={} pid={}".format(
            status.get("identity"),
            status.get("jid"),
            (status.get("xmpp") or {}).get("ready"),
            status.get("updated_at"),
            status.get("pid"),
        )
    )
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # Print/health modes don't need logging setup beyond stderr defaults.
    if not args.print_status and not args.check_health:
        setup_logging(args.log_level)
    else:
        setup_logging("WARNING")
    try:
        settings = make_settings(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.print_status:
        return print_status(settings)
    if args.check_health:
        return check_health(settings)
    try:
        asyncio.run(Bridge(settings).run())
    except KeyboardInterrupt:
        return 130
    except RuntimeError as exc:
        log.error("%s", exc)
        return 1
    except Exception:  # noqa: BLE001
        log.exception("Bridge failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
