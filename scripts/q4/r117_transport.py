"""Authenticated loopback SSE transport. Caller owns listener and process checks."""
import http.client
import json
import signal
import time
from contextlib import contextmanager


def expired(*_):
    raise TimeoutError("SSE headers exceeded 10 seconds")


def headers(conn):
    # The supervised client's main thread owns this timer. Bound the full
    # header interval even if a peer trickles bytes. Never extend the parent.
    if signal.getitimer(signal.ITIMER_REAL)[0]:
        raise RuntimeError("existing timer")
    sock = conn.sock
    old = signal.signal(signal.SIGALRM, expired)
    response = None
    try:
        start = time.monotonic()
        signal.setitimer(signal.ITIMER_REAL, 10)
        sock.settimeout(10)
        response = conn.getresponse()
        sock.settimeout(5)
        if time.monotonic() - start >= 10:
            expired()
        return response
    except BaseException:
        if response is not None:
            response.close()
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


@contextmanager
def request(port, credential, payload, verify, dispatched):
    if not isinstance(credential, str) or not credential or not credential.isascii() or any(
            not 33 <= ord(ch) <= 126 for ch in credential):
        raise ValueError("invalid credential")
    body = json.dumps(payload, allow_nan=False).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.connect()
        verify()
        conn.request("POST", "/v1/chat/completions", body,
                     {"Authorization": "Bearer " + credential, "Content-Type": "application/json"})
        dispatched()
        with headers(conn) as response:
            if response.status != 200 or response.headers.get_content_type() != "text/event-stream":
                raise ValueError("unexpected SSE response")
            yield response
    finally:
        conn.close()
