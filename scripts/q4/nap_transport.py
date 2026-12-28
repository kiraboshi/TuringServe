"""Authenticated loopback POST. No redirects, retries or service management."""
import http.client
import json
from contextlib import contextmanager


@contextmanager
def request(port, credential, payload, verify, dispatched, timeout=5):
    if not isinstance(credential, str) or not credential or not credential.isascii() or any(
            not 33 <= ord(ch) <= 126 for ch in credential):
        raise ValueError("invalid credential")
    body = json.dumps(payload, allow_nan=False).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.connect()
        verify()
        conn.request("POST", "/v1/chat/completions", body,
                     {"Authorization": "Bearer " + credential, "Content-Type": "application/json"})
        dispatched()
        with conn.getresponse() as response:
            if response.status != 200 or response.headers.get_content_type() != "text/event-stream":
                raise ValueError("unexpected SSE response")
            yield response
    finally:
        conn.close()
