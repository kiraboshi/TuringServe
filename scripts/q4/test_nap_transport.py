"""Portable loopback contract fixture. No supervisor or live configuration."""
import secrets
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import Mock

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


class Transport(unittest.TestCase):
    def setUp(self):
        self.key = secrets.token_hex(24)
        self.dispatch = Mock()
        self.received = []
        key, received = self.key, self.received

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                received.append(self.path)
                if self.headers.get("Authorization") != "Bearer " + key:
                    self.send_error(401)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b"data: [DONE]\n\n")

        server = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = server.server_port
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 1)
        self.addCleanup(server.shutdown)

    def test_authentication(self):
        with request(self.port, self.key, {}, Mock(), self.dispatch) as stream:
            self.assertEqual(stream.readline(), b"data: [DONE]\n")
        with self.assertRaises(ValueError):
            with request(self.port, "invalid", {}, Mock(), self.dispatch):
                self.fail()
        self.assertEqual(self.dispatch.call_count, 2)
        self.assertEqual(self.received, ["/v1/chat/completions"]*2)

    def test_failed_guard_sends_nothing(self):
        with self.assertRaises(ValueError):
            with request(self.port, self.key, {}, Mock(side_effect=ValueError), self.dispatch):
                self.fail()
        self.dispatch.assert_not_called()
        self.assertEqual(self.received, [])
