"""Portable loopback contract fixture. No supervisor or live configuration."""
import secrets
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import Mock

from nap_transport import request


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
