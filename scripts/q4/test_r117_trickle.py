"""Additional offline test of the frozen R117 transport. No TCP listener."""
import http.client
import signal
import socket
import threading
import time
import unittest
from unittest.mock import patch

from r117_transport import request


class Trickle(unittest.TestCase):
    def test_partial_headers_never_extend_deadline(self):
        a,b=socket.socketpair()
        stop=threading.Event()
        writes=[]
        posts=[]
        def serve():
            with b:
                b.settimeout(2)
                data=b''
                while not data.endswith(b'{}'):
                    chunk=b.recv(4096)
                    if not chunk:return
                    data+=chunk
                b.sendall(b'HTTP/1.1 200 OK\r\nConnection: close\r\nX-Test: ')
                for _ in range(24):
                    if stop.wait(.55):return
                    b.sendall(b'a')
                    writes.append(time.monotonic())
                b.sendall(b'\r\nContent-Type: text/event-stream\r\n\r\n')
        def connect(conn):
            a.settimeout(conn.timeout)
            conn.sock=a
        thread=threading.Thread(target=serve,daemon=True)
        old=signal.getsignal(signal.SIGALRM)
        thread.start()
        try:
            with patch.object(http.client.HTTPConnection,'connect',connect):
                with self.assertRaisesRegex(TimeoutError,'SSE headers exceeded'):
                    with request(1,'fixture',{},lambda:None,lambda:posts.append(time.monotonic())):
                        self.fail('incomplete headers accepted')
            elapsed=time.monotonic()-posts[0]
            self.assertEqual(len(posts),1)
            self.assertTrue(9.9<elapsed<10.8)
            self.assertGreater(writes[-1]-posts[0],9)
            self.assertLess(max(y-x for x,y in zip(posts+writes,writes)),2)
            self.assertEqual(a.fileno(),-1)
            self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0],0)
            self.assertEqual(signal.getsignal(signal.SIGALRM),old)
            print(len(writes),'partial writes, abort after',round(elapsed,3),'s')
        finally:
            stop.set()
            thread.join(2)
            a.close()
            self.assertFalse(thread.is_alive())
