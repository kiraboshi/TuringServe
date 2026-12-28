"""Real socket-pair HTTP, no TCP listener or external service."""
import http.client,signal,socket,threading,time,unittest
from unittest.mock import patch
from r117_transport import request

class Transport(unittest.TestCase):
    def exercise(self,case):
        a,b=socket.socketpair()
        done=threading.Event()
        posted=[]
        def server():
            with b:
                b.settimeout(2)
                data=b''
                while not data.endswith(b'{}'):
                    chunk=b.recv(4096)
                    if not chunk:return
                    data+=chunk
                if case=='delay':done.wait(5.25)
                if case in ('timeout','cancel'):
                    b.sendall(b'HTTP/1.1 200 OK\r\n')
                    done.wait(11)
                    return
                b.sendall(b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n')
                if case=='delay':b.sendall(b'data: [DONE]\n')
                done.wait(6)
        t=threading.Thread(target=server,daemon=True)
        t.start()
        def connect(conn):
            self.assertEqual(conn.timeout,5)
            a.settimeout(conn.timeout)
            conn.sock=a
        def sent():
            posted.append(a.gettimeout())
        old=signal.getsignal(signal.SIGALRM)
        try:
            with patch.object(http.client.HTTPConnection,'connect',connect):
                with request(1,'dummy',{},lambda:None,sent) as stream:
                    self.assertEqual(a.gettimeout(),5)
                    self.assertEqual(stream.readline(),b'data: [DONE]\n')
        finally:
            done.set()
            t.join(2)
            self.assertFalse(t.is_alive())
            self.assertEqual(posted,[5])
            self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0],0)
            self.assertEqual(signal.getsignal(signal.SIGALRM),old)
            self.assertEqual(a.fileno(),-1)

    def test_delayed_headers(self):
        start=time.monotonic()
        self.exercise('delay')
        self.assertGreater(time.monotonic()-start,5)

    def test_header_timeout(self):
        start=time.monotonic()
        with self.assertRaises(TimeoutError):self.exercise('timeout')
        self.assertTrue(9.9<time.monotonic()-start<10.8)

    def test_stream_stall(self):
        start=time.monotonic()
        with self.assertRaises(TimeoutError):self.exercise('stall')
        self.assertTrue(4.9<time.monotonic()-start<5.8)

    def test_cancel(self):
        old=signal.signal(signal.SIGUSR1,lambda *_: (_ for _ in ()).throw(InterruptedError('cancel')))
        timer=threading.Timer(.2,lambda:signal.pthread_kill(threading.main_thread().ident,signal.SIGUSR1))
        try:
            timer.start()
            with self.assertRaisesRegex(InterruptedError,'cancel'):self.exercise('cancel')
        finally:
            timer.cancel()
            timer.join()
            signal.signal(signal.SIGUSR1,old)
