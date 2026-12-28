# R117 streaming transport tests

Run from the repository root with Python 3.11 or later on Linux.

```sh
python3 -B -m unittest discover -v -s scripts/q4 -p 'test_r117*.py'
```

The five tests take about 31 seconds. They exercise Python HTTP over local socket pairs with a synthetic peer. They never bind a TCP port, contact a model, or use a board credential.

For the 80-row experiment, both hint settings use the same limits. Connect and write retain five-second socket timeouts. After dispatch, a ten-second real-time alarm bounds the entire response-header wait, including partial reads. The client keeps a reference to the original socket so it can restore five-second stream reads even if the connection object detaches the socket on a close response.

The tests cover headers arriving after 5.25 seconds, a partial status followed by silence, periodic header bytes every 550 ms, a stalled body with a close response, and signal cancellation. Each test checks a single dispatch and cleanup. The transport requires a dedicated main thread with an unused real-time interval timer. It does not implement the external supervisor, sensor watchdog or client and series deadlines.

A first visible token can arrive after the headers. First-content latency alone cannot establish when a header timeout would have fired.
