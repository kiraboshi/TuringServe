"""Exercise TuringServe through its loopback HTTP interface using stdlib Python."""
import argparse
import json
import os
from urllib import error, request


def check(port=1235, base_url=None, api_key=None):
    base = (base_url or f"http://127.0.0.1:{port}").rstrip("/")

    def fetch(path, body=None, headers=None, auth=True):
        data = json.dumps(body).encode() if body is not None else None
        hdrs = dict(headers or {})
        if body is not None and not any(k.lower() == "content-type" for k in hdrs):
            hdrs["Content-Type"] = "application/json"
        if auth and api_key:
            hdrs["Authorization"] = f"Bearer {api_key}"
        req = request.Request(base + path, data, hdrs)
        return request.urlopen(req, timeout=120)

    def read(path, body=None, auth=True):
        with fetch(path, body, auth=auth) as response:
            return json.load(response)

    def expect_status(path, expected, body=None, auth=False):
        try:
            with fetch(path, body, auth=auth) as response:
                code = response.status
        except error.HTTPError as exc:
            code = exc.code
        assert code == expected, f"{path}: expected HTTP {expected}, got {code}"

    with fetch("/health", auth=False) as health:
        assert health.status == 200
        assert health.headers.get("X-Content-Type-Options") == "nosniff"
        assert json.load(health)["status"] == "ok"

    model = read("/v1/models", auth=False)["data"][0]["id"]
    print(f"Ready: {model}")
    try:
        fetch("/v1/models", headers={"Origin": "https://example.invalid"}, auth=False)
    except error.HTTPError as exc:
        assert exc.code == 403
    else:
        raise AssertionError("Unexpected cross-origin access")

    try:
        with fetch("/", auth=False) as root:
            ctype = root.headers.get("Content-Type", "")
            if root.status == 200 and ctype.startswith("text/html"):
                assert root.headers.get("X-Content-Type-Options") == "nosniff"
                csp = root.headers.get("Content-Security-Policy", "")
                assert csp, "Missing Content-Security-Policy on HTML response"
                root.read()
    except error.HTTPError as exc:
        if exc.code != 404:
            raise

    system = read("/api/system")
    ram = system["ram"]
    if ram["available"]:
        assert ram["total_bytes"] > 0
        assert ram["used_bytes"] + ram["avail_bytes"] == ram["total_bytes"]
        assert 0 <= ram["load_pct"] <= 100
    system_cfg = system["config"]
    lab_expected = system_cfg.get("lab_enabled", True)

    if api_key:
        chat_body = {"model": model, "max_tokens": 1,
                     "messages": [{"role": "user", "content": "hi"}]}
        expect_status("/v1/lab/state", 401)
        expect_status("/api/system", 401)
        expect_status("/v1/chat/completions", 401, body=chat_body)
        assert read("/api/system")["config"]
        print("Auth enabled checks passed: unauthenticated requests get 401; public endpoints and / open.")

    try:
        info = read("/v1/lab/info")
        assert info and lab_expected, f"Unexpected lab state: lab_expected={lab_expected}"
        read("/v1/lab/state")
        print("Lab endpoints reachable.")
    except error.HTTPError as exc:
        if exc.code == 404 and not lab_expected:
            print("Lab endpoints disabled (HTTP 404); skipping lab checks.")
        else:
            raise

    tokens = read("/tokenize", {"content": "Test 123"})["tokens"]
    assert read("/detokenize", {"tokens": tokens})["content"] == "Test 123"
    chat = {"model": model, "temperature": 0, "max_tokens": 16,
            "messages": [{"role": "user", "content": "Reply with just the word hello."}]}
    answer = read("/v1/chat/completions", chat)
    assert answer["usage"]["completion_tokens"] > 0
    message = answer["choices"][0]["message"]
    assert message["role"] == "assistant" and message["content"].strip(), message
    print("Chat:", message["content"])
    chunks = []
    with fetch("/v1/chat/completions", dict(chat, stream=True)) as response:
        assert response.headers.get_content_type() == "text/event-stream"
        for line in response:
            if not line.startswith(b"data: "):
                continue
            event = line[6:].strip()
            if event == b"[DONE]":
                break
            for choice in json.loads(event)["choices"]:
                chunks.append(choice["delta"].get("content") or "")
        else:
            raise AssertionError("Missing end-of-stream marker")
    assert "".join(chunks).strip()
    result = read("/v1/completions", {"model": model, "prompt": "One, two,", "max_tokens": 4, "temperature": 0})
    assert result["choices"][0]["text"]
    response = read("/v1/responses", {"model": model, "input": "Say hello.", "max_output_tokens": 16,
                                      "temperature": 0})
    assert response["object"] == "response" and response["output"]
    with fetch("/metrics") as metrics:
        assert metrics.status == 200 and metrics.read().strip()
    print("Health, discovery, origin check, tokenization, chat, streaming, completion, Responses and metrics passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=1235)
    parser.add_argument("--base-url", default=None, help="Override full server base URL (defaults to http://127.0.0.1:PORT)")
    parser.add_argument("--api-key", default=os.environ.get("TURINGSERVE_API_KEY"),
                        help="API key (Bearer token); defaults to TURINGSERVE_API_KEY env var")
    args = parser.parse_args()
    check(args.port, base_url=args.base_url, api_key=args.api_key)
