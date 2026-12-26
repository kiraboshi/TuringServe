"""Exercise TuringServe through its loopback HTTP interface using stdlib Python."""
import argparse
import json
from urllib import error, request


def check(port):
    base = f"http://127.0.0.1:{port}"

    def fetch(path, body=None, headers=None):
        data = json.dumps(body).encode() if body is not None else None
        req = request.Request(base + path, data, headers or {"Content-Type": "application/json"})
        return request.urlopen(req, timeout=120)

    def read(path, body=None):
        with fetch(path, body) as response:
            return json.load(response)

    assert read("/health")["status"] == "ok"
    model = read("/v1/models")["data"][0]["id"]
    print(f"Ready: {model}")
    try:
        fetch("/v1/models", headers={"Origin": "https://example.invalid"})
    except error.HTTPError as exc:
        assert exc.code == 403
    else:
        raise AssertionError("Unexpected cross-origin access")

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
    check(parser.parse_args().port)
