"""한 요청에 여러 답(n > 1)과 스트리밍 logprobs. 예전엔 둘 다 400이었다 — n개 답은 답마다 따로 요청을 만들어
스케줄러의 한 배치로 돌리고, 스트리밍 logprobs는 텍스트 조각과 함께 그 조각까지 생성한 토큰의 항목을 싣는다."""

import json
import socket
import threading
import time

import pytest

from serve import Engine, make_server
from tests.conftest import make_model
from tests.test_serve import CHAT, post, request, sse_events

PROMPT = {"prompt": "대한민국의 수도는", "max_tokens": 12, "temperature": 0}


@pytest.fixture(scope="module")
def model():
    return make_model(vocab_size=1024, max_seq_len=256)


@pytest.fixture(scope="module")
def served(model, tiny_tok):
    engine = Engine(model, tiny_tok, "tiny")
    srv = make_server(engine, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield engine, srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def test_n_choices_are_batched_and_seeded_per_choice(served):
    """seed를 주면 i번째 답은 seed+i — 0번 답은 n=1과 같고, 1번 답은 seed+1인 n=1과 같다."""
    engine, port = served
    body = {**CHAT, "temperature": 1.0, "seed": 7, "max_tokens": 16}
    engine.max_batch_seen = 0
    status, r = post(port, "/v1/chat/completions", {**body, "n": 3})
    assert status == 200 and [c["index"] for c in r["choices"]] == [0, 1, 2]
    assert engine.max_batch_seen >= 2  # 답들이 한 배치로 디코드됐다
    one = [post(port, "/v1/chat/completions", {**body, "seed": 7 + i})[1] for i in range(3)]
    assert [c["message"]["content"] for c in r["choices"]] == [o["choices"][0]["message"]["content"] for o in one]
    assert r["usage"]["completion_tokens"] == sum(o["usage"]["completion_tokens"] for o in one)
    assert r["usage"]["prompt_tokens"] == one[0]["usage"]["prompt_tokens"]
    assert len({c["message"]["content"] for c in r["choices"]}) > 1  # 서로 다른 답


def test_n_more_than_slots_waits_in_queue(model, tiny_tok):
    engine = Engine(model, tiny_tok, "tiny", cache_slots=2)
    p = engine.sampling({**CHAT, "n": 5, "seed": 1, "temperature": 1.0})
    outs = engine.complete_many(engine.chat_prompt(CHAT, p["max_tokens"]), p)
    assert len(outs) == 5 and all(o[2] in ("stop", "length") for o in outs)
    assert engine.max_batch_seen == 2 and engine.in_flight == 0


@pytest.mark.parametrize("path, body", [("/v1/chat/completions", CHAT), ("/v1/completions", PROMPT)])
def test_streamed_n_matches_non_streamed(served, path, body):
    _, port = served
    body = {**body, "n": 2, "temperature": 1.0, "seed": 3}
    full = post(port, path, body)[1]
    ev = sse_events(post(port, path, {**body, "stream": True})[1])
    assert ev[-1] == "[DONE]"
    chat = "chat" in path
    texts, finishes = ["", ""], [[], []]
    for e in ev[:-1]:
        (c,) = e["choices"]
        texts[c["index"]] += (c["delta"].get("content", "") if chat else c["text"])
        if c["finish_reason"] is not None:
            finishes[c["index"]].append(c["finish_reason"])
    for i, c in enumerate(full["choices"]):
        assert texts[i] == (c["message"]["content"] if chat else c["text"])
        assert finishes[i] == [c["finish_reason"]]  # 답마다 finish_reason은 한 번


def test_streamed_chat_logprobs_match_non_streamed(served):
    _, port = served
    body = {**CHAT, "max_tokens": 10, "logprobs": True, "top_logprobs": 2}
    full = post(port, "/v1/chat/completions", body)[1]["choices"][0]["logprobs"]["content"]
    ev = sse_events(post(port, "/v1/chat/completions", {**body, "stream": True})[1])
    got = [x for e in ev[:-1] for c in e["choices"] if c["logprobs"] for x in c["logprobs"]["content"]]
    # 두 번째 요청은 프리픽스 캐시를 거쳐 logits가 1e-7 수준으로 다를 수 있다 (README) — 토큰은 같아야 한다
    assert [g["token"] for g in got] == [f["token"] for f in full] and len(got) > 0
    assert all(abs(g["logprob"] - f["logprob"]) < 1e-4 for g, f in zip(got, full))
    for e in ev[:-1]:  # 텍스트가 있는 조각은 그 조각까지의 토큰 항목을 함께 싣는다
        for c in e["choices"]:
            if c["delta"].get("content"):
                assert c["logprobs"] is not None


def test_streamed_completion_logprobs_match_non_streamed(served):
    _, port = served
    body = {**PROMPT, "logprobs": 2}
    full = post(port, "/v1/completions", body)[1]["choices"][0]["logprobs"]
    ev = sse_events(post(port, "/v1/completions", {**body, "stream": True})[1])
    parts = [c["logprobs"] for e in ev[:-1] for c in e["choices"] if c["logprobs"]]
    for key in ("tokens", "text_offset"):
        assert [x for lp in parts for x in lp[key]] == full[key], key
    got = [x for lp in parts for x in lp["token_logprobs"]]
    assert len(got) == len(full["token_logprobs"]) > 0
    assert all(abs(a - b) < 1e-4 for a, b in zip(got, full["token_logprobs"]))


def test_echo_still_needs_non_streaming(served):
    _, port = served
    status = request(port, "POST", "/v1/completions", {**PROMPT, "echo": True, "logprobs": 1, "stream": True})[0]
    assert status == 400


def test_n_echo_prepends_prompt_to_every_choice(served):
    _, port = served
    r = post(port, "/v1/completions", {**PROMPT, "n": 2, "echo": True, "logprobs": 0, "seed": 1,
                                       "temperature": 1.0})[1]
    for c in r["choices"]:
        assert c["text"].startswith("대한민국의 수도는") and c["logprobs"]["token_logprobs"][0] is None


def test_disconnect_cancels_every_choice(model, tiny_tok, monkeypatch):
    engine = Engine(model, tiny_tok, "tiny")
    count = [0]
    real = model.decode_batch

    def slow(*a, **k):
        count[0] += 1
        time.sleep(0.02)
        return real(*a, **k)

    monkeypatch.setattr(model, "decode_batch", slow)
    srv = make_server(engine, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        s = socket.create_connection(("127.0.0.1", srv.server_address[1]), timeout=30)
        body = json.dumps({**CHAT, "n": 3, "temperature": 1.0, "seed": 0, "max_tokens": 200,
                           "stream": True}).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                  + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
        got = b""
        while got.count(b"data:") < 6:
            got += s.recv(4096)
        s.close()
        deadline = time.time() + 20
        while engine.in_flight and time.time() < deadline:
            time.sleep(0.01)
        assert engine.in_flight == 0
        assert 0 < count[0] < 40, count[0]
    finally:
        srv.shutdown()
        srv.server_close()


def test_several_prompts_in_one_completion_request(served, tiny_tok):
    """OpenAI처럼 prompt에 여러 개를 주면 k번째 프롬프트의 j번째 답이 index k·n+j. 예전엔 400이었다."""
    _, port = served
    prompts = ["대한민국의 수도는", "오늘 날씨가", "옛날 옛적에"]
    body = {"max_tokens": 8, "temperature": 1.0, "seed": 5}
    r = post(port, "/v1/completions", {**body, "prompt": prompts, "n": 2})[1]
    assert [c["index"] for c in r["choices"]] == list(range(6))
    one = [[post(port, "/v1/completions", {**body, "prompt": x, "seed": 5 + j})[1] for j in range(2)] for x in prompts]
    for k in range(3):
        for j in range(2):
            assert r["choices"][2 * k + j]["text"] == one[k][j]["choices"][0]["text"]
    assert r["usage"]["prompt_tokens"] == sum(o[0]["usage"]["prompt_tokens"] for o in one)
    assert r["usage"]["completion_tokens"] == sum(o[j]["usage"]["completion_tokens"] for o in one for j in range(2))
    ids = [tiny_tok.encode(x) for x in prompts]  # 토큰 id 목록의 목록도 (lm-eval-harness가 묶어 보내는 형식)
    r2 = post(port, "/v1/completions", {**body, "prompt": ids, "echo": True, "logprobs": 0, "max_tokens": 0})[1]
    for k, c in enumerate(r2["choices"]):
        assert c["text"] == tiny_tok.decode(ids[k]) and len(c["logprobs"]["tokens"]) == len(ids[k])
    ev = sse_events(post(port, "/v1/completions", {**body, "prompt": prompts, "stream": True})[1])
    texts = [""] * 3
    for e in ev[:-1]:
        for c in e["choices"]:
            texts[c["index"]] += c["text"]
    assert texts == [o[0]["choices"][0]["text"] for o in one]


@pytest.mark.parametrize("body", [
    {"prompt": ["a"] * 17},
    {"prompt": ["a"] * 4, "n": 5},
    {"prompt": ["a", 5]},
    {"prompt": ["a", ""]},
])
def test_too_many_or_bad_prompts_get_400(served, body):
    _, port = served
    assert request(port, "POST", "/v1/completions", {**body, "max_tokens": 4})[0] == 400


def test_cached_tokens_count_every_prompt(served):
    """프롬프트 여러 개의 cached_tokens는 프롬프트마다 재사용한 토큰의 합이다. 예전엔 첫 프롬프트 것만 세어,
    둘째 프롬프트만 캐시에 있으면 0이었다."""
    _, port = served
    warm = {"prompt": "캐시에 남을 두 번째 프롬프트입니다", "max_tokens": 2, "temperature": 0}
    post(port, "/v1/completions", warm)
    c = post(port, "/v1/completions", warm)[1]["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert c > 0
    body = {**warm, "prompt": ["처음 보는 첫 번째 프롬프트 가나다", warm["prompt"]]}
    r = post(port, "/v1/completions", body)[1]
    assert r["usage"]["prompt_tokens_details"]["cached_tokens"] >= c
    ev = sse_events(post(port, "/v1/completions", {**body, "prompt": ["또 처음 보는 프롬프트 라마바", warm["prompt"]],
                                                   "stream": True, "stream_options": {"include_usage": True}})[1])
    assert ev[-2]["usage"]["prompt_tokens_details"]["cached_tokens"] >= c
