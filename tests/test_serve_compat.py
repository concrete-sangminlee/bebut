"""서버 호환성·안전 (7차 감사): 지원하지 않는 요청은 400, 깊은 JSON, API 키, 기본 CORS 닫힘, 경로 정규화·
405·HEAD·모델 조회, developer 역할 · null 내용, logprobs · echo (lm-eval-harness 형식), 여러 대화의 캐시 슬롯,
끊긴 스트림이 생성을 멈추는지, sample.py의 긴 프롬프트와 Ctrl+C."""

import http.client
import io
import json
import math
import threading
import time

import pytest
import torch

from serve import Engine, make_server
from tests.conftest import make_model
from tests.test_serve import CHAT, post, request


@pytest.fixture(scope="module")
def model():
    return make_model(vocab_size=1024, max_seq_len=256)


def _serve(engine, **kw):
    srv = make_server(engine, "127.0.0.1", 0, **kw)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


@pytest.fixture(scope="module")
def port(model, tiny_tok):
    srv, p = _serve(Engine(model, tiny_tok, "tiny"))
    yield p
    srv.shutdown()
    srv.server_close()


@pytest.mark.parametrize("body", [
    {**CHAT, "n": 17},
    {**CHAT, "n": 0},
    {**CHAT, "n": True},
    {**CHAT, "n": "2"},
    {**CHAT, "stop": ["a", "b", "c", "d", "e"]},
    {**CHAT, "stream": "false"},
    {**CHAT, "top_logprobs": 2},
    {**CHAT, "logprobs": True, "top_logprobs": 99},
    {**CHAT, "echo": True},
])
def test_unsupported_requests_are_refused_not_ignored(port, body):
    """예전엔 n=2에 답 하나, logprobs에 null, stop 5개 중 앞 4개, stream:"false"에 SSE를 돌려줬다.
    n은 이제 1~16을 받는다 (tests/test_serve_n.py)."""
    status, _, payload = request(port, "POST", "/v1/chat/completions", body)
    assert status == 400 and "message" in json.loads(payload)["error"]


def test_deeply_nested_json_gets_400(port):
    for raw in (b"[" * 100000 + b"]" * 100000, b'{"messages":' + b"[" * 100000 + b"]" * 100000 + b"}"):
        status, _, payload = request(port, "POST", "/v1/chat/completions", raw=raw)
        assert status == 400


def test_paths_methods_and_model_lookup(port):
    assert request(port, "GET", "/v1/models?api-version=1")[0] == 200
    assert request(port, "GET", "/v1/models/")[0] == 200
    assert json.loads(request(port, "GET", "/v1/models/tiny")[2])["id"] == "tiny"
    assert request(port, "GET", "/v1/models/other")[0] == 404
    assert request(port, "POST", "/v1/chat/completions/", CHAT)[0] == 200
    status = request(port, "GET", "/v1/chat/completions")[0]
    assert status == 405
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("HEAD", "/health")
    r = c.getresponse()
    r.read()
    assert r.status == 200
    c.close()


def test_developer_role_and_null_content(port):
    msgs = [{"role": "developer", "content": "짧게"}, {"role": "user", "content": "안녕"},
            {"role": "assistant", "content": None}, {"role": "user", "content": "다시"}]
    assert post(port, "/v1/chat/completions", {**CHAT, "messages": msgs})[0] == 200


def test_cors_is_closed_by_default(port):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("POST", "/v1/chat/completions", body=json.dumps(CHAT).encode(),
              headers={"Content-Type": "application/json", "Origin": "https://evil.example"})
    r = c.getresponse()
    r.read()
    assert r.status == 200 and r.getheader("Access-Control-Allow-Origin") is None
    c.close()


def test_api_key(model, tiny_tok):
    srv, p = _serve(Engine(model, tiny_tok, "tiny"), api_key="s3cret")
    try:
        def call(auth):
            c = http.client.HTTPConnection("127.0.0.1", p, timeout=30)
            headers = {"Content-Type": "application/json", **({"Authorization": auth} if auth else {})}
            c.request("POST", "/v1/chat/completions", body=json.dumps(CHAT).encode(), headers=headers)
            r = c.getresponse()
            body = json.loads(r.read())
            c.close()
            return r.status, body
        assert call(None)[0] == 401 and call("Bearer wrong")[1]["error"]["code"] == "invalid_api_key"
        assert call("Bearer s3cret")[0] == 200
        assert request(p, "GET", "/health")[0] == 200 and request(p, "GET", "/")[0] == 200  # UI·상태는 열려 있다
        assert request(p, "GET", "/v1/models")[0] == 401
    finally:
        srv.shutdown()
        srv.server_close()


def test_chat_logprobs_are_the_model_distribution(port, model, tiny_tok):
    status, r = post(port, "/v1/chat/completions", {**CHAT, "max_tokens": 6, "logprobs": True, "top_logprobs": 3})
    assert status == 200
    content = r["choices"][0]["logprobs"]["content"]
    assert len(content) == r["usage"]["completion_tokens"] - (r["choices"][0]["finish_reason"] == "stop")
    for e in content:  # greedy: 고른 토큰이 1순위, 후보는 내림차순, 확률은 1 이하
        tops = [t["logprob"] for t in e["top_logprobs"]]
        assert len(tops) == 3 and tops == sorted(tops, reverse=True) and math.isclose(e["logprob"], tops[0])
        assert e["logprob"] <= 0 and bytes(e["bytes"]).decode("utf-8", "replace") == e["token"]


def test_completion_echo_logprobs_match_eval_scoring(port, model, tiny_tok):
    """echo + logprobs + max_tokens 0 = lm-eval-harness local-completions의 채점 요청. 프롬프트 토큰의 로그확률
    합이 eval.py가 같은 글에 매기는 값과 같아야 한다."""
    import eval as ev

    ctx, cont = "대한민국의 수도는", " 서울입니다"
    ids = tiny_tok.encode(ctx + cont)
    status, r = post(port, "/v1/completions", {"prompt": ids, "echo": True, "logprobs": 1, "max_tokens": 0,
                                               "temperature": 0})
    assert status == 200
    lp = r["choices"][0]["logprobs"]
    assert lp["token_logprobs"][0] is None and len(lp["token_logprobs"]) == len(ids)
    n_ctx = len(tiny_tok.encode(ctx))
    got = sum(lp["token_logprobs"][n_ctx:])
    want = ev.score_continuations(model, tiny_tok, [(ctx, cont)], "cpu")[0]
    assert got == pytest.approx(want, abs=1e-3)
    assert r["choices"][0]["text"] == tiny_tok.decode(ids)
    assert lp["text_offset"][0] == 0 and all(isinstance(t, dict) for t in lp["top_logprobs"][1:])
    status, r = post(port, "/v1/completions", {"prompt": "대한민국", "logprobs": 0, "max_tokens": 4, "temperature": 0})
    assert status == 200 and len(r["choices"][0]["logprobs"]["tokens"]) == r["usage"]["completion_tokens"]


def test_interleaved_requests_keep_each_conversations_cache(model, tiny_tok):
    """대화 A 사이에 다른 요청이 끼어들어도 A의 다음 턴은 캐시를 다시 쓴다 (예전엔 슬롯이 하나라 지워졌다)."""
    e = Engine(model, tiny_tok, "tiny")
    p = e.sampling({"temperature": 0, "max_tokens": 4})
    a = [{"role": "user", "content": "대한민국의 수도는 어디인가요? 자세히 알려 주세요."}]
    ids_a = e.chat_prompt({"messages": a}, 4)
    first = e.complete(ids_a, p)[0]
    e.complete(e.chat_prompt({"messages": [{"role": "user", "content": "제목을 지어 줘"}]}, 4), p)
    a2 = a + [{"role": "assistant", "content": first}, {"role": "user", "content": "더"}]
    _, _, _, cached = e.complete(e.chat_prompt({"messages": a2}, 4), p)
    assert cached >= len(ids_a) - 1
    one = Engine(model, tiny_tok, "tiny", cache_slots=1)  # 예전 동작
    one.complete(ids_a, p)
    one.complete(one.chat_prompt({"messages": [{"role": "user", "content": "제목을 지어 줘"}]}, 4), p)
    assert one.complete(one.chat_prompt({"messages": a2}, 4), p)[3] < len(ids_a) // 4  # 템플릿 머리 정도만


def test_client_disconnect_stops_generation(model, tiny_tok, monkeypatch):
    """끊긴 스트림은 생성을 멈춘다. 예전 테스트는 작은 모델이 200토큰을 순식간에 끝내 락이 어차피 풀려서,
    끊어도 끝까지 생성하는 서버도 통과했다. 생성은 스케줄러 스레드가 하므로, 끊긴 요청이 배치에서 빠져
    스케줄러가 쉬는지(in_flight == 0)를 본다."""
    engine = Engine(model, tiny_tok, "tiny")
    count = [0]
    real = model.decode_batch

    def slow(*a, **k):
        count[0] += 1
        time.sleep(0.02)
        return real(*a, **k)

    monkeypatch.setattr(model, "decode_batch", slow)
    srv, p = _serve(engine)
    try:
        import socket

        s = socket.create_connection(("127.0.0.1", p), timeout=30)
        body = json.dumps({**CHAT, "temperature": 1.0, "seed": 0, "max_tokens": 200, "stream": True}).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                  + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
        got = b""
        while got.count(b"data:") < 3:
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


def test_sample_cli_long_prompt_still_generates_max_tokens(tmp_path, monkeypatch, capsys, real_tok):
    """긴 --prompt면 예전엔 L-1토큰을 남겨 --max-tokens와 무관하게 한 토큰만 생성했다 (서버는 5차에 고쳤다)."""
    import sys

    import sample
    from configs.ci_eval import model as cfg
    from model import GPT

    torch.manual_seed(0)
    torch.save({"model": GPT(cfg).state_dict(), "step": 1, "config": "ci_eval"}, tmp_path / "m.pt")
    n = [0]
    real = GPT.generate_stream

    def counting(self, *a, **k):
        for t in real(self, *a, **k):
            n[0] += 1
            yield t

    monkeypatch.setattr(GPT, "generate_stream", counting)
    monkeypatch.setattr(sys, "argv", ["sample.py", "--ckpt", str(tmp_path / "m.pt"), "--prompt", "가나다 " * 3000,
                                      "--max-tokens", "20", "--temperature", "1.0", "--seed", "0", "--dtype", "fp32"])
    sample.main()
    assert n[0] == 20
    monkeypatch.setattr(sys, "argv", ["sample.py", "--ckpt", str(tmp_path / "m.pt"), "--prompt", ""])
    with pytest.raises(SystemExit):
        sample.main()


def test_ctrl_c_stops_the_answer_not_the_session(tiny_tok):
    """대화 중 Ctrl+C는 지금 답만 멈추고 대화로 돌아간다 (예전엔 traceback과 함께 대화 전체를 잃었다)."""
    import argparse

    import sample

    model = make_model(vocab_size=1024, max_seq_len=256)
    real = model.generate_stream

    def interrupted(*a, **k):
        for i, t in enumerate(real(*a, **k)):
            if i == 3:
                raise KeyboardInterrupt
            yield t

    model.generate_stream = interrupted
    args = argparse.Namespace(max_tokens=50, temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, repetition_penalty=1.0,
                              seed=None)
    out = io.StringIO()
    text, n = sample.stream(model, tiny_tok, tiny_tok.encode("안녕"), args, [0], out=out)
    assert n == 3 and "(중지)" in out.getvalue()
