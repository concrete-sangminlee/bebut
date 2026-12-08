"""동시 요청 배치 생성 — 스케줄러(serve.Engine._run)와 model.decode_batch.

예전 서버는 락 하나로 요청을 줄 세워, 긴 답 하나가 생성되는 동안 다른 요청은 첫 토큰도 받지 못했다.
"""

import threading
import time

import pytest
import torch

from serve import Engine
from tests.conftest import make_model


def test_decode_batch_matches_one_by_one():
    """길이(pos)가 서로 다른 캐시 N개를 한 forward로 — 요청마다 _step으로 한 것과 같은 logits."""
    model = make_model(vocab_size=300, max_seq_len=96)
    prompts = [[1, 2, 3, 4, 5], [7, 8], list(range(10, 40))]
    one = [model.new_cache() for _ in prompts]
    many = [model.new_cache() for _ in prompts]
    with torch.no_grad():
        for p, a, b in zip(prompts, one, many):
            model._step(torch.tensor([p]), a)
            model._step(torch.tensor([p]), b)
        for s in range(6):
            toks = [s + 50, s + 60, s + 70]
            got = model.decode_batch(toks, many)
            want = torch.cat([model._step(torch.tensor([[t]]), c) for t, c in zip(toks, one)])
            torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
    assert [c.pos for c in many] == [c.pos for c in one]
    with pytest.raises(ValueError):
        model.decode_batch([1], many)


def _slow(model, monkeypatch, delay=0.01):
    """디코드 한 step을 늦춰, 요청들이 실제로 겹치게 한다."""
    real = model.decode_batch

    def slow(toks, caches):
        time.sleep(delay)
        return real(toks, caches)

    monkeypatch.setattr(model, "decode_batch", slow)


def _ask_all(engine, jobs):
    out = [None] * len(jobs)

    def one(i, msgs, p):
        out[i] = engine.complete(engine.chat_prompt({"messages": msgs}, p["max_tokens"]), p)

    th = [threading.Thread(target=one, args=(i, *j)) for i, j in enumerate(jobs)]
    for t in th:
        t.start()
    for t in th:
        t.join(60)
    return out


def test_concurrent_requests_are_batched_and_match_sequential(tiny_tok, monkeypatch):
    """동시에 온 요청들이 한 배치로 생성되고(max_batch_seen ≥ 2), 요청마다 설정이 달라도 결과는 하나씩 따로
    처리한 것과 같다 (반복 벌점 · stop 문자열 · logprobs · 길이)."""
    model = make_model(vocab_size=1024, max_seq_len=256)
    ref = Engine(model, tiny_tok, "ref")
    eng = Engine(model, tiny_tok, "batch")
    _slow(model, monkeypatch)
    jobs = [
        ([{"role": "user", "content": "대한민국의 수도는"}], {"temperature": 0, "max_tokens": 24}),
        ([{"role": "user", "content": "안녕하세요"}], {"temperature": 0, "max_tokens": 9,
                                                   "repetition_penalty": 1.3}),
        ([{"role": "user", "content": "제목을 지어 줘"}], {"temperature": 0, "max_tokens": 30, "stop": ["다"]}),
        ([{"role": "user", "content": "숫자 세기"}], {"temperature": 0, "max_tokens": 16, "min_p": 0.1}),
    ]
    jobs = [(m, eng.sampling(r)) for m, r in jobs]
    got = _ask_all(eng, jobs)
    assert eng.max_batch_seen >= 2
    for (msgs, p), g in zip(jobs, got):
        want = ref.complete(ref.chat_prompt({"messages": msgs}, p["max_tokens"]), p)
        assert g[:3] == want[:3], msgs
    assert eng.in_flight == 0


def test_logprobs_per_request_in_a_batch(tiny_tok, monkeypatch):
    model = make_model(vocab_size=1024, max_seq_len=256)
    eng = Engine(model, tiny_tok, "t")
    _slow(model, monkeypatch)
    res = {}

    def one(key, text, lp):
        p = eng.sampling({"temperature": 0, "max_tokens": 12, "logprobs": True, "top_logprobs": 2})
        entries = [] if lp else None
        ids = eng.chat_prompt({"messages": [{"role": "user", "content": text}]}, 12)
        res[key] = (eng.complete(ids, p, True, entries), entries)

    th = [threading.Thread(target=one, args=(k, t, k == "a")) for k, t in (("a", "가나다"), ("b", "라마바"))]
    for t in th:
        t.start()
    for t in th:
        t.join(60)
    (text, finish, n, _), entries = res["a"]
    assert len(entries) == n - (finish == "stop") and all(len(e[2]) == 2 for e in entries)
    assert res["b"][1] is None


def test_more_requests_than_slots_wait_their_turn(tiny_tok, monkeypatch):
    """자리(cache_slots)보다 많은 요청은 대기열에서 기다렸다 빈 자리에 들어간다 — 모두 답을 받는다."""
    model = make_model(vocab_size=1024, max_seq_len=256)
    eng = Engine(model, tiny_tok, "t", cache_slots=2)
    _slow(model, monkeypatch)
    p = eng.sampling({"temperature": 0, "max_tokens": 10})
    got = _ask_all(eng, [([{"role": "user", "content": f"질문 {i}"}], p) for i in range(6)])
    assert all(g is not None and g[2] >= 1 for g in got)
    assert eng.max_batch_seen == 2 and eng.in_flight == 0
    assert sorted(eng._free) == [0, 1]


def test_short_request_is_not_stuck_behind_a_long_one(tiny_tok, monkeypatch):
    """긴 답이 생성되는 중에 온 짧은 요청이 먼저 끝난다 (예전엔 긴 답이 끝날 때까지 첫 토큰도 못 받았다)."""
    model = make_model(vocab_size=1024, max_seq_len=512)
    eng = Engine(model, tiny_tok, "t")
    _slow(model, monkeypatch, 0.02)
    long_p = eng.sampling({"temperature": 1.0, "seed": 1, "max_tokens": 300})
    ids = eng.chat_prompt({"messages": [{"role": "user", "content": "길게"}]}, 300)
    stop_ids, eng.stop_ids = eng.stop_ids, []  # 긴 요청은 종료 토큰으로 일찍 끝나지 않게 (stream이 시작할 때 읽는다)
    done = threading.Event()
    t = threading.Thread(target=lambda: (eng.complete(ids, long_p), done.set()))
    t.start()
    while eng.in_flight == 0:
        time.sleep(0.005)
    time.sleep(0.1)
    eng.stop_ids = stop_ids
    p = eng.sampling({"temperature": 0, "max_tokens": 3})
    text, finish, n, _ = eng.complete(eng.chat_prompt({"messages": [{"role": "user", "content": "짧게"}]}, 3), p)
    assert n >= 1 and not done.is_set()  # 300토큰 × 20ms = 6초 — 짧은 답은 그 안에 끝난다
    assert eng.max_batch_seen >= 2
    t.join(60)
    assert done.is_set()


def test_failing_request_does_not_stall_others(tiny_tok, monkeypatch):
    """한 요청의 프리필이 예외를 내면 그 요청만 실패하고, 다른 요청과 스케줄러는 계속 돈다."""
    model = make_model(vocab_size=1024, max_seq_len=256)
    eng = Engine(model, tiny_tok, "t")
    p = eng.sampling({"temperature": 0, "max_tokens": 6})
    bad = eng.chat_prompt({"messages": [{"role": "user", "content": "터지는 질문"}]}, 6)
    good = eng.chat_prompt({"messages": [{"role": "user", "content": "괜찮은 질문"}]}, 6)
    real = model._step

    def step(idx, cache, explicit=False):
        if idx.shape[1] > 1 and idx[0].tolist() == bad[-idx.shape[1]:]:
            raise RuntimeError("probability tensor contains inf")
        return real(idx, cache, explicit)

    monkeypatch.setattr(model, "_step", step)
    with pytest.raises(RuntimeError, match="inf"):
        eng.complete(bad, p)
    assert eng.complete(good, p)[2] >= 1
    assert eng.in_flight == 0 and sorted(eng._free) == list(range(len(eng.caches)))
