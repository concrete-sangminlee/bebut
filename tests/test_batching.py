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


def _long_prompt(eng, n_words):
    text = " ".join(f"단어{i}" for i in range(n_words))
    return eng.chat_prompt({"messages": [{"role": "user", "content": text}]}, 8)


def test_chunked_prefill_matches_one_shot(tiny_tok):
    """프롬프트를 나눠 넣어도(prefill_chunk) 한 번에 넣은 것과 같은 답 — 마지막 위치의 logits가 같다."""
    model = make_model(vocab_size=1024, max_seq_len=512)
    whole = Engine(model, tiny_tok, "whole", prefill_chunk=0)
    chunked = Engine(model, tiny_tok, "chunked", prefill_chunk=7)
    ids = _long_prompt(whole, 40)
    assert len(ids) > 30
    for p in ({"temperature": 0, "max_tokens": 12}, {"temperature": 0, "max_tokens": 12, "repetition_penalty": 1.2}):
        p = whole.sampling(p)
        assert chunked.complete(ids, p)[:3] == whole.complete(ids, p)[:3]
    assert chunked.prefill_chunks_max == 7 and whole.prefill_chunks_max == len(ids)
    with torch.no_grad():  # 모델 수준에서도: 청크로 이어 넣은 캐시 = 한 번에 넣은 캐시
        a, b = model.new_cache(), model.new_cache()
        want = model._step(torch.tensor([ids]), a)
        for s in range(0, len(ids), 7):
            got = model._step(torch.tensor([ids[s:s + 7]]), b)
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_long_prompt_does_not_stall_running_streams(tiny_tok, monkeypatch):
    """긴 프롬프트가 들어와도 생성 중인 요청은 청크 사이사이 계속 토큰을 받는다. 예전엔 프롬프트 전체를
    다 넣을 때까지 모든 스트림이 멈췄다."""
    model = make_model(vocab_size=1024, max_seq_len=1024)
    eng = Engine(model, tiny_tok, "t", prefill_chunk=32)
    log = []
    real_step, real_decode = model._step, model.decode_batch
    in_decode = [False]

    def step(idx, cache, explicit=False):
        if not in_decode[0]:  # 행이 하나면 decode_batch가 _step을 부른다 — 그건 디코드로 센다
            log.append(("prefill", idx.shape[1]))
        return real_step(idx, cache, explicit)

    def decode(toks, caches):
        log.append(("decode", len(toks)))
        time.sleep(0.005)
        in_decode[0] = True
        try:
            return real_decode(toks, caches)
        finally:
            in_decode[0] = False

    monkeypatch.setattr(model, "_step", step)
    monkeypatch.setattr(model, "decode_batch", decode)
    stop_ids, eng.stop_ids = eng.stop_ids, []  # 먼저 온 요청은 끝까지 생성한다
    p = eng.sampling({"temperature": 0, "max_tokens": 120})
    t = threading.Thread(target=eng.complete, args=(eng.chat_prompt({"messages": [{"role": "user",
                                                                                    "content": "안녕"}]}, 120), p))
    t.start()
    while not any(k == "decode" for k, _ in log):
        time.sleep(0.002)
    eng.stop_ids = stop_ids
    ids = _long_prompt(eng, 60)
    assert 200 < len(ids) < 900
    mark = len(log)
    eng.complete(ids, eng.sampling({"temperature": 0, "max_tokens": 2}))
    t.join(60)
    pre = [(i, n) for i, (k, n) in enumerate(log[mark:]) if k == "prefill"]
    assert sum(n for _, n in pre) == len(ids) and max(n for _, n in pre) <= 32
    # 연속한 두 프리필 청크 사이엔 디코드 step이 있었다 (먼저 온 요청이 끊기지 않았다)
    assert all(j - i >= 2 for (i, _), (j, _) in zip(pre, pre[1:])), log[mark:]


def test_cancel_during_prefill_keeps_cache_consistent(tiny_tok, monkeypatch):
    """청크 프리필 중에 취소된 요청: 캐시에는 넣은 데까지만 남고(tokens == pos), 같은 프롬프트의 다음 요청은
    그 접두부를 재사용해 처음부터 한 것과 같은 답을 낸다."""
    model = make_model(vocab_size=1024, max_seq_len=512)
    eng = Engine(model, tiny_tok, "t", cache_slots=1, prefill_chunk=8)
    ids = _long_prompt(eng, 40)
    real = model._step
    chunks = [0]

    def step(idx, cache, explicit=False):
        chunks[0] += 1
        if chunks[0] == 3:  # 세 번째 청크 도중 취소 (stream 쪽이 세우는 것과 같은 깃발)
            eng._active[0].cancelled = True
        return real(idx, cache, explicit)

    p = eng.sampling({"temperature": 0, "max_tokens": 6})
    monkeypatch.setattr(model, "_step", step)
    assert eng.complete(ids, p)[2] == 0  # 토큰 하나 못 받고 끝났다
    c = eng.caches[0]
    assert eng.in_flight == 0 and c.pos == 24 and c.tokens == ids[:24]
    monkeypatch.setattr(model, "_step", real)
    got = eng.complete(ids, p)
    assert got[3] == c.reused == 24 and got[:3] == Engine(model, tiny_tok, "x").complete(ids, p)[:3]


def test_sampling_error_fails_only_that_request(tiny_tok, monkeypatch):
    """한 요청의 뽑기에서 난 예외는 그 요청만 실패시킨다. 예전엔 같은 배치의 다른 요청까지 실패하고 캐시가 비워졌다."""
    import serve

    model = make_model(vocab_size=1024, max_seq_len=256)
    eng = Engine(model, tiny_tok, "t")
    _slow(model, monkeypatch)
    real = serve.sample_next

    def sample(logits, temperature, *a, **k):
        if temperature == 0.5 and eng.max_batch_seen >= 2:  # 배치로 디코드하기 시작한 뒤 이 요청만
            raise RuntimeError("probability tensor contains inf")
        return real(logits, temperature, *a, **k)

    monkeypatch.setattr(serve, "sample_next", sample)
    jobs = [([{"role": "user", "content": "멀쩡한 질문"}], eng.sampling({"temperature": 0, "max_tokens": 20})),
            ([{"role": "user", "content": "터지는 질문"}], eng.sampling({"temperature": 0.5, "max_tokens": 20}))]
    err = []
    out = [None]

    def good():
        out[0] = eng.complete(eng.chat_prompt({"messages": jobs[0][0]}, 20), jobs[0][1])

    def bad():
        try:
            eng.complete(eng.chat_prompt({"messages": jobs[1][0]}, 20), jobs[1][1])
        except RuntimeError as e:
            err.append(e)

    th = [threading.Thread(target=good), threading.Thread(target=bad)]
    for t in th:
        t.start()
    for t in th:
        t.join(60)
    assert err and eng.max_batch_seen >= 2
    ref = Engine(model, tiny_tok, "ref")
    assert out[0][:3] == ref.complete(ref.chat_prompt({"messages": jobs[0][0]}, 20), jobs[0][1])[:3]
