"""계산기 도구(calc.py) — 안전한 계산, 주석 숨기기, 생성 중 결과 넣기와 CLI · 서버 · 평가 연결.

생성 테스트는 진짜 GPT(작은 무작위 가중치, 진짜 KV 캐시 경로)의 logits에 '대본'을 크게 더해 원하는 글을
쓰게 한다. 대본은 계산기 주석으로 학습한 모델을 흉내 낸다: 식을 쓰고, '='뒤에는 틀린 답(99)을 쓰려 하고,
'>>' 뒤에는 바로 앞 결과를 옮겨 쓴다. 계산기가 끼어들면 옮겨 쓴 답이 맞는 답(85)이 된다.
"""

import io
import json
import random
import re
import types

import pytest
import torch

from calc import (CallHider, calculate, evaluate, format_number, generate_with_calculator, pending_call,
                  strip_calls)
from model import GPT, ModelConfig

# ---------------- 계산 ----------------


@pytest.mark.parametrize("expr, want", [
    ("47+38", "85"), ("47 * 38", "1786"), ("2+3*4", "14"), ("(2+3)*4", "20"), ("7/2", "3.5"),
    ("1/3", "0.333333"), ("2/3", "0.666667"), ("0.1+0.2", "0.3"), ("-5+3", "-2"), ("3-8", "-5"),
    ("17//5", "3"), ("17%5", "2"), ("2**10", "1024"), ("2^10", "1024"), ("1,234,567+1", "1234568"),
    ("12 × 3", "36"), ("84 ÷ 7", "12"), ("1e3", None), ("10/4*2", "5"), ("-(3)", "-3"),
    ("1.50*2", "3"), ("0.0000001", "0"), ("-0.0000001", "0"), ("999999999*999999999", "999999998000000001"),
    ("-7/2", "-3.5"), ("-1/3", "-0.333333"), ("0.0000005", "0.000001"), ("-0.25", "-0.25"),
    # float를 거치면 17자리부터 틀렸다 (리뷰에서 재현: …428589, 100000000000000000)
    ("3000000000000/7", "428571428571.428571"), ("987654321987/7", "141093474569.571429"),
    ("200000000000000001/2", "100000000000000000.5"), ("123456789012.1234567*1", "123456789012.123457"),
])
def test_calculate(expr, want):
    assert calculate(expr) == want


@pytest.mark.parametrize("expr", [
    "__import__('os')", "open('x')", "a+1", "1/0", "5%0", "5//0", "0**-1", "2**0.5", "9**99", "(9**9)**9",
    "10**30", "", "   ", "1+", "()", "[1]", "1;2", "lambda: 1", "1 if 1 else 2", "1" * 200, "2**-70",
])
def test_rejects_unsafe_or_unbounded(expr):
    assert calculate(expr) is None


def test_exact_fractions():
    # 부동소수점이면 0.1 * 3 = 0.30000000000000004 — 분수로 계산한다
    assert evaluate("0.1*3") == evaluate("3/10")
    assert format_number(evaluate("10/3*3")) == "10"


def test_pending_call():
    assert pending_call("47 + 38 = <<47+38=") == ("47+38", len("47 + 38 = <<47+38"))
    assert pending_call("47 + 38 = <<47+38") is None          # '='이 아직 없다
    assert pending_call("<<1+1=2>> 이제 끝") is None           # 이미 닫혔다
    assert pending_call("<<1+1=2>> 그리고 <<2*3=")[0] == "2*3"   # 마지막 것
    assert pending_call("<<1+1=", start=6) is None             # 처리한 뒤는 다시 보지 않는다
    # 계산식 모양이 아닌 '<<'는 계산기 주석이 아니다 — 비트 시프트 설명, 식 없는 '<<'
    for text in ("1 << 3 =", "x << 3 =", "a<<b=", "<< 3+1 =", "<<3 =", "<<=", "<<abc+1=", "<<5="):
        assert pending_call(text) is None, text
    assert pending_call("<<(3+4)*2=")[0] == "(3+4)*2" and pending_call("<<-3-8=")[0] == "-3-8"
    assert pending_call("<<1,234+1=")[0] == "1,234+1" and pending_call("<<12 × 3=")[0] == "12 × 3"


def test_strip_calls():
    assert strip_calls("47 + 38 = <<47+38=85>>85") == "47 + 38 = 85"
    assert strip_calls("a <<1=1>> b <<2*2=4>>4") == "a  b 4"
    assert strip_calls("열린 << 괄호") == "열린 << 괄호"


def test_hider_matches_strip_for_any_split():
    """토큰 경계가 어디서 끊겨도 스트리밍으로 숨긴 결과가 전체를 한 번에 지운 것과 같다."""
    rng = random.Random(0)
    texts = ["47 + 38 = <<47+38=85>>85\n따라서 답은 85입니다.", "a < b, c << d", "x <<1+1=2>><<3*3=9>>9 끝<",
             "<<" + "가" * 300 + "끝", "<" * 7 + ">>", "<<<1=1>> 남음"]
    for text in texts:
        for _ in range(50):
            cuts = sorted(rng.sample(range(1, len(text)), min(len(text) - 1, rng.randint(1, 6))))
            parts = [text[i:j] for i, j in zip([0] + cuts, cuts + [len(text)])]
            h = CallHider()
            got = "".join(h.push(p) for p in parts) + h.flush()
            want = strip_calls(text)
            assert got == want, (text, parts)


# ---------------- 생성 ----------------

ANSWER_RE = re.compile(r"=([^=<>]*)>>")


def script(answer: str, head="47 + 38 = <<47+38=99>>") -> str:
    """계산기 주석으로 학습한 모델 흉내 — 지금까지의 답을 받아 앞으로 쓸 전체 답을 돌려준다.
    head는 직접 계산한(틀린) 주석이다. '>>'가 나온 뒤에는 그 앞의 결과를 옮겨 쓴다."""
    if ">>" in answer:
        r = ANSWER_RE.search(answer).group(1)
        return answer[: answer.index(">>") + 2] + f"{r}\n따라서 답은 {r}입니다."
    return head


class ScriptedGPT(GPT):
    """진짜 forward(KV 캐시 포함)의 logits에 대본 쪽 토큰으로 큰 값을 더한다.
    char_level이면 ASCII는 한 글자씩 쓴다 — BPE가 합칠 글자를 따로 내는, 학습 때와 다른 토큰열."""

    def setup(self, tok, prompt_len, head="47 + 38 = <<47+38=99>>", char_level=False):
        self.tok, self.prompt_len, self.head, self.char_level = tok, prompt_len, head, char_level
        self.end = tok.special_tokens["<|im_end|>"]
        return self

    def _step(self, idx, cache, explicit=False):
        seq = cache.tokens[: cache.pos] + idx[0].tolist()
        logits = super()._step(idx, cache, explicit)
        answer = self.tok.decode(seq[self.prompt_len:])
        full = script(answer, self.head)
        rest = full[len(answer):] if full.startswith(answer) else ""
        if rest and self.char_level and rest[0].isascii():
            rest = rest[0]
        target = self.tok.encode(rest)[0] if rest else self.end
        bias = torch.zeros_like(logits)
        bias[:, target] = 1e4
        return logits + bias


@pytest.fixture
def scripted(real_tok):
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=real_tok.vocab_size, dim=32, n_layers=2, n_heads=2, n_kv_heads=1,
                      max_seq_len=256)
    model = ScriptedGPT(cfg).eval()
    from chat import encode_prompt
    prompt = encode_prompt(real_tok, [{"role": "user", "content": "47 더하기 38은?"}])
    return model.setup(real_tok, len(prompt)), prompt


def run(it):
    out = []
    while True:
        try:
            out.append(next(it))
        except StopIteration as e:
            return out, e.value


def test_without_calculator_the_model_is_wrong(scripted, real_tok):
    model, prompt = scripted
    stops = [real_tok.special_tokens["<|im_end|>"]]
    toks = list(model.generate_stream(torch.tensor([prompt]), 80, temperature=0.0, stop_ids=stops))
    text = real_tok.decode([int(t) for t in toks if int(t) not in stops])
    assert text == "47 + 38 = <<47+38=99>>99\n따라서 답은 99입니다."


def test_calculator_injects_result(scripted, real_tok):
    model, prompt = scripted
    stops = [real_tok.special_tokens["<|im_end|>"], real_tok.special_tokens["<|eos|>"]]
    cache = model.new_cache()
    events, info = run(generate_with_calculator(model, real_tok, prompt, 80, stop_ids=stops, cache=cache,
                                                temperature=0.0))
    raw = "47 + 38 = <<47+38=85>>85\n따라서 답은 85입니다."
    assert info["text"] == raw and info["calls"] == [("47+38", "85")]
    assert "".join(p for _, p in events) == raw            # 조각을 이으면 원문 (틀린 '99'는 나가지 않는다)
    assert events[-1] == (stops[0], "")                     # 종료 토큰
    assert info["tokens"] == sum(t is not None for t, _ in events)
    # 결과를 넣은 뒤 답 전체를 다시 토큰화했다 — 학습 때의 encode(답)과 같은 토큰열이 캐시에 있다
    ans_ids = real_tok.encode(raw)
    assert cache.tokens[: len(prompt) + len(ans_ids)] == prompt + ans_ids
    assert strip_calls(raw) == "47 + 38 = 85\n따라서 답은 85입니다."


def test_injected_answer_is_retokenized_like_training(scripted, real_tok):
    """모델이 학습 때와 다른 토큰열로 썼어도(한 글자씩) 결과를 넣은 뒤엔 encode(답 전체)로 이어 간다."""
    model, prompt = scripted
    model.char_level = True
    stops = [real_tok.special_tokens["<|im_end|>"]]
    cache = model.new_cache()
    _, info = run(generate_with_calculator(model, real_tok, prompt, 120, stop_ids=stops, cache=cache,
                                           temperature=0.0))
    raw = "47 + 38 = <<47+38=85>>85\n따라서 답은 85입니다."
    assert info["text"] == raw
    head = real_tok.encode("47 + 38 = <<47+38=85>>")
    assert cache.tokens[: len(prompt) + len(head)] == prompt + head


def test_text_after_equals_in_the_same_token_is_dropped(scripted, real_tok):
    """'=='처럼 '=' 뒤 글자가 같은 토큰에 붙어 나와도 그 뒤는 버리고 결과를 넣는다."""
    model, prompt = scripted
    model.head = "47 + 38 = <<47+38==99>>"
    assert "==" in [real_tok.decode([i]) for i in real_tok.encode(model.head)]
    stops = [real_tok.special_tokens["<|im_end|>"]]
    events, info = run(generate_with_calculator(model, real_tok, prompt, 80, stop_ids=stops, temperature=0.0))
    assert info["text"] == "47 + 38 = <<47+38=85>>85\n따라서 답은 85입니다."
    assert "".join(p for _, p in events) == info["text"]


def test_calculator_respects_length_and_call_limits(scripted, real_tok):
    model, prompt = scripted
    stops = [real_tok.special_tokens["<|im_end|>"]]
    events, info = run(generate_with_calculator(model, real_tok, prompt, 12, stop_ids=stops, temperature=0.0))
    # 마지막에 넣은 결과('85>>')는 자르지 않아 한도를 몇 토큰 넘을 수 있다
    assert len(real_tok.encode(info["text"])) <= 12 + 3 and events[-1][0] != stops[0]
    assert "".join(p for _, p in events) == info["text"]    # 길이로 끝나도 들고 있던 글자를 내보낸다
    _, info = run(generate_with_calculator(model, real_tok, prompt, 80, stop_ids=stops, temperature=0.0,
                                           max_calls=0))
    assert info["calls"] == [] and "99" in info["text"]


def test_bit_shift_text_is_left_alone(scripted, real_tok):
    """'1 << 3 = 8'은 계산기 주석이 아니다 (예전엔 '<< 3 ='에 3을 넣고 모델이 쓴 8을 버렸다)."""
    model, prompt = scripted
    model.head = "C에서 1 << 3 = 8입니다."
    stops = [real_tok.special_tokens["<|im_end|>"]]
    _, info = run(generate_with_calculator(model, real_tok, prompt, 80, stop_ids=stops, temperature=0.0))
    assert info["text"] == "C에서 1 << 3 = 8입니다." and info["calls"] == []


def test_server_keeps_held_text_when_the_answer_stops(scripted, real_tok):
    """주석이 될 수 있어 들고 있던 '<<…' · 끝의 '<'는 종료 토큰에서 내보낸다 (예전엔 서버만 버렸다)."""
    from serve import Engine
    model, prompt = scripted
    eng = Engine(model, real_tok, "t", calculator=True)
    req = {"messages": [{"role": "user", "content": "47 더하기 38은?"}], "temperature": 0, "max_tokens": 80}
    p = eng.sampling(req)
    for head in ("x는 1 << 3 입니다", "a < b 이고 c <"):
        model.head = head
        assert eng.complete(prompt, p)[0] == head
        assert "".join(eng.stream(prompt, p)) == head
    model.head = "x는 1 << 3 입니다"
    assert eng.complete(prompt, {**p, "stop": ["3 입"]})[0] == "x는 1 << "  # stop 문자열은 그대로 자른다


def test_calculator_is_a_noop_without_calls(tiny_tok):
    """'<<'를 쓰지 않는 모델에서는 generate_stream과 토큰이 같다."""
    from tests.conftest import make_model
    model = make_model(vocab_size=1024, max_seq_len=128)
    ids = tiny_tok.encode("안녕하세요. 오늘")
    stops = [tiny_tok.special_tokens["<|im_end|>"]]
    plain = [int(t) for t in model.generate_stream(torch.tensor([ids]), 40, temperature=0.0, stop_ids=stops)]
    events, info = run(generate_with_calculator(model, tiny_tok, ids, 40, stop_ids=stops, temperature=0.0))
    assert [t for t, _ in events if t is not None] == plain and info["calls"] == []


# ---------------- CLI · 서버 · 평가 ----------------


def test_sample_stream_hides_annotations(scripted, real_tok):
    import sample
    model, prompt = scripted
    args = types.SimpleNamespace(seed=None, temperature=0.0, top_p=1.0, top_k=0, min_p=0.0,
                                 repetition_penalty=1.0, max_tokens=80, calc=True, show_calc=False)
    out = io.StringIO()
    stops = [real_tok.special_tokens["<|im_end|>"]]
    reply, n = sample.stream(model, real_tok, prompt, args, stops, out=out)
    assert out.getvalue() == "47 + 38 = 85\n따라서 답은 85입니다.\n"
    assert reply == "47 + 38 = <<47+38=85>>85\n따라서 답은 85입니다."  # 기록에는 원문
    args.show_calc = True
    out = io.StringIO()
    sample.stream(model, real_tok, prompt, args, stops, out=out)
    assert "<<47+38=85>>" in out.getvalue()


def test_server_with_calculator(scripted, real_tok):
    from serve import BadRequest, Engine
    model, prompt = scripted
    eng = Engine(model, real_tok, "t", calculator=True)
    req = {"messages": [{"role": "user", "content": "47 더하기 38은?"}], "temperature": 0, "max_tokens": 80}
    p = eng.sampling(req)
    ids = eng.chat_prompt(req, p["max_tokens"])
    assert ids == prompt
    text, finish, n, _ = eng.complete(ids, p)
    assert text == "47 + 38 = 85\n따라서 답은 85입니다." and finish == "stop"
    pieces = list(eng.stream(ids, {**p, "stop": ["답은"]}))
    assert "".join(pieces) == "47 + 38 = 85\n따라서 "           # stop 문자열은 보이는 글 기준
    with pytest.raises(BadRequest):
        eng.sampling({**req, "logprobs": True})
    # 이어쓰기(/v1/completions)에는 계산기를 쓰지 않는다
    text, *_ = eng.complete(ids, p, chat=False)
    assert "<<" in text
    assert not Engine(model, real_tok, "t").calculator


def test_sft_eval_with_calculator(scripted, real_tok):
    import sft_eval
    model, _ = scripted
    qs = [{"type": "계산", "q": "47 더하기 38은?", "a": ["85"], "match": "last_number"}]
    r = sft_eval.chat_eval(model, real_tok, qs, 80, calc=True)
    row = r["answers"][0]
    assert row["correct"] and row["stopped"] and row["calls"] == [("47+38", "85")]
    assert row["answer"] == "47 + 38 = 85\n따라서 답은 85입니다." and "<<" in row["raw"]
    r = sft_eval.chat_eval(model, real_tok, qs, 80)
    assert not r["answers"][0]["correct"]
    json.dumps(r)


# ---------------- 학습 데이터 ----------------


def test_calc_training_data():
    from data.make_math_sft import OPS, canon, generate
    train, test = generate(3000, 100, calc=True, big_ratio=0.3)
    n_big = 0
    for row in train:
        ans = row["messages"][1]["content"]
        m = re.search(r"<<([^=]+)=([^>]+)>>(\S+)", ans)
        assert m, ans
        expr, res, copied = m.groups()
        assert calculate(expr) == res and copied.rstrip(",") == res
        meta = row["meta"]
        assert int(res) == OPS[meta["op"]](meta["a"], meta["b"])
        n_big += meta["big"]
    assert 0.2 < n_big / len(train) < 0.4
    keys = {canon(r["meta"]["op"], r["meta"]["a"], r["meta"]["b"]) for r in train}
    assert not keys & {canon(q["meta"]["op"], q["meta"]["a"], q["meta"]["b"]) for q in test}
    assert all("<<" not in q["q"] for q in test)


def test_big_eval_set_is_disjoint_from_calc_training():
    from data.make_math_sft import canon, generate
    _, big_test = generate(0, 100, big_ratio=1.0)
    assert len(big_test) == 100 and all(q["meta"].get("big") for q in big_test)
    train, _ = generate(3000, 0, calc=True, big_ratio=1.0, seed=1)
    keys = {canon(r["meta"]["op"], r["meta"]["a"], r["meta"]["b"]) for r in train}
    assert not keys & {canon(q["meta"]["op"], q["meta"]["a"], q["meta"]["b"]) for q in big_test}
