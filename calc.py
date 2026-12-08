"""계산기 도구 — 모델이 계산식을 적으면 런타임이 답을 채워 넣는다 (GSM8K의 계산기 주석 방식).

1.2B 모델은 계산을 못 한다(SFT 평가 계산 0%: "6 곱하기 7은 28"). 자릿수 풀이 데이터로 보완할 수는 있지만
큰 수·여러 단계에서는 결국 틀린다. 그래서 계산 자체는 모델에 맡기지 않는다. 모델은 식만 쓰고
답은 계산기가 넣는다.

    47 + 38 = <<47+38=85>>85

학습 데이터(data/make_math_sft.py --calc)는 위처럼 생겼다. 생성 중 `<<식=`이 나오면 그 뒤에 모델이 쓰려던
것은 버리고 계산 결과와 `>>`를 넣은 뒤 이어서 생성한다. 그러면 모델은 바로 앞에 적힌 결과를 옮겨 쓰기만
하면 된다(옮겨 쓰기는 작은 모델도 잘 한다). 화면에는 주석을 숨긴다: "47 + 38 = 85".

결과를 넣은 뒤에는 지금까지의 답 전체를 다시 토큰화한다. 학습 때 답은 encode(답 전체)였으므로
(chat.py) 이어 붙인 토큰이 학습 때와 같은 토큰열이 된다. 앞부분이 같으므로 KV 캐시는 그대로 재사용한다.

식은 파이썬 eval이 아니라 AST를 직접 계산한다 — 숫자 · 사칙연산 · 몫(//) · 나머지(%) · 거듭제곱 · 괄호만.
분수(Fraction)로 정확히 계산하고, 너무 큰 수(거듭제곱 폭발)는 거절한다.
"""

import ast
import re
from fractions import Fraction

import torch

from chat import StreamDecoder

OPEN, CLOSE = "<<", ">>"
MAX_EXPR = 120          # 이보다 긴 '<<…'는 계산식이 아니라 그냥 글로 본다
MAX_ABS = 10 ** 18      # 결과 · 중간값 크기 상한
MAX_EXP = 64            # 거듭제곱 지수 상한
MAX_CALLS = 16          # 한 답에서 계산기를 부르는 횟수 상한 (같은 식을 되풀이하는 루프 방지)

_OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b, ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b}
_THOUSANDS = re.compile(r"(?<![\d.])\d{1,3}(?:,\d{3})+(?![\d,])")
_SYMBOLS = str.maketrans({"×": "*", "÷": "/", "−": "-", "–": "-", "＋": "+", "＊": "*", "／": "/",
                          "（": "(", "）": ")", "x": "*", "X": "*", "^": "**"})


class CalcError(ValueError):
    pass


def _check(v):
    if abs(v) > MAX_ABS or (v.denominator > MAX_ABS):
        raise CalcError("수가 너무 크다")
    return v


def _eval(node, src):
    if isinstance(node, ast.Expression):
        return _eval(node.body, src)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        # 숫자는 식에 적힌 글자 그대로 읽는다 — float를 거치면 17자리부터 틀린다
        # (123456789012.1234567이 6172839450606173/50000이 됐다)
        return _check(Fraction(ast.get_source_segment(src, node)))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _eval(node.operand, src)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        a, b = _eval(node.left, src), _eval(node.right, src)
        if isinstance(node.op, ast.Pow):
            if b.denominator != 1 or abs(b) > MAX_EXP:
                raise CalcError("지수는 절댓값 64 이하의 정수만")
            if a == 0 and b < 0:
                raise CalcError("0으로 나눔")
            return _check(a ** int(b))
        op = _OPS.get(type(node.op))
        if op is None:
            raise CalcError("지원하지 않는 연산")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and b == 0:
            raise CalcError("0으로 나눔")
        return _check(Fraction(op(a, b)))
    raise CalcError("숫자 · 사칙연산 · 괄호만 쓸 수 있다")


def evaluate(expr: str) -> Fraction:
    """계산식 → 정확한 값. 쓸 수 없는 식이면 CalcError."""
    s = expr.strip().translate(_SYMBOLS)
    s = _THOUSANDS.sub(lambda m: m.group().replace(",", ""), s)  # 1,234,000 → 1234000
    if not s or len(s) > MAX_EXPR:
        raise CalcError("빈 식 또는 너무 긴 식")
    if not re.fullmatch(r"[\d\s.+\-*/%()]+", s):
        raise CalcError("숫자 · 사칙연산 · 괄호만 쓸 수 있다")
    try:
        tree = ast.parse(s, mode="eval")
    except (SyntaxError, ValueError) as e:
        raise CalcError(f"식을 읽을 수 없다: {expr!r}") from e
    return _eval(tree, s)


def format_number(v: Fraction, places: int = 6) -> str:
    """정수면 그대로, 아니면 소수 6자리에서 반올림하고 끝의 0을 뗀다 (7/2 → 3.5, 1/3 → 0.333333).
    정수 연산만 쓴다 — float를 거치면 큰 수의 소수가 틀렸다(3000000000000/7 → …428589)."""
    a = abs(v) * 10 ** places
    scaled = (a.numerator * 2 + a.denominator) // (2 * a.denominator)  # 사사오입 (round()는 짝수 쪽으로 반올림)
    sign = "-" if v < 0 else ""
    whole, frac = divmod(scaled, 10 ** places)
    frac_s = f"{frac:0{places}d}".rstrip("0")
    if whole == 0 and not frac_s:
        return "0"
    return f"{sign}{whole}" + (f".{frac_s}" if frac_s else "")


def calculate(expr: str) -> str | None:
    """계산식 → 결과 문자열, 쓸 수 없는 식이면 None (그러면 모델이 쓰는 대로 둔다)."""
    try:
        return format_number(evaluate(expr))
    except (CalcError, ZeroDivisionError, OverflowError):
        return None


# 계산식 모양: 공백으로 시작·끝나지 않고, 숫자·괄호 뒤에 연산자가 하나 이상 (학습 데이터는 '<<47*38=')
_SHAPE = re.compile(r"[\d(.\-][\d.,()+\-*/%×÷^ ]*[\d)]")
_BINOP = re.compile(r"[\d)]\s*[+\-*/%×÷^]")


def pending_call(text: str, start: int = 0):
    """text[start:]에서 '<<식='이 열렸는데 아직 닫히지 않았으면 (식, '=' 위치) — 결과를 넣을 자리.
    '<<' 뒤에 '='가 아직 없거나 이미 '>>'로 닫혔으면 None. 식 모양이 아니면(비트 시프트 설명 '1 << 3 = 8',
    'a << b = c') 계산기 주석이 아니므로 None — 예전엔 '<< 3 ='에 3을 넣고 모델이 쓴 8을 버렸다."""
    i = text.rfind(OPEN, start)
    if i < 0 or CLOSE in text[i + len(OPEN):]:
        return None
    eq = text.find("=", i + len(OPEN))
    if eq < 0:
        return None
    expr = text[i + len(OPEN):eq]
    if not _SHAPE.fullmatch(expr) or not _BINOP.search(expr):
        return None
    return expr, eq


_INNER = MAX_EXPR + 40
_CALL = re.compile(r"<<[^<>]{0,%d}>>" % _INNER)
_CALL_PREFIX = re.compile(r"<<[^<>]{0,%d}>?" % _INNER)  # 아직 닫히지 않은, 주석이 될 수 있는 앞부분


def strip_calls(text: str) -> str:
    """계산기 주석을 지운다: '47 + 38 = <<47+38=85>>85' → '47 + 38 = 85'. 닫히지 않은 '<<'는 그대로."""
    return _CALL.sub("", text)


class CallHider:
    """스트리밍 출력에서 주석을 숨긴다 — 조각이 어디서 끊겨도 결과가 strip_calls(전체)와 같다.
    주석이 될 수 있는 '<<…'는 들고 있다가, 닫히면 버리고 아니면(다른 '<'·'>'가 끼거나 너무 길면) 내보낸다."""

    def __init__(self):
        self.buf = ""

    def push(self, piece: str) -> str:
        self.buf += piece
        out = []
        while self.buf:
            i = self.buf.find(OPEN)
            if i < 0:
                keep = 1 if self.buf.endswith("<") else 0  # 다음 조각이 '<'로 시작하면 '<<'가 된다
                out.append(self.buf[: len(self.buf) - keep])
                self.buf = self.buf[len(self.buf) - keep:]
                break
            out.append(self.buf[:i])
            self.buf = self.buf[i:]
            m = _CALL.match(self.buf)
            if m:
                self.buf = self.buf[m.end():]
            elif _CALL_PREFIX.fullmatch(self.buf):
                break  # 아직 모른다 — 다음 조각을 기다린다
            else:
                out.append(self.buf[0])  # 여기서 시작하는 주석은 없다 — 한 글자 내보내고 다음 자리부터
                self.buf = self.buf[1:]
        return "".join(out)

    def flush(self) -> str:
        s, self.buf = self.buf, ""
        return s


class CalcSession:
    """계산기를 끼운 생성의 상태 — 모델이 낸 토큰을 하나씩 받아(feed) 내보낼 조각과 다음 할 일을 정한다.

    generate_with_calculator(한 요청)와 서버의 배치 스케줄러(여러 요청을 한 forward로)가 같은 규칙을 쓰도록
    모델 호출과 분리했다. state:
      "run"      context()를 문맥으로 이어서 생성한다
      "restart"  결과를 넣어 답을 다시 토큰화했다 — context()로 다시 prefill하고(공통 접두부는 캐시 재사용)
                 budget()만큼 새로 생성한다
      "stop"     종료 토큰이 나왔다
      "end"      길이 한도 (finish()로 들고 있던 글자를 받는다)
    """

    def __init__(self, tok, prompt, max_new_tokens, *, stop_ids, max_seq_len, max_calls=MAX_CALLS):
        self.tok, self.prompt, self.max_new, self.L, self.max_calls = tok, list(prompt), max_new_tokens, \
            max_seq_len, max_calls
        self.stop_set = set(stop_ids or [])
        self.text, self.emitted, self.scan_from = "", 0, 0  # emitted: 내보낸 길이 / scan_from: 처리한 '<<' 다음
        self.answer_ids: list[int] = []
        self.calls: list[tuple[str, str]] = []
        self.n_model = 0
        self.dec = StreamDecoder(tok)
        self.state = "run" if self.budget() > 0 else "end"

    def context(self) -> list[int]:
        return self.prompt + self.answer_ids

    def budget(self) -> int:
        """이번 생성에서 낼 수 있는 토큰 수 (답 길이 상한과 문맥 창 중 작은 쪽)."""
        return min(self.max_new - len(self.answer_ids), self.L - len(self.prompt) - len(self.answer_ids))

    def _take(self):
        piece = self.text[self.emitted:]
        self.emitted = len(self.text)
        return piece

    def feed(self, tid: int) -> list[tuple[int | None, str]]:
        """모델이 낸 토큰 하나 → 내보낼 (토큰 id | None, 텍스트 조각) 목록. 뒤에 state를 볼 것."""
        self.n_model += 1
        if tid in self.stop_set:
            self.text += self.dec.flush()
            tail = self._take()
            self.state = "stop"
            return ([(None, tail)] if tail else []) + [(tid, "")]
        self.answer_ids.append(tid)
        self.text += self.dec.push(tid)
        call = pending_call(self.text, self.scan_from) if len(self.calls) < self.max_calls else None
        if call is not None:
            expr, eq = call
            result = calculate(expr)
            self.scan_from = eq + 1
            if result is not None:
                # '=' 뒤에 모델이 쓰려던 글자는 버리고 결과를 넣는다. 답 전체를 다시 토큰화해야
                # 학습 때(encode(답 전체))와 같은 토큰열이 된다
                self.text = self.text[: eq + 1] + result + CLOSE
                self.answer_ids = self.tok.encode(self.text)
                self.calls.append((expr.strip(), result))
                self.scan_from = len(self.text)
                self.dec = StreamDecoder(self.tok)
                if len(self.prompt) + len(self.answer_ids) >= self.L:
                    # 넣은 결과로 문맥 창이 찼다 — 창을 넘는 부분은 버린다 (다시 생성할 자리가 없다)
                    self.answer_ids = self.answer_ids[: self.L - len(self.prompt)]
                    self.state = "end"
                else:
                    self.state = "restart" if self.budget() > 0 else "end"
                return [(tid, self._take())]
        # 결과는 '='가 나온 바로 그 토큰에서 넣으므로, '=' 뒤의 글자는 내보내기 전에 버려진다
        return [(tid, self._take())]

    def finish(self) -> list[tuple[int | None, str]]:
        """길이 한도로 끝남 — 들고 있던 글자(잘린 UTF-8 바이트 포함)를 내보낸다."""
        self.state = "end"
        self.text += self.dec.flush()
        tail = self._take()
        return [(None, tail)] if tail else []

    def result(self):
        return {"tokens": self.n_model, "calls": self.calls, "text": self.text}


def generate_with_calculator(model, tok, ids, max_new_tokens, *, stop_ids, cache=None, max_calls=MAX_CALLS,
                             **gen_kw):
    """model.generate_stream과 같되 '<<식='이 나오면 계산 결과를 넣는다 (배치 1).

    (토큰 id, 텍스트 조각)을 yield한다. 계산기가 넣은 부분은 토큰 id가 None이다. 종료 토큰은 조각이 ''이다.
    끝나면 StopIteration.value로 {"tokens": 모델이 생성한 토큰 수, "calls": [(식, 결과)], "text": 답 전체}.
    max_new_tokens는 넣은 결과까지 포함한 답의 길이 상한이다 — 단 마지막에 넣은 결과는 자르지 않으므로 그만큼
    (결과와 '>>'의 몇 토큰) 넘을 수 있다. 문맥 창(max_seq_len)은 넘지 않는다.
    """
    device = model.tok_emb.weight.device
    if cache is None:
        cache = model.new_cache()
    s = CalcSession(tok, ids, max_new_tokens, stop_ids=stop_ids, max_seq_len=model.cfg.max_seq_len,
                    max_calls=max_calls)
    while s.state == "run":
        for t in model.generate_stream(torch.tensor([s.context()], device=device), s.budget(),
                                       stop_ids=stop_ids, cache=cache, **gen_kw):
            yield from s.feed(int(t))
            if s.state != "run":
                break
        if s.state == "stop":
            return s.result()
        if s.state == "restart":
            s.state = "run"
        else:  # 이번 생성이 길이 한도로 끝났다
            break
    yield from s.finish()
    return s.result()
