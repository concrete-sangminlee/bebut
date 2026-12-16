"""OpenAI 호환 API 서버 + 웹 채팅 UI — 표준 라이브러리만 쓴다.

OpenAI 형식을 따르는 이유: openai 파이썬/JS SDK, LangChain, Open WebUI 같은 기존 도구가
base_url만 바꾸면 그대로 붙는다. 프레임워크(FastAPI 등) 없이 http.server로 만든 건
이 저장소의 원칙(무거운 의존성 없음) 때문이다. 동시 요청은 스케줄러 스레드가 한 배치로 생성한다
(continuous batching — 요청마다 프리필한 뒤 진행 중인 요청 전부를 한 forward로 한 토큰씩 디코드하고, 끝난 요청은
빠지고 새 요청은 다음 step에 들어온다. 긴 프롬프트는 --prefill-chunk 토큰씩 나눠 디코드 step 사이에 넣는다).
예전엔 락으로 줄을 세워, 긴 답 하나가 끝날 때까지 다른 요청은 첫 토큰도 받지 못했다.

엔드포인트:
  GET  /                     웹 채팅 UI (web/chat.html)
  GET  /health               상태
  GET  /v1/models            모델 목록 (GET /v1/models/<이름>도)
  POST /v1/chat/completions  대화 (stream: true면 Server-Sent Events, logprobs · top_logprobs, n)
  POST /v1/completions       문장 이어쓰기 (베이스 모델용, 프롬프트 여러 개, logprobs · echo — lm-eval-harness의
                             local-completions가 쓰는 형식이라 이 서버로 바로 채점할 수 있다)

n > 1이면 답마다 따로 요청을 만들어 한 배치로 생성한다(seed를 주면 i번째 답은 seed+i). 스트리밍에서도
logprobs를 청크마다 싣는다. 지원하지 않는 요청은 조용히 무시하지 않고 400으로 알린다 (n > 16, stop 5개
이상, stream이 bool이 아님, 스트리밍 중 echo). 예전엔 n=3에 답 하나, logprobs=true에 null을 돌려줘 결과가
그럴듯해 보였다.

인증: --api-key를 주면 /v1/* 요청은 'Authorization: Bearer <키>'가 있어야 한다 (openai SDK의 api_key가
그대로 들어간다). CORS: 기본은 다른 출처의 브라우저 페이지에 열지 않는다 — 예전엔 'Access-Control-Allow-Origin:
*'이라 사용자가 연 아무 웹페이지나 이 서버로 생성하고 결과를 읽을 수 있었다. 다른 출처의 웹 UI를 붙이려면
--cors-origin.

사용:
  python serve.py --ckpt checkpoints/sft_1b/latest.pt            # http://127.0.0.1:8000
  python serve.py --ckpt ... --host 0.0.0.0 --api-key 비밀키       # 외부에 열 때는 키와 함께
  python serve.py --ckpt checkpoints/calc/sft_1b/latest.pt --calc     # 계산기 주석으로 학습한 모델 (calc.py)
  curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \\
       -d '{"messages":[{"role":"user","content":"안녕?"}],"stream":true}'

  from openai import OpenAI
  client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
"""

import argparse
import hmac
import json
import math
import os
import queue
import threading
import time
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import torch
import torch.nn.functional as F

from calc import CalcSession, CallHider
from chat import ROLES, StreamDecoder, fit_messages, nfc
from model import apply_repetition_penalty, sample_next
from sample import load_model, pick_device

UI_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", "chat.html")
MAX_BODY = 4 << 20  # 4MB — 이보다 큰 요청은 거절


class BadRequest(Exception):
    pass


TOP_LOGPROBS_MAX = 20  # OpenAI와 같은 상한
N_MAX = 16  # 한 요청에 받을 답 수(n)의 상한 — 답마다 배치의 한 자리(캐시 슬롯)를 쓴다
PROMPTS_MAX = 16  # /v1/completions가 한 요청에 받는 프롬프트 수의 상한 (프롬프트 수 × n도 이 값까지)


_END = object()  # 스케줄러 → stream: 이 요청의 생성이 끝났다


class _Job:
    """스케줄러가 돌리는 요청 하나. out으로 (토큰 id | None, 텍스트 조각 | None, logprob 항목 | None),
    예외, 또는 _END가 간다. 텍스트 조각이 None이면 stream이 토큰을 글자로 바꾼다 (계산기는 조각을 직접 준다)."""

    def __init__(self, ids, p, stop_ids, gen, top, calc):
        self.ids, self.p, self.stop_ids, self.gen, self.top, self.calc = ids, p, stop_ids, gen, top, calc
        self.out: queue.SimpleQueue = queue.SimpleQueue()
        self.cancelled = False  # stream 쪽이 세운다 (끊김 · stop 문자열)
        self.done = False
        self.fresh = self.restart = False
        self.slot = self.cache = self.session = self.seen = self.next_tok = self.feed = None
        self.left = self.cached = self.fed = 0

    def emit_all(self, items):
        for tid, piece in items:
            self.out.put((tid, piece, None))


class Engine:
    """모델 + 토크나이저 + 배치 스케줄러. HTTP와 무관한 생성 로직을 담아 테스트하기 쉽게 한다."""

    def __init__(self, model, tok, name="bebut", prefix_cache=True, cache_slots=4, calculator=False,
                 prefill_chunk=512):
        self.model, self.tok, self.name = model, tok, name
        # 한 스케줄러 바퀴에 프리필할 최대 토큰 수 (0이면 나누지 않음). 작을수록 긴 프롬프트가 들어올 때 다른
        # 스트림이 덜 끊기고, 클수록 그 프롬프트의 첫 토큰이 빨리 나온다
        self.prefill_chunk = max(0, int(prefill_chunk))
        self.prefill_chunks_max = 0  # 한 번에 넣은 최대 프리필 토큰 수 (진단·테스트용)
        # 계산기 도구(calc.py): 대화 답의 '<<식='에 계산 결과를 넣고, 응답에서는 주석을 숨긴다
        self.calculator = calculator
        # 모델을 쓰는 동안 잡는 락 — 스케줄러의 한 step(프리필 또는 배치 디코드)과 prompt_logprobs가 겹치지 않게
        self.lock = threading.Lock()
        # 요청 사이에 K·V를 재사용한다. 같은 대화를 이어가는 요청은 기록 전체를 다시 넣지만 앞부분이
        # 지난 요청과 같으므로 그 부분은 계산하지 않는다.
        # 캐시를 여러 개(slot) 두고 요청마다 공통 접두부가 가장 긴 것을, 없으면 가장 오래 안 쓴 것을 쓴다.
        # 예전엔 하나뿐이라, 대화 사이에 다른 요청이 하나만 끼어들어도(Open WebUI는 턴마다 제목·태그 생성
        # 요청을 따로 보낸다) 다음 턴이 기록 전체를 다시 계산했다(1.2B · 기록 1,000토큰: 0.23초 → 1.39초).
        # 슬롯 하나는 1.2B bf16에서 100MB이고 처음 쓸 때 잡힌다. 슬롯은 동시에 생성하는 자리이기도 하다 —
        # 진행 중인 요청마다 슬롯 하나를 혼자 쓰므로, 동시 요청은 슬롯 수(cache_slots)까지 한 배치로 돈다.
        # 캐시를 거친 logits는 fp32에서도 비트 단위로 같지는 않아(1e-7 수준) seed 샘플링이 드물게 다를 수
        # 있다 — 완전한 재현이 필요하면 --no-prefix-cache.
        self.caches = [model.new_cache() for _ in range(cache_slots)] if prefix_cache else []
        self._used = [0] * len(self.caches)
        self._clock = 0
        self.cache = None  # 마지막 요청이 쓴 캐시 (진단·테스트용)
        self.device = model.tok_emb.weight.device
        self.stop_ids = [tok.special_tokens["<|im_end|>"], tok.special_tokens["<|eos|>"]]
        # 스케줄러 (_run): 대기열의 요청을 프리필해 배치에 넣고, 배치 전체를 한 forward로 한 토큰씩 디코드한다
        self.max_batch = max(1, len(self.caches) or cache_slots)
        self._cv = threading.Condition()
        self._pending: deque[_Job] = deque()
        self._active: list[_Job] = []
        self._free = list(range(len(self.caches)))  # 진행 중인 요청이 쓰지 않는 슬롯
        self._worker = None
        self.max_batch_seen = 0  # 한 step에 함께 디코드한 최대 요청 수 (진단·테스트용)

    @property
    def in_flight(self):
        """대기 중이거나 생성 중인 요청 수."""
        with self._cv:
            return len(self._pending) + len(self._active)

    def _pick_cache(self, ids):
        """이 요청이 이어 가는 대화의 슬롯 — 슬롯에 든 토큰의 절반 이상이 공통 접두부인 슬롯 중 가장 긴 것.
        그런 슬롯이 없으면(새 대화, 끼어든 요청) 가장 오래 안 쓴 슬롯을 쓴다. 대화 템플릿의 머리
        ('<|im_start|>user\n')는 모든 요청에 공통이라, '가장 긴 공통 접두부'만 보면 끼어든 요청이 남의 대화를
        지운다. 다른 요청이 생성 중인 슬롯은 고르지 않는다 (스케줄러 스레드에서만 부른다)."""
        if not self._free:
            return None
        common = {i: self.caches[i].common_prefix(ids) for i in self._free}
        mine = [i for i in self._free if self.caches[i].tokens and common[i] * 2 >= len(self.caches[i].tokens)]
        if mine:
            best = max(mine, key=lambda i: (common[i], self._used[i]))
        else:
            best = min(self._free, key=self._used.__getitem__)
        self._clock += 1
        self._used[best] = self._clock
        self._free.remove(best)
        self.cache = self.caches[best]
        return best

    # ---------------- 요청 해석 ----------------

    def sampling(self, req, chat=True):
        def num(key, default, lo, hi, cast=float):
            v = req.get(key, default)
            if v is None:
                v = default
            try:
                if isinstance(v, bool) or not math.isfinite(float(v)):  # 1e400 → inf
                    raise ValueError
                v = cast(v)
            except (TypeError, ValueError, OverflowError):
                raise BadRequest(f"{key}는 유한한 숫자여야 합니다") from None
            if not lo <= v <= hi:
                raise BadRequest(f"{key}={v}는 [{lo}, {hi}] 범위를 벗어납니다")
            return v

        L = self.model.cfg.max_seq_len
        stop = req.get("stop") or []
        if isinstance(stop, str):
            stop = [stop]
        if not (isinstance(stop, list) and all(isinstance(s, str) and s for s in stop)):
            raise BadRequest("stop은 문자열 또는 문자열 목록이어야 합니다")
        if len(stop) > 4:  # 예전엔 앞 4개만 쓰고 나머지를 말없이 버렸다 (OpenAI는 400)
            raise BadRequest("stop은 4개까지입니다")
        if req.get("stream") is not None and not isinstance(req["stream"], bool):
            raise BadRequest("stream은 true/false여야 합니다")  # 문자열 "false"가 참으로 읽혔다
        n = req.get("n")
        n = 1 if n is None else n
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= N_MAX:
            raise BadRequest(f"n은 1~{N_MAX} 정수여야 합니다")
        echo = req.get("echo", False)
        if chat and echo or not isinstance(echo, bool):
            raise BadRequest("echo는 /v1/completions에서 true/false로만 씁니다")
        logprobs = self._logprobs_request(req, chat)
        if echo and req.get("stream"):
            raise BadRequest("echo는 stream: false에서만 지원합니다")
        if logprobs is not None and chat and self.calculator:
            # 계산기가 넣은 글자는 모델이 생성한 토큰이 아니라 로그확률이 없고, 숨긴 주석과 토큰이 어긋난다
            raise BadRequest("계산기(--calc)를 켠 서버의 대화 응답에는 logprobs를 지원하지 않습니다")
        # OpenAI는 max_tokens 대신 max_completion_tokens를 쓰라고 하고, 새 클라이언트는 그것만 보낸다
        mt_key = "max_completion_tokens" if req.get("max_completion_tokens") is not None else "max_tokens"
        temperature = num("temperature", 0.7, 0.0, 5.0)
        return dict(
            # 문맥 길이보다 큰 값은 거절하지 않고 맞춘다 — 실제 생성 길이는 남은 문맥이 정한다.
            # echo면 0도 받는다 (프롬프트의 로그확률만 — lm-eval-harness가 이렇게 채점한다)
            max_tokens=min(L, num(mt_key, 256, 0 if echo else 1, 1 << 20, int)),
            logprobs=logprobs, echo=echo,
            # 아주 작은 온도(1e-40 등)는 logits / T가 inf가 되어 샘플링이 죽는다 — greedy로 본다
            temperature=0.0 if temperature < 1e-4 else temperature,
            top_p=num("top_p", 0.95, 0.0, 1.0),
            top_k=num("top_k", 0, 0, self.model.cfg.vocab_size, int),
            min_p=num("min_p", 0.0, 0.0, 1.0),
            repetition_penalty=num("repetition_penalty", 1.0, 0.5, 3.0),
            seed=None if req.get("seed") is None else num("seed", 0, 0, 2**63 - 1, int),
            stop=stop, n=n,
        )

    @staticmethod
    def _logprobs_request(req, chat):
        """요청한 로그확률 → None(안 함) 또는 함께 돌려줄 상위 후보 수. chat: logprobs(bool) + top_logprobs(0~20),
        completions: logprobs(정수 0~20, 예전 API)."""
        lp, top = req.get("logprobs"), req.get("top_logprobs")
        if chat:
            if lp is not None and not isinstance(lp, bool):
                raise BadRequest("logprobs는 true/false여야 합니다")
            if top is not None:
                if not lp:
                    raise BadRequest("top_logprobs는 logprobs: true와 함께 씁니다")
                if isinstance(top, bool) or not isinstance(top, int) or not 0 <= top <= TOP_LOGPROBS_MAX:
                    raise BadRequest(f"top_logprobs는 0~{TOP_LOGPROBS_MAX} 정수여야 합니다")
            return (top or 0) if lp else None
        if lp is None:
            return None
        if isinstance(lp, bool) or not isinstance(lp, int) or not 0 <= lp <= TOP_LOGPROBS_MAX:
            raise BadRequest(f"logprobs는 0~{TOP_LOGPROBS_MAX} 정수여야 합니다")
        return lp

    def chat_prompt(self, req, max_tokens):
        msgs = req.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise BadRequest("messages는 비어 있지 않은 목록이어야 합니다")
        clean = []
        for m in msgs:
            role = m.get("role") if isinstance(m, dict) else None
            role = "system" if role == "developer" else role  # 새 OpenAI SDK·에이전트 프레임워크가 쓰는 이름
            if role not in ROLES:
                raise BadRequest(f"role은 {ROLES} 중 하나여야 합니다")
            content = m.get("content")
            if content is None:  # OpenAI 형식에서 유효하다 (도구 호출 뒤의 assistant 등)
                content = ""
            if isinstance(content, list):  # OpenAI의 [{type: text, text: ...}] 형식
                texts = [p.get("text", "") for p in content if isinstance(p, dict)]
                if not all(isinstance(t, str) for t in texts):
                    raise BadRequest("content의 text는 문자열이어야 합니다")
                content = "".join(texts)
            if not isinstance(content, str):
                raise BadRequest("content는 문자열이어야 합니다")
            clean.append({"role": role, "content": content})
        L = self.model.cfg.max_seq_len
        return fit_messages(self.tok, clean, max(L // 2, L - max_tokens))

    def text_prompt(self, req, max_tokens, n=1):
        """텍스트 완성 프롬프트 → 토큰 id 목록, 또는 프롬프트가 여러 개면(OpenAI처럼 문자열 · 토큰 id 목록의
        목록) 그 목록. 생성할 자리를 chat과 같은 규칙으로 남긴다 — 예전엔 늘 L-1토큰을 남겨, 긴 프롬프트면
        max_tokens와 무관하게 한 토큰만 생성했다."""
        prompt = req.get("prompt")
        L = self.model.cfg.max_seq_len
        keep = max(L // 2, L - max_tokens)
        if isinstance(prompt, list) and prompt and all(isinstance(x, (str, list)) for x in prompt):
            if len(prompt) == 1:
                return self._one_prompt(prompt[0], keep)
            if len(prompt) * n > PROMPTS_MAX:
                raise BadRequest(f"프롬프트 수 × n은 {PROMPTS_MAX}까지입니다")
            return [self._one_prompt(x, keep) for x in prompt]
        return self._one_prompt(prompt, keep)

    def _one_prompt(self, prompt, keep):
        # 토큰 id 목록도 받는다 (OpenAI API 형식 — lm-eval-harness가 미리 토큰화해 보낸다)
        if isinstance(prompt, list) and prompt and all(isinstance(t, int) and not isinstance(t, bool) for t in prompt):
            if not all(0 <= t < self.model.cfg.vocab_size for t in prompt):
                raise BadRequest(f"prompt의 토큰 id는 0~{self.model.cfg.vocab_size - 1}이어야 합니다")
            return prompt[-keep:]
        if not isinstance(prompt, str) or not prompt:
            raise BadRequest("prompt는 비어 있지 않은 문자열(또는 토큰 id 목록)이어야 합니다")
        return self.tok.encode(nfc(prompt))[-keep:]

    # ---------------- 생성 ----------------

    def stream(self, ids, p, chat=True, logprobs=None, on_job=None):
        """텍스트 조각을 yield 하고, 끝에 (finish_reason, 생성 토큰 수, 캐시 재사용 토큰 수)를 반환한다.

        생성은 스케줄러 스레드(_run)가 다른 요청과 한 배치로 하고, 여기서는 토큰을 받아 글자로 바꾼다.
        stop 문자열은 토큰 경계와 무관하게 나타나므로, 가장 긴 stop 길이-1 글자만큼은
        출력하지 않고 들고 있다가 stop이 아님이 확인되면 내보낸다.
        logprobs(목록)를 주면 생성한 토큰마다 (id, 로그확률, 상위 후보[(id, 로그확률)])를 담는다 — 모델의 원래
        분포(온도·필터 적용 전)의 로그확률이다.
        이 생성기를 닫거나(클라이언트가 끊음) stop 문자열로 끝나면 요청을 취소해 배치에서 뺀다.
        on_job은 제출 직전의 _Job을 받는다 — 다른 스레드가 이 요청을 취소할 수 있게(stream_many).
        """
        stop_ids = self.stop_ids if chat else [self.tok.special_tokens["<|eos|>"]]
        if p["max_tokens"] == 0:  # echo로 프롬프트만 채점하는 요청
            return "length", 0, 0
        gen = None
        if p["seed"] is not None:
            gen = torch.Generator(device=self.device).manual_seed(int(p["seed"]))
        use_calc = self.calculator and chat
        job = _Job(list(ids), p, stop_ids, gen, p["logprobs"] if logprobs is not None else None, use_calc)
        hold = max((len(s) for s in p["stop"]), default=1) - 1
        dec = StreamDecoder(self.tok)
        hider = CallHider() if use_calc else None
        buf, n, finish = "", 0, "length"
        if on_job is not None:
            on_job(job)
        self._submit(job)
        try:
            while True:
                item = job.out.get()
                if item is _END:
                    break
                if isinstance(item, BaseException):
                    raise item
                tid, piece, entry = item
                if tid is not None:
                    n += 1
                if tid in stop_ids:
                    finish = "stop"
                    if hider is not None:  # 주석이 아니었던 '<<…' · 끝의 '<'를 들고 있었다면 내보낸다
                        buf += hider.flush()
                        hit = min((buf.find(s) for s in p["stop"] if s in buf), default=-1)
                        if hit >= 0:
                            buf = buf[:hit]
                    break
                if piece is None:
                    piece = dec.push(tid)
                    if logprobs is not None:
                        logprobs.append(entry)
                buf += hider.push(piece) if hider is not None else piece
                hit = min((buf.find(s) for s in p["stop"] if s in buf), default=-1)
                if hit >= 0:
                    buf, finish = buf[:hit], "stop"
                    break
                if len(buf) > hold:
                    yield buf[: len(buf) - hold]
                    buf = buf[len(buf) - hold:]
        finally:
            job.cancelled = True  # 이미 끝났으면 아무 일도 없다
        if finish == "length":
            buf += dec.flush()
            if hider is not None:
                buf += hider.flush()
        if buf:
            yield buf
        return finish, n, job.cached

    # ---------------- 스케줄러 ----------------

    def _submit(self, job):
        with self._cv:
            self._pending.append(job)
            if self._worker is None:
                self._worker = threading.Thread(target=self._run, name="bebut-scheduler", daemon=True)
                self._worker.start()

    def _run(self):
        """요청을 받아 배치로 생성한다 (continuous batching). 한 바퀴마다:
        1. 빈 자리만큼 대기열에서 받아 프리필하고 첫 토큰을 뽑는다 (요청마다 따로 — 프롬프트 길이가 달라서).
           한 바퀴에 prefill_chunk 토큰까지만 넣어, 긴 프롬프트는 여러 바퀴에 걸쳐 들어간다
        2. 진행 중인 요청 전부의 다음 토큰을 model.decode_batch 한 번으로 넣고 행마다 제 설정으로 뽑는다
        끝난·취소된 요청은 그 자리에서 빠지고, 새 요청은 다음 바퀴에 들어온다 — 긴 답이 짧은 답을 막지 않는다.
        할 일이 없으면 스레드가 끝난다 (다음 요청이 새로 띄운다)."""
        try:
            self._loop()
        except BaseException as e:  # 스케줄러 자체의 버그 — 기다리는 요청이 영원히 멈추지 않게 모두 알린다
            with self._cv:
                for job in self._active + list(self._pending):
                    job.out.put(e if isinstance(e, Exception) else RuntimeError("스케줄러가 멈췄습니다"))
                    job.out.put(_END)
                self._active.clear()
                self._pending.clear()
                self._free = list(range(len(self.caches)))
                self._worker = None
            raise

    def _loop(self):
        while True:
            with self._cv:
                self._retire_cancelled()
                while self._pending and len(self._active) < self.max_batch:
                    job = self._pending.popleft()
                    if job.cancelled:
                        job.out.put(_END)
                    else:
                        self._active.append(job)
                        job.fresh = True
                if not self._active:
                    self._worker = None
                    return
                active = list(self._active)
            for job in active:  # 새로 들어온 요청, 계산 결과를 넣어 다시 프리필할 요청
                if (job.fresh or job.restart) and not job.cancelled:
                    self._guard([job], self._begin)
            # 프리필은 한 바퀴에 prefill_chunk 토큰까지만 — 긴 프롬프트가 들어와도 다른 요청의 디코드가 그 청크
            # 하나만큼만 멈춘다 (예전엔 프롬프트 전체를 다 넣을 때까지 모든 스트림이 멈췄다)
            room = self.prefill_chunk or float("inf")
            for job in active:
                if job.feed is not None and not job.done and not job.cancelled and room > 0:
                    n = int(min(room, len(job.feed) - job.fed))
                    self._guard([job], lambda js, n=n: self._prefill_chunk(js[0], n))
                    room -= n
            rows = [j for j in active if j.next_tok is not None and not j.done and not j.cancelled]
            if rows:
                self._guard(rows, self._decode)
            with self._cv:
                for job in active:
                    if job.done:
                        self._release(job)

    def _retire_cancelled(self):
        for job in [j for j in self._active if j.cancelled]:
            job.done = True
            self._release(job)

    def _release(self, job):
        if job in self._active:
            self._active.remove(job)
            if job.slot is not None:
                self._free.append(job.slot)
            job.out.put(_END)

    def _guard(self, jobs, fn):
        """모델 호출의 예외는 그 호출에 든 요청들에만 알린다 (다른 요청과 스케줄러는 계속 돈다). K·V가
        어중간하게 쓰였을 수 있으므로 그 캐시는 비운다."""
        try:
            fn(jobs)
        except Exception as e:  # noqa: BLE001 — 요청을 보낸 쪽(stream)에서 다시 던진다
            for job in jobs:
                if job.cache is not None:
                    job.cache.pos, job.cache.tokens = 0, []
                job.done = True
                job.out.put(e)

    def _begin(self, jobs):
        """새 요청(또는 계산 결과를 넣은 요청)의 프리필을 준비한다 — generate_stream의 앞부분과 같은 규칙:
        생성 길이는 min(max_tokens, max_seq_len - 문맥), 반복 벌점은 문맥의 토큰에서 종료 토큰을 뺀 것.
        캐시에 없는 부분(job.feed[job.fed:])은 _prefill_chunk가 나눠 넣는다."""
        (job,) = jobs
        L = self.model.cfg.max_seq_len
        first = job.fresh
        if job.fresh:
            job.fresh = False
            if job.calc:
                job.session = CalcSession(self.tok, job.ids, job.p["max_tokens"], stop_ids=job.stop_ids,
                                          max_seq_len=L)
            if self.caches:
                with self._cv:
                    job.slot = self._pick_cache(job.ids)
                job.cache = self.caches[job.slot]
        job.restart = False
        ctx = job.session.context() if job.session is not None else job.ids
        left = job.session.budget() if job.session is not None else min(job.p["max_tokens"], L - len(ctx))
        if left <= 0:
            if job.session is not None:
                job.emit_all(job.session.finish())
            job.done = True
            return
        if job.cache is None:
            # 프리픽스 캐시를 끈 서버: 요청마다 새 캐시 (계산기는 결과를 넣어 길어질 수 있어 문맥 창 전체)
            job.cache = self.model.new_cache(None if job.calc else len(ctx) + left)
        start = job.cache.reuse(ctx)
        if first:
            job.cached = start  # 재사용한 프롬프트 토큰 수 (계산 결과를 넣은 뒤의 재프리필은 세지 않는다)
        job.left = left
        job.seen = None
        rp = job.p["repetition_penalty"]
        if rp != 1.0:
            job.seen = torch.zeros(1, self.model.cfg.vocab_size, dtype=torch.bool, device=self.device)
            job.seen[0, ctx] = True
            job.seen[0, job.stop_ids] = False  # 종료 토큰은 벌점에서 뺀다 (generate_stream과 같은 이유)
        job.feed, job.fed = list(ctx), start

    def _prefill_chunk(self, job, n):
        """문맥의 다음 n토큰을 캐시 뒤에 넣는다. 마지막 청크면 그 logits로 첫 토큰을 뽑는다. 캐시의 tokens는
        청크마다 넣은 데까지로 맞춘다 (중간에 취소돼도 다음 요청이 그 접두부를 재사용할 수 있게)."""
        ctx, a = job.feed, job.fed
        b = min(len(ctx), a + n)
        with self.lock, torch.no_grad():
            logits = self.model._step(torch.tensor([ctx[a:b]], device=self.device), job.cache)
        job.fed = b
        job.cache.tokens = ctx[:b]
        self.prefill_chunks_max = max(self.prefill_chunks_max, b - a)
        if b == len(ctx):
            job.feed = None
            self._sample(job, logits)

    def _decode(self, jobs):
        with self.lock:
            logits = self.model.decode_batch([j.next_tok for j in jobs], [j.cache for j in jobs])
        self.max_batch_seen = max(self.max_batch_seen, len(jobs))
        for i, job in enumerate(jobs):
            job.cache.tokens.append(job.next_tok)
            # 뽑기의 예외는 그 행만 — forward는 이미 끝나 다른 행의 캐시는 멀쩡하다 (예전엔 배치 전체가 실패했다)
            self._guard([job], lambda js, row=logits[i:i + 1]: self._sample(js[0], row))

    def _sample(self, job, logits):
        """logits (1, V) → 다음 토큰을 뽑아 내보내고, 다음에 할 일(디코드 · 다시 프리필 · 끝)을 정한다."""
        p = job.p
        lp = F.log_softmax(logits[0].float(), dim=-1) if job.top is not None else None
        if job.seen is not None:
            logits = apply_repetition_penalty(logits, job.seen, p["repetition_penalty"])
        nxt = sample_next(logits, p["temperature"], p["top_p"], p["top_k"], p["min_p"], job.gen)
        tid = int(nxt)
        job.left -= 1
        job.next_tok = None
        if job.session is None:
            job.out.put((tid, None, _token_logprob(lp, tid, job.top) if lp is not None else None))
            if tid in job.stop_ids or job.left == 0:
                job.done = True
                return
        else:
            s = job.session
            job.emit_all(s.feed(tid))
            if s.state == "restart":
                s.state = "run"
                job.restart = True
                return
            if s.state == "stop":
                job.done = True
                return
            if s.state == "end" or job.left == 0:
                job.emit_all(s.finish())
                job.done = True
                return
        if job.seen is not None:
            job.seen[0, tid] = True
            job.seen[0, job.stop_ids] = False
        job.next_tok = tid

    def complete(self, ids, p, chat=True, logprobs=None):
        it = self.stream(ids, p, chat, logprobs)
        pieces = []
        while True:
            try:
                pieces.append(next(it))
            except StopIteration as e:
                return "".join(pieces), *e.value

    def stream_many(self, ids, p, chat=True, want_logprobs=False):
        """같은 프롬프트로 답 p["n"]개를 함께 생성한다 — 답마다 별도 요청으로 스케줄러에 넣어 한 배치로 돈다.
        (index, 텍스트 조각 | None, 새로 생긴 logprob 항목 | None, 결과 | None)을 yield 한다. 텍스트 조각과
        함께 오는 항목은 그 조각까지 생성한 토큰의 것이다. 답 하나가 끝나면 조각 None과 남은 항목, 결과
        (finish_reason, 생성 토큰 수, 캐시 재사용 토큰 수)가 온다. seed를 주면 i번째 답은 seed+i라 0번 답은
        n=1 요청과 같다. n=1이면 스레드 없이 stream을 그대로 돈다. 이 생성기를 닫으면 남은 답을 모두 취소한다.
        ids가 프롬프트 여러 개(토큰 id 목록의 목록)면 k번째 프롬프트의 j번째 답이 index k·n+j다 (OpenAI와 같다)."""
        prompts = ids if ids and isinstance(ids[0], list) else [ids]
        n = p.get("n", 1)
        total = len(prompts) * n

        def drive(i, pi, on_job):
            lp = [] if want_logprobs else None
            it, sent = self.stream(prompts[i // n], pi, chat, lp, on_job), 0

            def new():
                nonlocal sent
                out = lp[sent:] if lp is not None else None
                sent = len(lp) if lp is not None else 0
                return out
            try:
                while True:
                    try:
                        piece = next(it)
                    except StopIteration as e:
                        yield i, None, new(), e.value
                        return
                    yield i, piece, new(), None
            finally:
                it.close()  # 끊긴 클라이언트 → 요청 취소

        if total == 1:
            yield from drive(0, p, None)
            return

        events: queue.SimpleQueue = queue.SimpleQueue()
        jobs, guard, closed = [], threading.Lock(), [False]

        def on_job(job):
            with guard:
                job.cancelled = closed[0]  # 이미 닫힌 뒤에 제출되는 답은 곧바로 빠진다
                jobs.append(job)

        def run(i, pi):
            try:
                for ev in drive(i, pi, on_job):
                    events.put(ev)
            except BaseException as e:  # noqa: BLE001 — 소비하는 쪽에서 다시 던진다
                events.put((i, e, None, None))

        for i in range(total):
            j = i % n
            pi = p if p["seed"] is None or j == 0 else {**p, "seed": (p["seed"] + j) % 2**63}
            threading.Thread(target=run, args=(i, pi), name=f"bebut-choice-{i}", daemon=True).start()
        try:
            left = total
            while left:
                ev = events.get()
                if isinstance(ev[1], BaseException):
                    raise ev[1]
                left -= ev[3] is not None
                yield ev
        finally:
            with guard:
                closed[0] = True
                for job in jobs:
                    job.cancelled = True

    def complete_many(self, ids, p, chat=True, want_logprobs=False):
        """stream_many를 끝까지 돌려 답마다 (텍스트, logprob 항목 | None, finish, 토큰 수, 캐시 재사용) 목록."""
        n = p.get("n", 1) * (len(ids) if ids and isinstance(ids[0], list) else 1)
        texts, entries, results = [[] for _ in range(n)], [[] if want_logprobs else None for _ in range(n)], [None] * n
        for i, piece, new, result in self.stream_many(ids, p, chat, want_logprobs):
            if piece:
                texts[i].append(piece)
            if new:
                entries[i] += new
            if result is not None:
                results[i] = result
        return [("".join(texts[i]), entries[i], *results[i]) for i in range(n)]

    @torch.no_grad()
    def prompt_logprobs(self, ids, top):
        """프롬프트 토큰마다 앞 문맥에서의 로그확률 (첫 토큰은 None) — /v1/completions의 echo.
        위치를 나눠 lm_head를 건다 (64K vocab logits를 2048위치 한 번에 만들면 512MB다)."""
        out = [(ids[0], None, [])]  # 첫 토큰은 앞 문맥이 없다 (OpenAI도 None)
        with self.lock:
            x = torch.tensor([ids], device=self.device)
            h = self.model.hidden_states(x)[0]
            for s in range(0, len(ids) - 1, 256):
                lp = F.log_softmax(self.model.lm_head(h[s:min(s + 256, len(ids) - 1)]).float(), dim=-1)
                out += [_token_logprob(row, ids[s + 1 + j], top) for j, row in enumerate(lp)]
        return out


def _token_logprob(lp, tid, top):
    """로그확률 벡터(V,) → (토큰, 로그확률, 상위 top개 [(토큰, 로그확률)])."""
    alts = []
    if top:
        v, i = torch.topk(lp, top)
        alts = list(zip(i.tolist(), v.tolist()))
    return tid, float(lp[tid]), alts


def _token_text(tok, tid):
    """토큰 하나의 문자열과 바이트 (byte-level BPE 토큰은 글자 중간에서 끊길 수 있어 bytes도 준다)."""
    # 토크나이저에 없는 id(모델 vocab이 더 큰 경우의 빈 자리)는 빈 문자열로
    b = tok.id_to_special[tid].encode("utf-8") if tid in tok.id_to_special else tok.vocab.get(tid, b"")
    return b.decode("utf-8", errors="replace"), list(b)


def chat_logprobs(tok, entries):
    """OpenAI chat 형식: {"content": [{token, logprob, bytes, top_logprobs: [...]}, ...]}."""
    def one(tid, lp):
        text, b = _token_text(tok, tid)
        return {"token": text, "logprob": lp, "bytes": b}
    return {"content": [{**one(t, lp), "top_logprobs": [one(a, alp) for a, alp in alts]} for t, lp, alts in entries]}


def completion_logprobs(tok, entries, start=0):
    """예전 completions 형식: tokens · token_logprobs · top_logprobs · text_offset."""
    tokens, offsets, pos = [], [], start
    for t, _, _ in entries:
        text = _token_text(tok, t)[0]
        tokens.append(text)
        offsets.append(pos)
        pos += len(text)
    return {"tokens": tokens, "token_logprobs": [e[1] for e in entries],
            "top_logprobs": [None if e[1] is None else {_token_text(tok, a)[0]: alp for a, alp in e[2]}
                             for e in entries], "text_offset": offsets}


def usage(prompt_tokens, completion_tokens, cached_tokens):
    """OpenAI 형식 usage. cached_tokens = 프리픽스 캐시로 다시 계산하지 않은 프롬프트 토큰."""
    return {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached_tokens}}


def make_handler(engine: Engine, verbose=False, api_key=None, cors_origin=None):
    get_routes = {"/", "/index.html", "/health", "/v1/models"}
    post_routes = {"/v1/chat/completions": True, "/v1/completions": False}

    class Handler(BaseHTTPRequestHandler):
        server_version = "bebut"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            if verbose:
                super().log_message(fmt, *args)

        # ---------------- 응답 도우미 ----------------

        def _json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._cors()
            self.end_headers()
            self.wfile.write(body)

        def _error(self, code, msg, etype="invalid_request_error"):
            self._json(code, {"error": {"message": msg, "type": etype, "code": None}})

        def _cors(self):
            if not cors_origin:  # 기본: 다른 출처의 브라우저 페이지에 열지 않는다 (같은 출처의 웹 UI는 상관없다)
                return
            self.send_header("Access-Control-Allow-Origin", cors_origin)
            # 브라우저가 요청한 헤더를 그대로 허락한다 — openai JS SDK는 X-Stainless-* 헤더도 보낸다
            asked = self.headers.get("Access-Control-Request-Headers")
            self.send_header("Access-Control-Allow-Headers", asked or "Content-Type, Authorization")

        def _route(self):
            """쿼리 문자열과 끝의 /를 뗀 경로 (예전엔 ?api-version=… 이나 /가 붙으면 404였다)."""
            return urlsplit(self.path).path.rstrip("/") or "/"

        def _authorized(self, path):
            """--api-key가 있으면 /v1/*는 Bearer 키가 맞아야 한다 (상수 시간 비교)."""
            if not api_key or not path.startswith("/v1/"):
                return True
            got = self.headers.get("Authorization", "")
            if got.startswith("Bearer ") and hmac.compare_digest(got[7:].encode(), api_key.encode()):
                return True
            self._json(401, {"error": {"message": "API 키가 없거나 틀렸습니다 (Authorization: Bearer <키>)",
                                       "type": "invalid_request_error", "code": "invalid_api_key"}})
            return False

        def _method_not_allowed(self, allow):
            body = json.dumps({"error": {"message": f"이 경로는 {allow}만 받습니다", "type": "invalid_request_error",
                                         "code": None}}, ensure_ascii=False).encode()
            self.send_response(405)
            self.send_header("Allow", allow)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._cors()
            self.end_headers()
            self.wfile.write(body)

        def _sse_start(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self._cors()
            self.end_headers()
            self.close_connection = True

        def _sse(self, obj):
            data = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
            self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
            self.wfile.flush()

        # ---------------- 라우팅 ----------------

        def do_OPTIONS(self):  # CORS preflight — 브라우저의 다른 출처 페이지에서 부를 때
            self.send_response(204)
            self._cors()
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_HEAD(self):  # 상태 확인용 — 본문 없이 GET과 같은 상태 코드
            path = self._route()
            ok = path in get_routes or path.startswith("/v1/models/")
            self.send_response(200 if ok else 404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            path = self._route()
            if not self._authorized(path):
                return
            if path in post_routes:
                return self._method_not_allowed("POST")
            if path in ("/", "/index.html"):
                try:
                    body = open(UI_PATH, "rb").read()
                except OSError:
                    return self._error(404, "web/chat.html이 없습니다")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/health":
                self._json(200, {"status": "ok", "model": engine.name, "calculator": engine.calculator,
                                 # 스케줄러: 한 배치의 최대 요청 수 · 지금 대기 중이거나 생성 중인 요청 수
                                 "max_batch": engine.max_batch, "in_flight": engine.in_flight,
                                 "prefill_chunk": engine.prefill_chunk})
            elif path == "/v1/models":
                self._json(200, {"object": "list", "data": [self._model_card()]})
            elif path.startswith("/v1/models/"):  # client.models.retrieve(이름)
                name = path[len("/v1/models/"):]
                if name != engine.name:
                    return self._error(404, f"없는 모델: {name}")
                self._json(200, self._model_card())
            else:
                self._error(404, f"없는 경로: {self.path}")

        def _model_card(self):
            return {"id": engine.name, "object": "model", "created": 0, "owned_by": "bebut",
                    "context_length": engine.model.cfg.max_seq_len}

        def do_POST(self):
            # 본문은 경로와 무관하게 먼저 읽는다. 안 읽고 응답하면 keep-alive 연결에 남은
            # 본문 바이트가 다음 요청의 첫 줄로 해석된다.
            if self.headers.get("Transfer-Encoding"):
                # chunked 본문은 지원하지 않는다. 예전엔 Content-Length 0으로 보고 응답한 뒤, 남은 청크를
                # 같은 연결의 다음 요청으로 읽어 응답이 두 개 나갔다
                self.close_connection = True
                return self._error(411, "Transfer-Encoding은 지원하지 않습니다 — Content-Length를 보내세요")
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if n < 0 or n > MAX_BODY:
                self.close_connection = True
                return self._error(413 if n > MAX_BODY else 400, "Content-Length가 잘못됐거나 너무 큽니다")
            raw = self.rfile.read(n)
            path = self._route()
            if not self._authorized(path):
                return
            if path in get_routes or path.startswith("/v1/models/"):
                return self._method_not_allowed("GET")
            if path not in post_routes:
                return self._error(404, f"없는 경로: {self.path}")
            chat = post_routes[path]
            try:
                req = json.loads(raw or b"{}")
                if not isinstance(req, dict):
                    raise BadRequest("JSON 객체를 보내야 합니다")
                if not isinstance(req.get("stream_options") or {}, dict):
                    raise BadRequest("stream_options는 객체여야 합니다")
                p = engine.sampling(req, chat)
                ids = (engine.chat_prompt(req, p["max_tokens"]) if chat
                       else engine.text_prompt(req, p["max_tokens"], p["n"]))
            except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
                # RecursionError: 아주 깊게 중첩된 JSON — 예전엔 핸들러가 죽어 응답 없이 연결이 끊겼다
                return self._error(400, "UTF-8 JSON 형식이 아닙니다")
            except (BadRequest, ValueError) as e:  # ValueError: 프롬프트를 만들 수 없는 요청 (예: 예산 초과)
                return self._error(400, str(e))

            rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
            created = int(time.time())
            obj = "chat.completion" if chat else "text_completion"
            base = {"id": rid, "created": created, "model": engine.name}

            want = p["logprobs"] is not None
            prompts = ids if ids and isinstance(ids[0], list) else [ids]  # /v1/completions는 여러 개일 수 있다
            n = p["n"] * len(prompts)  # 답(choice) 수 — k번째 프롬프트의 j번째 답이 index k·n+j
            n_prompt = sum(len(x) for x in prompts)
            chunk_obj = obj + (".chunk" if chat else "")

            if req.get("stream"):
                self._sse_start()
                it = engine.stream_many(ids, p, chat, want)
                offsets = [0] * n  # completions logprobs의 text_offset — 답마다 지금까지 나간 토큰 글자 수
                n_out = cached = 0
                try:
                    if chat:  # OpenAI는 답마다 첫 청크에 role을 보낸다
                        for i in range(n):
                            self._sse({**base, "object": chunk_obj, "choices": [
                                {"index": i, "delta": {"role": "assistant", "content": ""}, "logprobs": None,
                                 "finish_reason": None}]})
                    for i, piece, entries, result in it:
                        lp = None
                        if want and (entries or piece):
                            if chat:
                                lp = chat_logprobs(engine.tok, entries)
                            else:
                                lp = completion_logprobs(engine.tok, entries, offsets[i])
                                offsets[i] += sum(len(t) for t in lp["tokens"])
                        finish = None
                        if result is not None:
                            finish = result[0]
                            n_out += result[1]
                            if i % p["n"] == 0:  # 재사용한 프롬프트 토큰 — 프롬프트마다 첫 답의 것을 더한다
                                cached += result[2]
                        choice = {"index": i, "logprobs": lp, "finish_reason": finish}
                        if chat:
                            choice["delta"] = {"content": piece} if piece is not None else {}
                        else:
                            choice["text"] = piece or ""
                        self._sse({**base, "object": chunk_obj, "choices": [choice]})
                    if (req.get("stream_options") or {}).get("include_usage"):
                        # OpenAI와 같이: choices가 빈 마지막 청크에 usage를 싣는다
                        self._sse({**base, "object": chunk_obj, "choices": [], "usage": usage(n_prompt, n_out, cached)})
                    self._sse("[DONE]")
                except (BrokenPipeError, ConnectionResetError):
                    it.close()  # 클라이언트가 끊으면 그 요청(답 전부)을 배치에서 뺀다
                except Exception as e:  # 헤더(200)는 이미 나갔다 — 오류 이벤트와 [DONE]으로 알린다
                    it.close()
                    print(f"생성 중 오류: {type(e).__name__}: {e}", flush=True)
                    try:
                        self._sse({"error": {"message": f"생성 중 오류: {type(e).__name__}",
                                             "type": "server_error", "code": None}})
                        self._sse("[DONE]")
                    except OSError:
                        pass
                return

            try:
                outs = engine.complete_many(ids, p, chat, want)
                echoed = [engine.prompt_logprobs(x, p["logprobs"]) if p["echo"] and want else None for x in prompts]
            except Exception as e:  # 예전엔 핸들러가 죽어 응답 없이 연결이 끊겼다
                print(f"생성 중 오류: {type(e).__name__}: {e}", flush=True)
                return self._error(500, f"생성 중 오류: {type(e).__name__}", "server_error")
            choices = []
            for i, (text, entries, finish, _, _) in enumerate(outs):
                k = i // p["n"]  # 이 답의 프롬프트
                prompt_text = engine.tok.decode(prompts[k]) if p["echo"] and not chat else ""
                if chat:
                    choices.append({"index": i, "message": {"role": "assistant", "content": text},
                                    "finish_reason": finish,
                                    "logprobs": chat_logprobs(engine.tok, entries) if want else None})
                else:
                    lp = completion_logprobs(engine.tok, (echoed[k] or []) + entries) if want else None
                    choices.append({"index": i, "text": prompt_text + text, "finish_reason": finish, "logprobs": lp})
            n_out = sum(o[3] for o in outs)
            cached = sum(o[4] for o in outs[::p["n"]])  # 프롬프트마다 첫 답이 재사용한 프롬프트 토큰
            self._json(200, {**base, "object": obj, "choices": choices, "usage": usage(n_prompt, n_out, cached)})

    return Handler


def make_server(engine, host="127.0.0.1", port=8000, verbose=False, api_key=None, cors_origin=None):
    return ThreadingHTTPServer((host, port), make_handler(engine, verbose, api_key, cors_origin))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    ap.add_argument("--host", default="127.0.0.1",
                    help="외부에 열려면 0.0.0.0 (인증이 없으니 신뢰하는 네트워크에서만)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--name", default=None, help="API에 노출할 모델 이름")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", choices=["auto", "fp32", "bf16"], default="auto")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--no-prefix-cache", action="store_true",
                    help="요청 사이 KV 캐시 재사용 끄기 (seed 샘플링을 비트 단위로 재현해야 할 때)")
    ap.add_argument("--cache-slots", type=int, default=4,
                    help="대화별로 따로 둘 프리픽스 캐시 수 = 한 배치로 동시에 생성할 요청 수 (슬롯당 1.2B bf16 100MB)")
    ap.add_argument("--prefill-chunk", type=int, default=512,
                    help="한 step에 넣을 최대 프리필 토큰 수 — 긴 프롬프트가 다른 스트림을 멈추는 상한 (0: 안 나눔)")
    ap.add_argument("--api-key", default=os.environ.get("BEBUT_API_KEY"),
                    help="주면 /v1/* 요청에 'Authorization: Bearer <키>'가 있어야 한다 (환경변수 BEBUT_API_KEY)")
    ap.add_argument("--cors-origin", default=None,
                    help="다른 출처의 브라우저 페이지에 열 때 그 출처 (예: http://localhost:3000, 모두는 '*')")
    ap.add_argument("--calc", action="store_true",
                    help="계산기 도구: 대화 답의 '<<식='에 계산 결과를 넣는다 (계산기 주석으로 학습한 모델용, calc.py)")
    args = ap.parse_args()

    device = pick_device(args.device)
    dtype = {"auto": None, "fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    model, tok = load_model(args.ckpt, args.tokenizer, device, dtype)
    name = args.name or f"bebut-{model.meta.get('config', 'model')}"
    srv = make_server(Engine(model, tok, name, prefix_cache=not args.no_prefix_cache, cache_slots=args.cache_slots,
                             calculator=args.calc, prefill_chunk=args.prefill_chunk),
                      args.host, args.port, args.verbose, args.api_key, args.cors_origin)
    print(f"{name} 서빙 중 — http://{args.host}:{args.port}  (device {device}, "
          f"{next(model.parameters()).dtype}) | Ctrl+C 종료", flush=True)
    if args.host not in ("127.0.0.1", "localhost") and not args.api_key:
        print("경고: 인증 없는 서버를 외부에 열었습니다 — --api-key를 주세요", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
