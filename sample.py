"""체크포인트에서 텍스트 생성. --chat이면 SFT 모델용 대화 모드.

생성은 토큰이 나오는 대로 바로 출력한다(스트리밍). 대화 기록은 컨텍스트 창
(max_seq_len)에 맞게 오래된 턴부터 잘라 넣는다.

사용 예:
  python sample.py --ckpt checkpoints/base_1b/latest.pt --prompt "대한민국의 수도는"
  python sample.py --ckpt checkpoints/sft_1b/latest.pt --chat
  python sample.py --ckpt checkpoints/sft_1b/latest.pt --chat --repetition-penalty 1.1
  python sample.py --ckpt checkpoints/calc/sft_1b/latest.pt --chat --calc   # 계산기 주석으로 학습한 모델

대화 중 명령: /reset (기록 지우기), /system <내용> (시스템 프롬프트), /exit
"""

import argparse
import importlib
import os
import pickle
import sys
import time

import torch

from calc import CallHider, generate_with_calculator
from chat import StreamDecoder, fit_messages, nfc
from model import GPT
from tokenizer.bpe import ByteBPETokenizer


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def device_type_of(device: str) -> str:
    """'cuda:1' → 'cuda' (autocast·fused AdamW용). 예전 sft.py·dpo.py는 문자열이 정확히 'cuda'일
    때만 CUDA로 봐서 --device cuda:0이면 autocast 대상이 'mps'가 되어 bf16 없이 fp32로 돌았다."""
    return torch.device(device).type


def load_checkpoint(path):
    """체크포인트를 CPU로 읽는다.

    weights_only=True(텐서·기본 자료형만 허용)로 읽는다 — 임의 코드를 실행할 수 있는 pickle을
    피한다. 이 저장소가 쓰는 체크포인트는 전부 여기에 해당한다. 예전엔 실패하면 경고 한 줄만 찍고
    weights_only=False로 다시 읽어, 받은 .pt 파일 하나로 serve.py · eval_milestones.py(폴더의
    step_*.pt를 자동으로 연다) 등에서 임의 코드가 실행됐다. 이제는 거절하고, 직접 만든 파일이
    확실할 때만 BEBUT_UNSAFE_LOAD=1로 연다.

    mmap=True로 연다: 사전학습 체크포인트엔 옵티마이저 상태(1.2B 기준 약 10GB)가 들어 있는데,
    예전엔 그것까지 전부 메모리에 올라갔다(14GB 체크포인트 + 모델 사본 → 약 19GB, 15GB 기계에서
    추론 불가). mmap이면 load_state_dict가 실제로 읽는 가중치만 페이지로 올라온다.
    zip 형식이 아닌 아주 오래된 파일은 mmap을 못 써서 예전 방식으로 읽는다.
    """
    def load(weights_only):
        try:
            return torch.load(path, map_location="cpu", weights_only=weights_only, mmap=True)
        except RuntimeError as e:
            if "mmap" not in str(e):
                raise
            return torch.load(path, map_location="cpu", weights_only=weights_only)

    try:
        return load(True)
    except pickle.UnpicklingError as e:
        if os.environ.get("BEBUT_UNSAFE_LOAD") != "1":
            raise pickle.UnpicklingError(
                f"{path}에 텐서·기본 자료형이 아닌 객체가 있어 읽지 않습니다 — 열면 그 안의 코드가 실행될 수 "
                f"있습니다. 직접 만든 파일이 확실하면 BEBUT_UNSAFE_LOAD=1로 다시 실행하세요. ({e})") from e
        print(f"경고: {path}를 weights_only=False로 읽습니다 (BEBUT_UNSAFE_LOAD=1)", file=sys.stderr)
        return load(False)


def cpu_has_fast_bf16() -> bool:
    """CPU가 bf16 행렬곱을 하드웨어로 지원하는지 (AVX512-BF16 / AMX).

    지원하면 bf16이 fp32보다 빠르다 — 디코드는 매 토큰 가중치 전체를 읽는 메모리 대역폭
    싸움이라 가중치가 절반 크기인 bf16이 유리하다 (1.2B 실측 fp32 8.3 → bf16 12.4 tok/s,
    docs/INFERENCE.md). 지원하지 않는 CPU에서 bf16은 소프트웨어로 흉내 내 오히려 느리다.
    """
    # mkldnn의 _is_mkldnn_bf16_supported()는 AVX-512만 있어도(bf16 명령 없이 흉내) True라서
    # Skylake·Ice Lake 같은 CPU에서 bf16을 고르게 된다 — 거기선 prefill이 fp32보다 3배 넘게 느리다.
    # 실제 bf16 명령(AVX512-BF16) 또는 AMX 타일이 있는지를 직접 본다.
    try:
        avx512_bf16 = getattr(torch.cpu, "_is_avx512_bf16_supported", lambda: False)()
        amx = getattr(torch.cpu, "_is_amx_tile_supported", lambda: False)()
    except RuntimeError:
        return False
    return bool(avx512_bf16 or amx)


def default_dtype(device: str) -> torch.dtype:
    if device.startswith("cuda") or (device == "cpu" and cpu_has_fast_bf16()):
        return torch.bfloat16
    return torch.float32


def load_model(ckpt_path, tokenizer_path, device, dtype=None):
    """(model, tokenizer). dtype을 안 주면 CUDA·bf16 지원 CPU는 bf16, 그 외는 fp32.
    평가 스크립트는 점수가 dtype에 흔들리지 않게 fp32를 명시해서 부른다.

    CPU로 먼저 읽는 이유: 사전학습 체크포인트엔 옵티마이저 상태(1.2B 기준 약 10GB)가
    들어 있다. 예전처럼 map_location=device로 읽으면 쓰지도 않을 그 10GB가 GPU에 올라갔다.
    """
    ckpt = load_checkpoint(ckpt_path)
    conf = importlib.import_module(f"configs.{ckpt['config']}")
    model = GPT(conf.model)
    model.load_state_dict(ckpt["model"])
    model.meta = {k: ckpt[k] for k in ("step", "config") if k in ckpt}
    del ckpt
    if dtype is None:
        dtype = default_dtype(device)
    model = model.to(device=device, dtype=dtype).eval()
    tok = ByteBPETokenizer.load(tokenizer_path)
    check_vocab(tok, model.cfg.vocab_size, tokenizer_path)
    return model, tok


def check_vocab(tok, model_vocab, tokenizer_path="토크나이저"):
    """토크나이저와 모델이 짝인지. id가 모델 vocab을 넘으면 멈추고, 크기가 다르면 경고한다 — 예전엔
    아무 검사도 없어서, 다른 vocab의 토크나이저(예: 검증용으로 만든 4K)와 짝지어도 오류 없이 엉뚱한
    토큰으로 생성했다. special token은 vocab 끝에 있어 크기가 다르면 대화 템플릿부터 어긋난다."""
    if tok.vocab_size > model_vocab:
        raise SystemExit(f"{tokenizer_path}의 vocab({tok.vocab_size})이 모델 vocab({model_vocab})보다 큽니다 — "
                         "이 모델과 학습한 토크나이저가 아닙니다")
    if tok.vocab_size != model_vocab:
        import warnings

        warnings.warn(f"{tokenizer_path}의 vocab({tok.vocab_size})이 모델 vocab({model_vocab})과 다릅니다 — "
                      "이 모델과 학습한 토크나이저인지 확인하세요", UserWarning, stacklevel=2)


def add_sampling_args(ap):
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--repetition-penalty", type=float, default=1.0,
                    help="1.1 안팎이면 반복 루프가 줄어든다 (1.0 = 끔)")
    ap.add_argument("--seed", type=int, default=None)


def stream(model, tok, ids, args, stop_ids, out=sys.stdout, cache=None):
    """생성하며 바로 출력하고, 생성된 전체 텍스트와 토큰 수를 돌려준다.

    cache(model.new_cache())를 넘기면 지난 호출과 겹치는 앞부분의 K·V를 재사용한다.
    args.calc면 '<<식='에 계산 결과를 넣고(calc.py), 화면에서는 주석을 숨긴다(--show-calc면 그대로).
    돌려주는 텍스트는 주석이 든 원문이다 — 대화 기록으로 다시 넣을 때 모델이 쓴 그대로가 되게.
    """
    device = model.tok_emb.weight.device
    gen = None
    if args.seed is not None:
        gen = torch.Generator(device=device).manual_seed(args.seed)
    kw = dict(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, min_p=args.min_p,
              repetition_penalty=args.repetition_penalty, generator=gen)
    use_calc = getattr(args, "calc", False)
    hider = CallHider() if use_calc and not getattr(args, "show_calc", False) else None
    pieces, n = [], 0

    def show(piece):
        piece = hider.push(piece) if hider is not None else piece
        if piece:
            out.write(piece)
            out.flush()

    if use_calc:
        it = generate_with_calculator(model, tok, ids, args.max_tokens, stop_ids=stop_ids, cache=cache, **kw)
        dec = None
    else:
        dec = StreamDecoder(tok)
        it = ((int(t), None) for t in model.generate_stream(
            torch.tensor([ids], device=device), args.max_tokens, stop_ids=stop_ids, cache=cache, **kw))
    try:
        for tid, piece in it:
            if tid is not None:
                n += 1
            if dec is not None:
                piece = dec.push(tid)
            pieces.append(piece)
            show(piece)
    except KeyboardInterrupt:
        # Ctrl+C는 지금 답만 멈춘다 — 예전엔 traceback과 함께 대화 전체(와 데운 캐시)를 잃었다. 캐시는
        # step을 다 끝낸 뒤에만 위치를 옮기므로 중간에 끊어도 다음 턴에 그대로 쓸 수 있다
        out.write(" (중지)")
    tail = dec.flush() if dec is not None else ""
    pieces.append(tail)
    show(tail)
    if hider is not None:
        out.write(hider.flush())
    out.write("\n")
    return "".join(pieces), n


def prompt_ids(tok, text, max_seq_len, max_tokens):
    """이어쓰기 프롬프트: 생성할 자리를 serve.py와 같은 규칙으로 남긴다(문맥의 절반까지는 생성에 양보).
    예전엔 늘 L-1토큰을 남겨, 긴 프롬프트면 --max-tokens와 무관하게 한 토큰만 생성했다."""
    ids = tok.encode(nfc(text))
    keep = max(max_seq_len // 2, max_seq_len - max_tokens)
    if len(ids) > keep:
        print(f"(프롬프트 {len(ids)}토큰 중 뒤의 {keep}토큰만 씁니다)", file=sys.stderr)
    return ids[-keep:]


def chat_loop(model, tok, args):
    stop = [tok.special_tokens["<|im_end|>"], tok.special_tokens["<|eos|>"]]
    # 답변 자리를 남기고 남는 만큼만 기록을 넣는다 (max_tokens가 너무 크면 절반은 문맥에 양보)
    budget = max(model.cfg.max_seq_len // 2, model.cfg.max_seq_len - args.max_tokens)
    messages = [{"role": "system", "content": args.system}] if args.system else []
    # 턴을 넘겨 K·V를 재사용한다 — 매 턴 기록 전체를 다시 계산하지 않고 새 부분만 prefill
    cache = None if args.no_prefix_cache else model.new_cache()
    print("대화 모드 — 빈 입력 또는 /exit 종료, /reset 기록 삭제, /system <내용> 시스템 프롬프트")
    while True:
        try:
            user = input("\n사용자: ").strip()
        except (EOFError, KeyboardInterrupt):  # 입력 중 Ctrl+C는 /exit처럼 조용히 끝낸다
            print()
            break
        if not user or user == "/exit":
            break
        if user == "/reset":
            messages = [m for m in messages if m["role"] == "system"]
            print("(기록을 지웠습니다)")
            continue
        if user.startswith("/system"):
            messages = [m for m in messages if m["role"] != "system"]
            content = user.removeprefix("/system").strip()
            if content:
                messages.insert(0, {"role": "system", "content": content})
            print(f"(시스템 프롬프트: {content or '없음'})")
            continue
        messages.append({"role": "user", "content": user})
        ids = fit_messages(tok, messages, budget)
        print("모델: ", end="", flush=True)
        t0 = time.time()
        reply, n = stream(model, tok, ids, args, stop, cache=cache)
        if args.verbose:
            reused = cache.reused if cache is not None else 0
            print(f"  [{n}토큰, {n / max(1e-6, time.time() - t0):.1f} tok/s, 문맥 {len(ids)}토큰 "
                  f"중 {reused}토큰 캐시 재사용]")
        messages.append({"role": "assistant", "content": reply.strip()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    ap.add_argument("--prompt", default="대한민국의 수도는")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--system", default=None, help="시스템 프롬프트 (SFT 데이터엔 없던 형식)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", choices=["auto", "fp32", "bf16"], default="auto")
    ap.add_argument("--verbose", action="store_true", help="토큰 수·속도 표시")
    ap.add_argument("--no-prefix-cache", action="store_true",
                    help="턴 사이 KV 캐시 재사용 끄기 (bf16에서 완전한 재현이 필요할 때)")
    ap.add_argument("--calc", action="store_true",
                    help="계산기 도구: '<<식='에 계산 결과를 넣는다 (계산기 주석으로 학습한 모델용, calc.py)")
    ap.add_argument("--show-calc", action="store_true", help="계산기 주석(<<식=결과>>)을 숨기지 않고 보여준다")
    add_sampling_args(ap)
    args = ap.parse_args()

    device = pick_device(args.device)
    dtype = {"auto": None, "fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    model, tok = load_model(args.ckpt, args.tokenizer, device, dtype)

    if args.chat:
        chat_loop(model, tok, args)
    else:
        if not args.prompt:
            ap.error("--prompt가 비었습니다")
        ids = prompt_ids(tok, args.prompt, model.cfg.max_seq_len, args.max_tokens)
        print(args.prompt, end="", flush=True)
        stream(model, tok, ids, args, [tok.special_tokens["<|eos|>"]])


if __name__ == "__main__":
    main()
