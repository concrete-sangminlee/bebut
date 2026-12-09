"""서버(serve.Engine)의 동시 요청 처리량과, 긴 프롬프트가 흐르던 스트림에 만드는 공백을 잰다.

docs/OPERATIONS.md '모델 서빙'의 두 표를 이 스크립트로 다시 만든다. bench_infer.py처럼 설정의 실제 크기
모델을 무작위 가중치로 만들어 잰다 — 속도는 가중치 값과 무관하고, 종료 토큰은 꺼서 모든 요청이 정해진
길이만큼 생성한다. CPU · GPU 어디서든 돈다 (remeasure.sh 5단계가 GPU에서 부른다).

재는 것:
  처리량   동시 요청 1 · 2 · 4 · 8개가 각각 답 N토큰을 만들 때 합계 tok/s (프리필 포함, 한 배치 = --cache-slots)
  공백     답을 생성하던 스트림 하나에 긴 프롬프트가 들어올 때, --prefill-chunk별로
           흐르던 스트림의 최대 토큰 간격과 긴 요청의 첫 토큰까지 시간

사용:
  python bench_serve.py --config base_1b --out logs/serve_bench.json          # GPU가 있으면 GPU, bf16
  python bench_serve.py --config mid_125m --device cpu --threads 4            # 작은 모델로 빠르게
"""

import argparse
import importlib
import json
import os
import platform
import threading
import time

import torch

from model import GPT
from sample import default_dtype, pick_device
from serve import Engine
from tokenizer.bpe import ByteBPETokenizer


def _sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def throughput(model, tok, device, n, new_tokens):
    """동시 요청 n개 → (합계 tok/s, 걸린 초, 한 step에 함께 디코드한 최대 요청 수)."""
    eng = Engine(model, tok, "bench", cache_slots=n)
    eng.stop_ids = []  # 정해진 길이만큼 생성한다 (stream이 시작할 때 읽는다)
    p = eng.sampling({"temperature": 0, "max_tokens": new_tokens})
    prompts = [eng.chat_prompt({"messages": [{"role": "user", "content": f"질문 {i}: 대한민국의 역사를 설명해 줘"}]},
                               new_tokens) for i in range(n)]
    eng.complete(prompts[0], eng.sampling({"temperature": 0, "max_tokens": 2}))  # 워밍업 (커널 · 캐시 할당)
    _sync(device)
    got = [0] * n

    def one(i):
        got[i] = eng.complete(prompts[i], p)[2]

    t = time.perf_counter()
    th = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    for x in th:
        x.start()
    for x in th:
        x.join()
    _sync(device)
    dt = time.perf_counter() - t
    return sum(got) / dt, dt, eng.max_batch_seen


def stall(model, tok, device, chunk, long_tokens, warm=10):
    """흐르던 스트림 하나에 long_tokens짜리 프롬프트가 들어올 때 → (최대 공백 초, 평소 간격 초, 긴 요청 첫 토큰 초)."""
    eng = Engine(model, tok, "bench", prefill_chunk=chunk)
    stop_ids, eng.stop_ids = eng.stop_ids, []
    L = model.cfg.max_seq_len
    flow_tokens = min(400, L // 2)
    flow = eng.chat_prompt({"messages": [{"role": "user", "content": "안녕"}]}, flow_tokens)
    times = []
    done = threading.Event()

    def run():
        for _ in eng.stream(flow, eng.sampling({"temperature": 0, "max_tokens": flow_tokens})):
            times.append(time.perf_counter())
        done.set()

    th = threading.Thread(target=run)
    th.start()
    while len(times) < warm and not done.is_set():
        time.sleep(0.001)
    eng.stop_ids = stop_ids
    text = "대한민국의 역사와 문화에 대해 자세히 설명해 주세요. " * (long_tokens // 8 + 1)
    ids = eng.tok.encode(text)[:long_tokens]
    mark = len(times)
    t = time.perf_counter()
    it = eng.stream(ids, eng.sampling({"temperature": 0, "max_tokens": 2}), chat=False)
    next(it, None)
    first = time.perf_counter() - t
    for _ in it:
        pass
    th.join()
    gaps = [b - a for a, b in zip(times, times[1:])]
    before = sorted(gaps[: max(1, mark - 1)])
    during = gaps[max(0, mark - 1):]
    return max(during, default=0.0), before[len(before) // 2], first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="base_1b")
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", choices=["auto", "fp32", "bf16"], default="auto")
    ap.add_argument("--threads", type=int, default=os.cpu_count(), help="CPU 스레드 수")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--new-tokens", type=int, default=64, help="처리량 측정에서 요청마다 만들 답 길이")
    ap.add_argument("--long-prompt", type=int, default=1000, help="공백 측정에서 들어오는 프롬프트 길이 (토큰)")
    ap.add_argument("--chunks", type=int, nargs="*", default=[0, 512, 256, 128],
                    help="공백 측정의 --prefill-chunk 값들 (0 = 나누지 않음, 비우면 공백 측정 생략)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    device = pick_device(args.device)
    dtype = {"auto": default_dtype(device), "fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    cfg = importlib.import_module(f"configs.{args.config}").model
    tok = ByteBPETokenizer.load(args.tokenizer)
    if tok.vocab_size > cfg.vocab_size:
        raise SystemExit(f"토크나이저 vocab({tok.vocab_size})이 설정 vocab({cfg.vocab_size})보다 크다")
    model = GPT(cfg).to(device=device, dtype=dtype).eval()
    long_tokens = min(args.long_prompt, cfg.max_seq_len - 8)
    new_tokens = min(args.new_tokens, cfg.max_seq_len // 4)
    res = {"config": args.config, "device": device, "dtype": str(dtype).replace("torch.", ""),
           "params": sum(p.numel() for p in model.parameters()), "torch": torch.__version__,
           "python": platform.python_version(),
           "gpu": torch.cuda.get_device_name() if device.startswith("cuda") else None,
           "threads": args.threads if device == "cpu" else None,
           "note": "무작위 가중치, 종료 토큰 끔. 처리량은 프리필 포함 합계",
           "throughput": [], "stall": []}
    print(f"{args.config}: {res['params'] / 1e6:.0f}M 파라미터, {device} {res['dtype']}", flush=True)
    for n in args.concurrency:
        tps, dt, batch = throughput(model, tok, device, n, new_tokens)
        res["throughput"].append({"concurrency": n, "new_tokens": new_tokens, "tok_s": round(tps, 1),
                                  "seconds": round(dt, 2), "max_batch": batch})
        print(f"  동시 {n}: 합계 {tps:.1f} tok/s ({dt:.2f}초, 배치 최대 {batch})", flush=True)
    for chunk in args.chunks:
        worst, usual, first = stall(model, tok, device, chunk, long_tokens)
        res["stall"].append({"prefill_chunk": chunk, "prompt_tokens": long_tokens, "max_gap_ms": round(worst * 1e3),
                             "usual_gap_ms": round(usual * 1e3), "long_first_token_s": round(first, 2)})
        print(f"  prefill_chunk={chunk}: 흐르던 스트림 최대 공백 {worst * 1e3:.0f}ms (평소 {usual * 1e3:.0f}ms), "
              f"긴 요청 첫 토큰 {first:.2f}초", flush=True)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)  # remeasure.sh의 OUT이 아직 없을 수 있다
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
