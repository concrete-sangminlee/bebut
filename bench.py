"""합성 데이터로 학습 처리량 측정 — 실제 학습 전 소요 시간 추정용.

실제 최적화 step은 마이크로배치 grad_accum개의 forward·backward + clip + optimizer step 한 번이다.
예전엔 마이크로배치마다 optimizer step을 돌려, step당 옵티마이저 비용을 grad_accum번(1.2B: 256번)
세었다 — 작은 배치일수록 불리하게 나왔다. 이제 마이크로배치(forward·backward)와 clip+optimizer
step을 따로 재서 실제 step 시간 = grad_accum × 마이크로배치 + 옵티마이저 1회로 계산한다.

사용: python bench.py --config base_1b [--compile] [--steps 12]
"""

import argparse
import importlib
import statistics
import time

import torch

from model import GPT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=12, help="잴 마이크로배치 수 (앞 2개는 워밍업으로 뺀다)")
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()
    if args.steps < 3:
        ap.error("--steps는 3 이상 (앞 2개는 워밍업/컴파일이라 시간에서 뺀다)")

    conf = importlib.import_module(f"configs.{args.config}")
    mcfg, tcfg = conf.model, conf.train
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")

    model = GPT(mcfg).to(device)
    print(f"{args.config}: {model.num_params()/1e6:.1f}M 파라미터 (임베딩 제외), "
          f"전체 {sum(p.numel() for p in model.parameters())/1e6:.1f}M")
    if args.compile:
        model = torch.compile(model)
    opt = torch.optim.AdamW(model.param_groups(0.1), lr=1e-4, fused=(device == "cuda"))

    B, T = tcfg["batch_size"], mcfg.max_seq_len
    accum = tcfg.get("grad_accum", 1)
    x = torch.randint(0, mcfg.vocab_size, (B, T), device=device)
    y = torch.randint(0, mcfg.vocab_size, (B, T), device=device)

    def sync():  # CPU에선 torch.cuda.synchronize()가 오류를 낸다
        if device == "cuda":
            torch.cuda.synchronize()

    def micro():
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            _, loss = model(x, y, loss_chunk=tcfg.get("loss_chunk"))
        (loss / accum).backward()

    def opt_step():
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.get("grad_clip", 1.0))
        opt.step()
        opt.zero_grad(set_to_none=True)

    model.train()
    for _ in range(2):  # 워밍업/컴파일 + 옵티마이저 상태 생성
        micro()
        opt_step()
    sync()
    t0 = time.time()
    for _ in range(args.steps - 2):
        micro()
    sync()
    t_micro = (time.time() - t0) / (args.steps - 2)
    t_opt = []
    for _ in range(3):
        sync()
        t0 = time.time()
        opt_step()
        sync()
        t_opt.append(time.time() - t0)
    t_opt = statistics.median(t_opt)

    micro_tok = B * T
    step_tok = micro_tok * accum
    step_s = accum * t_micro + t_opt
    tps = step_tok / step_s
    print(f"마이크로배치 {B}x{T} forward·backward {t_micro * 1e3:.0f}ms | clip+optimizer {t_opt * 1e3:.0f}ms")
    print(f"최적화 step(grad_accum {accum})당 {step_tok/1e6:.2f}M tokens, {step_s:.1f}초 → {tps/1e3:.1f}K tok/s")
    if tcfg.get("max_steps"):
        total = step_tok * tcfg["max_steps"]
        print(f"설정된 {tcfg['max_steps']} steps = {total/1e9:.1f}B tokens, "
              f"{total/tps/3600:.1f}시간 ({total/tps/86400:.1f}일)")
    if device == "cuda":
        print(f"VRAM: {torch.cuda.max_memory_allocated()/1e9:.1f}GB")


if __name__ == "__main__":
    main()
