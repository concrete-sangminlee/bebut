"""CI·테스트 전용 SFT 설정 — configs/ci_eval.py 모델(실제 토크나이저 vocab, 문맥 2048)과 짝.
experiments.sh를 끝까지 돌려 보는 테스트(tests/test_experiments.py)가 쓴다."""

from configs.ci_eval import model  # noqa: F401 — 아키텍처 재사용 (sft.py가 conf.model을 읽는다)

train = dict(
    batch_size=4,
    grad_accum=1,
    max_lr=3e-3,
    min_lr=3e-4,
    warmup_steps=2,
    epochs=1,
    weight_decay=0.0,
    grad_clip=1.0,
    loss_chunk=128,
    save_every=3,
    max_len=128,
)
