"""CI·테스트 전용 DPO 설정 — configs/ci_eval.py 모델(실제 토크나이저 vocab, 문맥 2048)과 짝.
experiments.sh의 DPO 단계를 끝까지 돌려 보는 테스트(tests/test_experiments.py)가 쓴다."""

from configs.ci_eval import model  # noqa: F401 — 아키텍처 재사용 (dpo.py가 conf.model을 읽는다)

train = dict(
    batch_size=4,
    grad_accum=1,
    max_lr=1e-3,
    warmup_frac=0.1,
    epochs=1,
    beta=0.5,
    weight_decay=0.0,
    grad_clip=1.0,
    max_len=96,
    save_every=2,
    log_every=1,
)
