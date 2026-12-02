"""SFT·DPO 데이터 (7차 감사): val이 train과 겹치지 않는다, 긴 질문 때문에 답을 버리지 않는다, loss는
assistant 토큰에만, DPO가 쌍마다 자기 참조 로그확률을 쓴다(step 0 loss = ln 2), 잘린 뒤 같아진 쌍은 버린다,
문맥은 템플릿을 지키며 자른다, 대화 순서를 바꾸지 않는다, hf:<이름>:<split>."""

import json
import math
import os
import re
import subprocess
import sys

import torch

from chat import encode_messages, encode_prompt, fit_messages
from tests.conftest import ROOT


def _mask_text(tok, ex):
    ids, mask = ex
    return tok.decode([t for t, m in zip(ids, mask) if m])


def test_val_never_contains_a_copy_of_a_train_example():
    """KoAlpaca·KULLM엔 똑같은 예제가 많아 예전 val의 5.3%가 train에 그대로 있었다 — val loss가 일반화가
    아니라 기억을 쟀다. val은 데이터에 한 번만 나오는 예제에서 고른다."""
    from sft import split_val

    ex = [([i % 7, 1, 2], [0, 1, 1]) for i in range(70)] + [([100 + i, 1, 2], [0, 1, 1]) for i in range(30)]
    val, train = split_val(ex, 20)
    assert len(val) == 20 and len(val) + len(train) == len(ex)
    assert not {tuple(v[0]) for v in val} & {tuple(t[0]) for t in train}


def test_long_prompt_keeps_the_answer(real_tok):
    """질문이 max_len을 넘으면 예전엔 답이 통째로 잘려 예제를 버렸다(1.2B SFT에서 2,133개). 이제 질문을
    템플릿을 지키며 줄이고 답과 <|im_end|>를 남긴다."""
    from sft import example_from_messages

    answer = "그래서 정답은 서울입니다."
    msgs = [{"role": "user", "content": "아주 긴 문서입니다. " * 400 + "수도는?"},
            {"role": "assistant", "content": answer}]
    ex = example_from_messages(real_tok, msgs, 256)
    assert ex is not None and len(ex[0]) <= 256
    assert _mask_text(real_tok, ex) == answer + "<|im_end|>"
    assert real_tok.decode(ex[0]).startswith("<|im_start|>user\n")
    short = [{"role": "user", "content": "수도는?"}, {"role": "assistant", "content": answer}]
    assert example_from_messages(real_tok, short, 256) == tuple(encode_messages(real_tok, short, False)) or \
        list(example_from_messages(real_tok, short, 256)) == list(encode_messages(real_tok, short, False))


def test_sft_loss_only_on_assistant_tokens(real_tok):
    """collate의 target은 assistant 내용과 <|im_end|>뿐 (템플릿·질문·system은 -100). 예전 SFT 테스트는
    마스크를 전부 1로 바꿔도 통과했다."""
    from sft import collate, example_from_messages

    msgs = [{"role": "system", "content": "친절하게"}, {"role": "user", "content": "안녕?"},
            {"role": "assistant", "content": "안녕하세요."}, {"role": "user", "content": "이름은?"},
            {"role": "assistant", "content": "베붓입니다."}]
    pad = real_tok.special_tokens["<|pad|>"]
    _, y = collate([example_from_messages(real_tok, msgs, 1024)], pad)
    assert real_tok.decode(y[y != -100].tolist()) == "안녕하세요.<|im_end|>베붓입니다.<|im_end|>"


def test_fit_messages_keeps_message_order_when_everything_fits(real_tok):
    msgs = [{"role": "user", "content": "다음 글을 읽어 줘."}, {"role": "assistant", "content": "네."},
            {"role": "system", "content": "이제부터 영어로만 답하라."}, {"role": "user", "content": "요약해 줘."}]
    assert fit_messages(real_tok, msgs, 1792) == encode_prompt(real_tok, msgs)


def test_dpo_pairs_identical_after_truncation_are_dropped(real_tok):
    from dpo import encode_pair

    common = "아주 긴 공통 설명입니다. " * 200
    ctx = [{"role": "user", "content": "누가 조선을 세웠나?"}]
    assert encode_pair(real_tok, ctx, common + "정답은 이성계입니다.", common + "정답은 왕건입니다.", 512) is None


def test_dpo_context_is_cut_at_the_template_and_short_answers_survive(real_tok):
    """문맥은 토큰 단위로 앞을 잘라(머리 없는 프롬프트) 쓰지 않고 fit_messages로 줄인다. 원래 짧은 답('가')은
    잘린 게 아니라 짧은 것이라 버리지 않는다."""
    from dpo import encode_pair

    ctx = [{"role": "user", "content": "긴 지문입니다. " * 600 + "답은?"}]
    p, c, r = encode_pair(real_tok, ctx, "좋은 답입니다. " * 100, "나쁜 답입니다. " * 100, 512)
    head = real_tok.decode(p)
    assert head.startswith("<|im_start|>user\n") and head.endswith("<|im_start|>assistant\n")
    assert len(p) + max(len(c), len(r)) <= 512
    assert encode_pair(real_tok, [{"role": "user", "content": "1번과 2번 중?"}], "가", "모르겠습니다만 아마도 나", 512)


def test_dpo_hf_split_syntax(tmp_path):
    """hf:<이름>:<split> — 표준 UltraFeedback-binarized는 'train' split이 없다(train_prefs)."""
    import pytest

    datasets = pytest.importorskip("datasets")
    from dpo import iter_rows

    rows = [{"prompt": f"q{i}", "chosen": "좋다", "rejected": "나쁘다"} for i in range(3)]
    datasets.DatasetDict({"train_prefs": datasets.Dataset.from_list(rows)}).save_to_disk(str(tmp_path / "ds"))
    got = list(iter_rows(f"hf:{tmp_path / 'ds'}:train_prefs"))
    assert [r["prompt"] for r in got] == ["q0", "q1", "q2"]


def test_dpo_step0_training_loss_is_ln2(tmp_path, tiny_tok):
    """학습 배치가 쌍마다 자기 참조 로그확률을 쓰면 첫 step의 loss는 ln 2다. 다른 쌍의 참조를 쓰는 버그는
    예전 e2e·재개 테스트(거의 같은 쌍)를 통과했지만 여기서는 loss가 ln 2에서 크게 벗어난다."""
    from configs.ci_tiny import model as mcfg
    from model import GPT

    tiny_tok.save(str(tmp_path / "tok.json"))
    torch.manual_seed(0)
    torch.save({"model": GPT(mcfg).state_dict(), "step": 0, "config": "ci_tiny"}, tmp_path / "base.pt")
    words = ["안녕하세요", "학생입니다", "오늘", "날씨가", "좋네요", "서울", "학교에", "갑니다", "The", "quick", "fox"]
    with open(tmp_path / "prefs.jsonl", "w") as f:
        for i in range(160):  # 길이와 내용이 쌍마다 크게 다르다
            c = " ".join(words[(i + k) % len(words)] for k in range(3 + i % 13))
            r = " ".join(words[(i * 7 + k) % len(words)] for k in range(2 + (i * 5) % 17))
            f.write(json.dumps({"prompt": f"질문 {i}", "chosen": c, "rejected": r}, ensure_ascii=False) + "\n")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "dpo.py"), "--config", "ci_tiny_dpo", "--base",
                        str(tmp_path / "base.pt"), "--data", str(tmp_path / "prefs.jsonl"), "--tokenizer",
                        str(tmp_path / "tok.json"), "--out-dir", str(tmp_path / "out"), "--stop-after", "0"],
                       cwd=tmp_path, env={**os.environ, "PYTHONPATH": ROOT}, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    loss0 = float(re.search(r"step 0/\d+ \| loss ([0-9.]+)", r.stdout).group(1))
    assert abs(loss0 - math.log(2)) < 1e-2, loss0
