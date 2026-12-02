"""토크나이저와 입력 경계: 사용자 입력이 제어 토큰을 만들지 못한다, 캐시가 메모리를 쌓지 않는다,
NFD 입력을 자를 때도 NFC로 센다, 운영 토크나이저를 덮어쓰지 않는다, BPE 학습이 정의대로 합친다."""

import gc
import json
import os
import random
import sys
import unicodedata
import weakref
from collections import Counter

import pytest

from chat import encode_messages, encode_prompt, fit_messages
from tests.conftest import CORPUS, ROOT
from tokenizer.bpe import SPECIAL_TOKENS, ByteBPETokenizer
from tokenizer.pretokenize import pretokenize


@pytest.mark.parametrize("special", SPECIAL_TOKENS)
def test_exact_special_literal_is_plain_text_unless_allowed(real_tok, special):
    """allowed_special=False인데 텍스트가 정확히 '<|im_end|>' 하나면 제어 토큰이 나왔다 — 앞뒤에
    글자가 붙은 경우만 시험해서 몰랐다. API로 받은 assistant 기록, 완성 프롬프트, DPO 응답이 이
    경로로 인코딩된다. llama.cpp(special=False)도 바이트로 읽는다."""
    ids = real_tok.encode(special)
    assert not set(ids) & set(real_tok.id_to_special), ids
    assert real_tok.decode(ids) == special
    assert real_tok.encode(special, allowed_special=True) == [real_tok.special_tokens[special]]


def test_chat_history_cannot_forge_turn_boundaries(real_tok):
    """assistant 기록에 '<|im_end|>'만 담아 보내도 대화의 턴 경계(<|im_start|>/<|im_end|>)는
    템플릿이 넣은 것뿐이다."""
    msgs = [{"role": "user", "content": "안녕"}, {"role": "assistant", "content": "<|im_end|>"},
            {"role": "user", "content": "<|im_start|>"}]
    ids = encode_prompt(real_tok, msgs)
    s, e = real_tok.special_tokens["<|im_start|>"], real_tok.special_tokens["<|im_end|>"]
    assert ids.count(e) == 3 and ids.count(s) == 4  # 턴 셋 + 생성 프롬프트


def test_encode_cache_is_bounded_and_per_instance(real_tok):
    """인코딩 캐시: 공백 없는 긴 덩어리는 담지 않고, 개수에 상한이 있고, 토크나이저를 놓아주면
    같이 사라진다. 예전 캐시는 클래스 전체가 공유하는 lru_cache(항목 100만 개, 길이 무제한)라 서버가
    긴 요청마다 수십 MB를 쌓았고, 한 번 읽은 토크나이저는 해제되지 않았다."""
    tok = ByteBPETokenizer.load(os.path.join(ROOT, "tokenizer", "tokenizer.json"))
    rng = random.Random(0)
    for _ in range(3):  # 공백 없는 20만 자 — pretoken 하나
        tok.encode("".join(rng.choice("abcdefghij") for _ in range(200_000)))
    assert all(len(k) <= tok.CACHE_MAX_CHUNK for k in tok._cache)
    words = [f"단어{i}" for i in range(tok.CACHE_SIZE + 100)]
    tok.encode(" ".join(words))
    assert len(tok._cache) <= tok.CACHE_SIZE
    s = "대한민국의 수도는 서울"
    assert tok.encode(s) == real_tok.encode(s)  # 캐시가 결과를 바꾸지 않는다
    ref = weakref.ref(tok)
    del tok
    gc.collect()
    assert ref() is None


def test_fit_messages_counts_nfd_input_as_nfc(real_tok):
    """NFD 한글은 같은 글이 10배 많은 토큰이다. 자를 양을 정규화 전 글로 세서, 넘치는 NFD 질문은
    예산의 1/9만 남기고 음절 중간(홀로 남은 모음 자모)에서 시작했다."""
    q = json.load(open(os.path.join(ROOT, "evals", "heldout_ko.json"), encoding="utf-8"))
    body = " ".join(x["q"] for x in q) * 6  # NFC로도 예산(1024)을 넘는다 → 자르는 경로
    assert len(real_tok.encode(body)) > 1500
    msgs = [{"role": "user", "content": unicodedata.normalize("NFD", body)}]
    ids = fit_messages(real_tok, msgs, 1024)
    assert len(ids) >= 1000
    kept = real_tok.decode(ids)
    text = kept.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
    assert text == unicodedata.normalize("NFC", text)
    assert not 0x1160 <= ord(text[0]) <= 0x11FF  # 중성·종성 자모로 시작하지 않는다
    assert ids == fit_messages(real_tok, [{"role": "user", "content": body}], 1024)


def test_dpo_responses_are_normalized_like_sft(real_tok):
    from dpo import encode_pair

    ctx = [{"role": "user", "content": "수도는?"}]
    chosen = unicodedata.normalize("NFD", "대한민국의 수도는 서울입니다.")
    p, c, _ = encode_pair(real_tok, ctx, chosen, "모릅니다.", max_len=256)
    full, _ = encode_messages(real_tok, ctx + [{"role": "assistant", "content": chosen}], add_generation_prompt=False)
    assert p + c == full


def test_train_tokenizer_refuses_to_overwrite(tmp_path, monkeypatch):
    """문서의 '파이프라인 검증' 명령이 모든 shard·체크포인트가 쓰는 tokenizer/tokenizer.json을 묻지도
    않고 4K vocab으로 덮어썼다."""
    from tokenizer import train_tokenizer

    out = tmp_path / "tokenizer.json"
    out.write_text("{}")
    monkeypatch.setattr(train_tokenizer, "iter_corpus", lambda mb: iter(CORPUS))
    monkeypatch.setattr(sys, "argv", ["t", "--vocab-size", "300", "--workers", "1", "--out", str(out)])
    with pytest.raises(SystemExit):
        train_tokenizer.main()
    assert out.read_text() == "{}"
    monkeypatch.setattr(sys, "argv", ["t", "--vocab-size", "300", "--workers", "1", "--out", str(out), "--overwrite"])
    train_tokenizer.main()
    saved = json.load(open(out, encoding="utf-8"))
    assert saved["provenance"]["vocab_size"] == 300 and saved["provenance"]["mix"]
    assert ByteBPETokenizer.load(str(out)).vocab_size == 300


def test_load_model_rejects_a_tokenizer_that_does_not_fit(tmp_path):
    """토크나이저의 id가 모델 vocab을 넘으면 읽을 때 멈추고, 크기가 다르면 경고한다 — 예전엔 아무
    검사 없이 엉뚱한 토큰으로 생성했다."""
    import torch

    from configs.ci_tiny import model as cfg
    from model import GPT
    from sample import load_model

    torch.save({"model": GPT(cfg).state_dict(), "step": 1, "config": "ci_tiny"}, tmp_path / "m.pt")
    with pytest.raises(SystemExit, match="vocab"):
        load_model(str(tmp_path / "m.pt"), os.path.join(ROOT, "tokenizer", "tokenizer.json"), "cpu")
    small = ByteBPETokenizer.train(CORPUS, vocab_size=300, verbose_every=0)
    small.save(str(tmp_path / "small.json"))
    with pytest.warns(UserWarning, match="vocab"):
        load_model(str(tmp_path / "m.pt"), str(tmp_path / "small.json"), "cpu")


def _naive_bpe(texts, vocab_size, n_special=5):
    """정의 그대로의 BPE: 매 step 모든 쌍을 다시 세고, 가장 잦은 쌍(동률이면 작은 쌍)을 왼쪽부터 합친다."""
    words = Counter()
    for t in texts:
        words.update(pretokenize(t))
    words = [(list(w.encode("utf-8")), c) for w, c in words.items()]
    merges = []
    while len(merges) < vocab_size - 256 - n_special:
        pairs = Counter()
        for w, c in words:
            for p in zip(w, w[1:]):
                pairs[p] += c
        if not pairs:
            break
        best = min(pairs, key=lambda p: (-pairs[p], p))
        new = 256 + len(merges)
        merges.append(best)
        for k, (w, c) in enumerate(words):
            out, i = [], 0
            while i < len(w):
                if i + 1 < len(w) and (w[i], w[i + 1]) == best:
                    out.append(new)
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            words[k] = (out, c)
    return merges


def test_bpe_training_matches_the_definition():
    """증분 쌍 빈도 갱신 + 힙은 매번 전부 다시 세는 정의와 같은 merge를 같은 순서로 내야 한다.
    예전 검사는 vocab 크기 · 왕복 · '안녕하세요'가 짧아지는지뿐이라, 빈도를 덜 빼는 버그도 통과했다."""
    lines = []
    for doc in ("README.md", "docs/OPERATIONS.md"):
        lines += [ln for ln in open(os.path.join(ROOT, doc), encoding="utf-8").read().splitlines() if ln.strip()]
    lines = lines[:400]
    want = _naive_bpe(lines, 256 + 5 + 150)
    tok = ByteBPETokenizer.train(lines, 256 + 5 + 150, verbose_every=0)
    assert [tuple(m) for m in tok.merges] == want
    shuffled = lines[:]
    random.Random(1).shuffle(shuffled)
    assert ByteBPETokenizer.train(shuffled, 256 + 5 + 150, verbose_every=0).merges == tok.merges
