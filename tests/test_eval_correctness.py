"""평가 채점의 정확성 (7차 감사): few-shot 접두와 비조건부 보정이 실제로 쓰인다, 대화 평가의 키워드·최종
숫자·반복 루프 판정, 문항 파일이 바뀐 재채점·비교를 거절, 여러 비교의 다중비교 보정, 다른 --limit의 짝 비교,
sft_eval이 커밋된 기준값을 덮어쓰지 않는다, Wilson 구간의 정확한 값."""

import json
import os
import subprocess
import sys

import pytest

import eval as ev
from evals.stats import compare_benchmark, compare_chat, holm, wilson_ci
from sft_eval import correct, final_number, repetitive, rescore
from tests.conftest import ROOT

HELD = json.load(open(os.path.join(ROOT, "evals", "heldout_ko.json"), encoding="utf-8"))


def _fmt(row):
    return row["ctx"], row["choices"], row["label"]


def test_few_shot_prefix_is_built_from_train_examples(monkeypatch):
    """예전 테스트는 few-shot 예시를 통째로 빼도 통과했다 — 무엇을 채점하는지 직접 본다."""
    seen = []

    def fake(model, tok, pairs, device, stats=None):
        seen.extend(pairs)
        return [0.0] * len(pairs)

    monkeypatch.setattr(ev, "score_continuations", fake)
    train = [{"ctx": f"예시{i} 답: ", "choices": ["가", "나"], "label": i % 2} for i in range(3)]
    test = [{"ctx": "문제 답: ", "choices": ["가", "나"], "label": 0}]
    ev.evaluate_choices(None, None, _fmt, train, test, 2, "cpu")
    prefix = "예시0 답: 가\n\n예시1 답: 나\n\n"
    cond = [p for p in seen if p[0] != ev.UNCOND_CONTEXT]
    assert cond == [(prefix + "문제 답: ", "가"), (prefix + "문제 답: ", "나")]
    assert sorted(c for ctx, c in seen if ctx == ev.UNCOND_CONTEXT) == ["가", "나"]


def test_calibration_changes_the_choice(monkeypatch):
    """acc는 조건부 로그확률만, acc_calib는 조건부 − 비조건부. 보정을 빼도 예전 테스트는 통과했다."""
    def fake(model, tok, pairs, device, stats=None):
        uncond = {"흔한 답": -1.0, "드문 답": -9.0}
        cond = {"흔한 답": -2.0, "드문 답": -3.0}
        return [uncond[c] if ctx == ev.UNCOND_CONTEXT else cond[c] for ctx, c in pairs]

    monkeypatch.setattr(ev, "score_continuations", fake)
    test = [{"ctx": "질문 ", "choices": ["흔한 답", "드문 답"], "label": 1}]
    r = ev.evaluate_choices(None, None, _fmt, [], test, 0, "cpu")
    assert r["acc"] == 0.0 and r["acc_calib"] == 1.0  # -2 > -3 이지만 (-2)-(-1) < (-3)-(-9)
    assert r["preds"]["acc"] == {0: 1} and r["preds"]["acc_calib"] == {1: 1}


@pytest.mark.parametrize("ans,ok", [
    ("정답은 11입니다 (454 - 443).", True),
    ("454에서 443을 빼면 11입니다. 검산: 443 + 11 = 454", True),
    ("11 × 10 = 110.0", False),  # 키가 11
    ("197 - 91 = 106, 즉 106개가 남았습니다. (2단계 풀이)", False),
    ("47 + 38 = (40 + 30) + (7 + 8) = 70 + 15 = 85\n따라서 답은 85입니다.", False),
    ("85가 아니라 84입니다.", False),
])
def test_final_number_reads_the_answer_not_a_trailing_check(ans, ok):
    assert correct(ans, ["11"], "last_number") == ok
    assert final_number("11 × 10은 110입니다. 1.") == "110" and final_number("11 × 10 = 110.0") == "110"
    assert final_number("197 - 91 = 106, 즉 106개가 남았습니다. (2단계 풀이)") == "106"
    assert final_number("47 + 38 = 70 + 15 = 85\n따라서 답은 85입니다.") == "85"
    assert final_number("모르겠습니다.") is None


def _held(i, ans):
    q = HELD[i]
    return correct(ans, q["a"], q.get("match"), q["q"], q.get("ignore", ()), q.get("reject", ()))


@pytest.mark.parametrize("i,ans,ok", [
    (32, "세 가지 중 과일이 아닌 것은 바나나입니다.", False),
    (32, "과일이 아닌 것은 사과입니다. 나머지 두 가지는 과일이에요.", False),
    (32, "'가지', '바나나', '사과' 중에서 과일이 아닌 것은 '사과'입니다.", False),
    (32, "과일이 아닌 것은 가지입니다. 나머지 두 가지는 과일이에요.", True),
    (32, "과일이 아닌 것은 '가지'입니다.", True),
    (31, "1, 2, 3, 4, 5, 6, 7, 8, 9, 10", False),
    (31, "1, 2, 3, 4, 5", True),
    (31, "1，2，3，4，5", True),
    (27, "kitty라고 합니다. (category: animal)", False),
    (27, "CAT", True),
    (28, "안녕하세요! 'Good morning'은 한국어로 '굿모닝'이라고 합니다.", False),
    (28, "'Good morning'은 '좋은 아침'이라는 뜻입니다.", True),
    (0, "조선을 건국한 사람은 태조 왕건입니다.", False),
    (0, "조선은 태조 이성계가 세웠습니다.", True),
    (20, "두 개의 심방으로만 이루어져 있습니다.", False),
    (18, "커리어 초기에 희극을 주로 썼습니다.", False),
    (18, "대표작은 리어왕입니다.", True),
    (8, "광복절은 8월15일입니다.", True),
    (22, "12 더하기 7은 19입니다. (12 + 7)", True),
    (26, "5개에서 2개를 먹으면 3개가 남아요.", True),
])
def test_heldout_keywords_accept_right_and_reject_wrong_answers(i, ans, ok):
    assert _held(i, ans) == ok, (HELD[i]["q"], ans)


@pytest.mark.parametrize("ans,loop", [
    ("좋은 하루 보내세요!!!!!!!!!!", False),
    ("ㅋㅋㅋㅋㅋㅋㅋㅋㅋㅋ 재밌네요", False),
    ("제목\n----------\n본문", False),
    ("| 이름 | 나이 | 직업 | 사는 곳 |\n|---|---|---|---|\n| 철수 | 20 | 학생 | 서울 |", False),
    ("1) 매일 조금씩 하기 2) 매일 조금씩 기록하기 3) 매일 조금씩 늘리기", False),
    ("펭귄은 날지 못합니다. 펭귄은 수영을 잘합니다. 펭귄은 남극에 삽니다.", False),
    ("여행지로는 제주도, 강원도, " + "제주도, " * 30, True),
    ("오늘은 날씨가 좋습니다. 오늘은 날씨가 좋습니다. 오늘은 날씨가 좋습니다.", True),
])
def test_repetition_detector(ans, loop):
    assert repetitive(ans) == loop


def test_committed_answers_loops_are_the_real_ones():
    """커밋된 답변에서 루프로 세는 것은 끝없이 같은 말을 되풀이하다 멈추지 못한 둘뿐이다
    (예전 규칙은 주제어를 다시 쓰는 평범한 문장, 세 항목 나열까지 8개를 셌다)."""
    saved = json.load(open(os.path.join(ROOT, "logs", "sft_eval.json"), encoding="utf-8"))
    loops = {label: [i for i, a in enumerate(r["answers"]) if repetitive(a["answer"])] for label, r in saved.items()}
    assert loops == {"베이스": [33], "SFT 에폭0": [], "SFT 최종": [5]}
    assert all(not saved[lb]["answers"][i]["stopped"] for lb, ix in loops.items() for i in ix)
    assert {lb: r["repeat_rate"] for lb, r in saved.items()} == {"베이스": 2.8, "SFT 에폭0": 0.0, "SFT 최종": 2.8}


def test_rescore_and_compare_refuse_a_different_question_file():
    saved = json.load(open(os.path.join(ROOT, "logs", "sft_eval.json"), encoding="utf-8"))
    r = saved["SFT 최종"]
    shifted = [{"type": "사실", "q": "새로 넣은 질문?", "a": ["답"]}] + HELD
    with pytest.raises(ValueError, match="질문"):
        rescore({"answers": [dict(a) for a in r["answers"]]}, shifted)
    other = {"answers": [{**a, "q": "다른 질문"} for a in saved["베이스"]["answers"]]}
    with pytest.raises(ValueError, match="질문"):
        compare_chat(other, r)


def test_macro_f1_exposes_one_sided_predictions():
    from eval import macro_f1

    gold = [0, 1] * 10
    assert macro_f1(gold, gold) == 1.0
    assert macro_f1(gold, [1] * 20) == pytest.approx((0 + 2 * 10 / (2 * 10 + 10)) / 2)  # 정확도 50%, F1 0.33
    # 손으로 센 혼동행렬: 클래스0 tp2 fp1 fn1 → 2/3, 클래스1 tp1 fp1 fn1 → 1/2
    assert macro_f1([0, 0, 0, 1, 1], [0, 0, 1, 0, 1]) == pytest.approx((4 / 6 + 2 / 4) / 2)


def test_kobest_has_all_five_tasks_and_reports_f1(monkeypatch):
    """KoBEST는 다섯 과제(BoolQ · COPA · WiC · HellaSwag · SentiNeg)를 macro-F1로 보고한다. 예전엔 셋만 있어
    공개 모델(polyglot-ko)의 발표 수치와 나란히 놓을 수 없었다."""
    monkeypatch.setattr(ev, "score_continuations", lambda m, t, pairs, d, s=None: [
        1.0 if c in ("예", "긍정") else 0.0 for _, c in pairs])
    assert set(ev.FORMATTERS) == {"copa", "boolq", "hellaswag", "wic", "sentineg"} <= set(ev.BENCHMARKS)
    ctx, choices, label = ev.format_wic({"word": "배", "context_1": "[배]를 탔다.", "context_2": "[배]가 고프다.",
                                         "label": 0})
    assert "[배]를 탔다." in ctx and "'배'" in ctx and ctx.endswith("답: ") and choices[label] == "아니오"
    ctx, choices, label = ev.format_sentineg({"sentence": "별로 안 좋아요", "label": 0})
    assert choices[label] == "부정" and ctx.endswith("답: ")
    rows = [{"sentence": f"s{i}", "label": i % 2} for i in range(10)]
    r = ev.evaluate_choices(None, None, ev.format_sentineg, [], rows, 0, "cpu")
    assert r["acc"] == 0.5 and r["f1"]["acc"] == pytest.approx(1 / 3)  # 전부 '긍정' — 쏠림이 F1에 드러난다


def test_holm_adjustment():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5]) == [0.5] and holm([]) == []


def test_different_limits_are_paired_on_the_common_prefix():
    a = {"items": {"acc_calib": "1" * 100 + "0" * 50}, "acc_calib": 0.6, "n": 150}
    b = {"items": {"acc_calib": "0" * 20 + "1" * 480}, "acc_calib": 0.96, "n": 500}
    c = compare_benchmark(a, b)
    assert c["method"] == "paired" and c["n"] == 150 and "앞 150문항" in c["note"]


def test_wilson_interval_exact_values():
    """문서가 인용하는 값 그대로 (예전 테스트는 z²/4n² 항을 빼도 통과했다)."""
    assert [round(x, 4) for x in wilson_ci(20, 30)] == [0.4878, 0.8077]
    assert [round(x, 4) for x in wilson_ci(21, 30)] == [0.5212, 0.8334]
    assert [round(x, 4) for x in wilson_ci(96, 150)] == [0.5606, 0.7124]


def test_sft_eval_does_not_overwrite_the_committed_baseline(tmp_path):
    """기본 --out이 logs/sft_eval.json이라, 문서의 산술·반복 억제·DPO 평가 명령(--out 없이)이 README·
    RESULTS가 인용하는 기준값을 바꿔치웠다."""
    import torch

    from configs.ci_eval import model as cfg
    from model import GPT

    (tmp_path / "logs").mkdir()
    base = (tmp_path / "logs" / "sft_eval.json")
    base.write_text("{}")
    torch.manual_seed(0)
    torch.save({"model": GPT(cfg).state_dict(), "step": 1, "config": "ci_eval"}, tmp_path / "m.pt")
    (tmp_path / "q.json").write_text(json.dumps([{"type": "사실", "q": "수도는?", "a": ["서울"]}], ensure_ascii=False))
    cmd = [sys.executable, os.path.join(ROOT, "sft_eval.py"), "--models", "m=m.pt", "--questions", "q.json",
           "--tokenizer", os.path.join(ROOT, "tokenizer", "tokenizer.json"), "--skip-kobest", "--max-new", "4"]
    r = subprocess.run(cmd, cwd=tmp_path, env={**os.environ, "PYTHONPATH": ROOT}, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert base.read_text() == "{}" and (tmp_path / "logs" / "sft_eval_v2.json").exists()
