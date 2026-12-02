"""산술 SFT 데이터 검증: 조사, 풀이의 모든 등식, 학습/평가 겹침 없음."""

import re

import pytest

from data.make_math_sft import OPS, canon, generate, heldout_pairs, josa
from sft_eval import correct


def test_josa_follows_sino_korean_reading():
    cases = {(7, "은/는"): "은", (4, "으로/로"): "로", (100, "을/를"): "을", (8, "으로/로"): "로",
             (12, "과/와"): "와", (10, "과/와"): "과", (10, "으로/로"): "으로", (3, "으로/로"): "으로",
             (6, "으로/로"): "으로", (1, "으로/로"): "로", (0, "으로/로"): "으로", (25, "은/는"): "는",
             (1000, "이/가"): "이", (20000, "을/를"): "을", (19, "을/를"): "를"}
    for (n, pair), want in cases.items():
        assert josa(n, pair) == want, (n, pair)


def _check_equalities(text):
    """풀이 줄의 'x = y = z'가 전부 같은 값인지 — 식을 직접 계산해 본다."""
    line = text.splitlines()[0] if "\n" in text else text
    for eq in re.findall(r"[\d(][\d\s+\-×÷()=]*=[\d\s+\-×÷()=]*\d", line):
        parts = [p.strip() for p in eq.split("=")]
        vals = {eval(p.replace("×", "*").replace("÷", "//")) for p in parts if p}  # noqa: S307
        assert len(vals) == 1, (eq, vals)


def test_every_solution_is_arithmetically_correct():
    train, test = generate(3000, 100, seed=1)
    ops = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b,
           "mul": lambda a, b: a * b, "div": lambda a, b: a // b}
    for row in train:
        m = row["meta"]
        res = ops[m["op"]](m["a"], m["b"])
        ans = row["messages"][1]["content"]
        assert str(res) in ans
        if not m["word"]:
            assert ans.endswith(f"따라서 답은 {res}입니다.")
        _check_equalities(ans)
        if m["op"] == "div":
            assert m["a"] % m["b"] == 0
    for item in test:
        m = item["meta"]
        assert item["a"] == [str(ops[m["op"]](m["a"], m["b"]))]


def test_no_overlap_between_train_and_test_and_original_heldout():
    train, test = generate(5000, 200, seed=2)
    # 덧셈·곱셈은 순서를 바꾼 문제(9 × 3 / 3 × 9)도 같은 문제로 본다
    key = lambda r: canon(r["meta"]["op"], r["meta"]["a"], r["meta"]["b"])  # noqa: E731
    train_keys = {key(r) for r in train}
    test_keys = {key(r) for r in test}
    assert not train_keys & test_keys
    banned = heldout_pairs()
    assert len(banned) == 5  # 원래 held-out의 계산 문항 5개가 모두 인식된다
    assert not train_keys & banned and not test_keys & banned
    assert len(test) == 200 and len(test_keys) == 200


def test_deterministic():
    assert generate(200, 20, seed=5) == generate(200, 20, seed=5)
    assert generate(200, 20, seed=5) != generate(200, 20, seed=6)


def test_commuted_problems_do_not_leak():
    train, test = generate(20000, 200, seed=0)
    seen = {(r["meta"]["op"], r["meta"]["a"], r["meta"]["b"]) for r in train}
    for t in test:
        m = t["meta"]
        if m["op"] in ("add", "mul"):
            assert (m["op"], m["b"], m["a"]) not in seen, m


def test_test_items_are_not_echo_trivial_and_scored_on_last_number():
    _, test = generate(2000, 200, seed=0)
    for t in test:
        m = t["meta"]
        assert OPS[m["op"]](m["a"], m["b"]) not in (m["a"], m["b"])  # 11 × 1, 15 − 0 같은 문항 없음
        assert t["match"] == "last_number"
        assert not correct(t["q"], t["a"], t["match"])  # 질문을 따라 말하기만 해서는 못 맞힌다


def test_last_number_scoring():
    assert correct("47 + 38 = (40 + 30) + (7 + 8) = 70 + 15 = 85\n따라서 답은 85입니다.", ["85"], "last_number")
    assert not correct("85가 아니라 84입니다.", ["85"], "last_number")  # 중간에 정답이 있어도 마지막이 틀리면 오답
    assert correct("답은 1,000입니다.", ["1000"], "last_number")
    assert not correct("모르겠습니다.", ["3"], "last_number")


def test_heldout_path_does_not_depend_on_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert len(heldout_pairs()) == 5
    with pytest.raises(FileNotFoundError):  # 파일이 없으면 조용히 제외 목록을 비우지 않는다
        heldout_pairs(str(tmp_path / "없음.json"))


def test_keyword_match_respects_number_boundaries_and_question_echo():
    """예전 채점의 오답 → 정답 사례: 숫자+단위 키가 더 큰 수 안에서 걸렸고, 질문의 보기 목록을
    따라 쓴 답이 그 안의 키워드로 정답이 됐다(커밋된 SFT 결과에서 세 모델 모두)."""
    assert not correct("사과 13개가 남았어요.", ["3개", "세 개"])
    assert correct("사과 3개가 남았어요.", ["3개", "세 개"])
    assert not correct("국회의원의 임기는 14년입니다.", ["4년"])
    q = "'가지, 바나나, 사과' 중에서 과일이 아닌 것은?"
    assert not correct("'가지, 바나나, 사과' 중에서 과일이 아닌 것은 '사과'입니다.", ["가지"], question=q)
    assert correct("과일이 아닌 것은 가지입니다.", ["가지"], question=q)


def test_rescore_reproduces_committed_results():
    """logs/sft_eval.json은 지금 채점 규칙(오염 문항 제외)으로 다시 채점한 결과다."""
    import json

    from eval import load_exclude
    from sft_eval import excluded_items, rescore

    qs = json.load(open("evals/heldout_ko.json", encoding="utf-8"))
    saved = json.load(open("logs/sft_eval.json", encoding="utf-8"))
    ex = excluded_items(load_exclude("evals/contaminated_ids.json"), "evals/heldout_ko.json")
    assert ex == {1}
    for r in saved.values():
        again = rescore({"answers": [dict(a) for a in r["answers"]]}, qs, ex)
        assert again["heldout_acc"] == r["heldout_acc"] and again["excluded"] == 1


def test_add_sub_steps_work_one_place_at_a_time():
    """세 자리 덧셈 풀이가 예전엔 (480 + 350) + (6 + 7)이라 어려운 부분이 한 걸음에 남았고, 뺄셈은
    847 - 250 - 8이었다. 이제 각 단계는 자리 하나(0이 아닌 숫자 하나)짜리 수만 더하고 뺀다."""
    from data.make_math_sft import solve_add, solve_sub

    assert solve_add(486, 357) == "486 + 357 = (400 + 300) + (80 + 50) + (6 + 7) = 700 + 130 + 13 = 843"
    assert solve_sub(847, 258) == "847 - 258 = 847 - 200 - 50 - 8 = 647 - 50 - 8 = 597 - 8 = 589"
    assert solve_add(40, 30) == "40 + 30 = 70" and solve_add(100, 57) == "100 + 57 = 157"

    def one_place(n):
        return sum(d != "0" for d in str(n)) <= 1

    train, _ = generate(3000, 0, seed=2)
    seen = {"add": 0, "sub": 0}
    for row in train:
        m = row["meta"]
        if m["word"] or m["op"] not in seen:
            continue
        work = row["messages"][1]["content"].split("\n")[0]
        steps = work.split(" = ")
        if len(steps) <= 2:
            continue
        seen[m["op"]] += 1
        if m["op"] == "add":
            terms = re.findall(r"\d+", steps[1])
            assert all(one_place(int(t)) for t in terms), work
        else:
            for step in steps[1:-1]:
                assert all(one_place(int(t)) for t in re.findall(r"\d+", step)[1:]), work
    assert seen["add"] > 100 and seen["sub"] > 100
