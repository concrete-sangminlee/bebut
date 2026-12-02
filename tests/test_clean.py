"""data.clean의 MinHash 근사 중복 제거.

예전 구현은 gram마다 blake2b + 파이썬 큰 정수 연산을 64번 해서 2,000자 문서에 21ms가 걸렸고, 등록한
키를 파이썬 집합에 넣어 문서당 552바이트(3,300만 문서면 18GB)를 썼다. numpy로 바꾸면서 판정이
달라지지 않았는지(탐지 곡선), 정렬 배열로 합친 뒤에도 조회가 맞는지를 고정한다.
"""

import random

import pytest

from data.clean import MinHashDeduper

SYLL = [chr(0xAC00 + i) for i in range(400)]


def doc(rng, n=1500):
    return "".join(rng.choice(SYLL) if rng.random() < 0.85 else " " for _ in range(n))


def grams(t, n=5):
    return {t[i : i + n] for i in range(len(t) - n + 1)}


def pair_with_jaccard(rng, target):
    """5-gram 자카드가 target 근처인 문서 쌍 — 글자를 무작위로 바꾸는 비율을 이분 탐색한다."""
    a = doc(rng)
    noise = [rng.choice(SYLL) for _ in a]
    marks = [rng.random() for _ in a]
    lo, hi = 0.0, 1.0
    for _ in range(14):
        p = (lo + hi) / 2
        b = "".join(n if m < p else c for c, n, m in zip(a, noise, marks))
        ga, gb = grams(a), grams(b)
        j = len(ga & gb) / len(ga | gb)
        lo, hi = (p, hi) if j > target else (lo, p)
    return a, b, j


def detection_rate(target, n=40):
    rng = random.Random(f"jaccard-{target}")
    hits = 0
    for k in range(n):
        a, b, j = pair_with_jaccard(rng, target)
        assert abs(j - target) < 0.03
        d = MinHashDeduper(seed=k)
        assert not d.is_duplicate(a)
        hits += d.is_duplicate(b)
    return hits / n


def test_s_curve():
    # 8밴드 × 8행의 이론값: 자카드 0.9 → 99%, 0.45 → 1.3%. 해시 함수들이 서로 상관되면(예: 64개 순열이
    # 사실상 몇 개뿐이면) 곡선이 완만해져 낮은 쪽이 크게 오르고 높은 쪽이 내려간다
    assert detection_rate(0.9) >= 0.9
    assert detection_rate(0.45) <= 0.1


def test_exact_and_distinct():
    rng = random.Random(0)
    d = MinHashDeduper()
    a, b = doc(rng), doc(rng)
    assert not d.is_duplicate(a)
    assert d.is_duplicate(a)
    assert not d.is_duplicate(b)


def test_short_text_and_surrogates():
    d = MinHashDeduper()
    assert len(d.band_keys("")) == 8
    assert len(d.band_keys("짧다")) == 8
    # 잘못 디코드된 웹 문서에 섞이는 짝 없는 서로게이트도 예외 없이 처리
    assert len(d.band_keys("가나다라마바사\ud800아자차카타파하" * 3)) == 8


def test_keys_are_deterministic():
    # 서명은 워커 프로세스에서 계산하고 판정은 메인 프로세스가 하므로 인스턴스가 달라도 같아야 한다
    text = doc(random.Random(1))
    assert MinHashDeduper().band_keys(text) == MinHashDeduper().band_keys(text)


@pytest.mark.parametrize("merge_every", [1, 3, 1 << 20])
def test_compact_index_lookup(merge_every):
    """최근 등록분(집합)과 정렬 배열 양쪽에 있는 키가 모두 조회돼야 한다."""
    rng = random.Random(2)
    d = MinHashDeduper()
    d.MERGE_EVERY = merge_every
    docs = [doc(rng, 400) for _ in range(20)]
    assert not any(d.is_duplicate(x) for x in docs)
    assert all(d.is_duplicate(x) for x in docs)
    if merge_every == 1:
        assert all(len(s) == 0 for s in d._recent) and len(d._sorted[0]) == 20
