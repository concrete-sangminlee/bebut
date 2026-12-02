"""문서 정제 필터.

FineWeb-2는 이미 강하게 정제된 코퍼스라(언어 필터, dedup, 품질 필터 적용됨)
여기서는 가벼운 안전망만 둔다: 길이, 한글 비율(한국어 소스에만), 반복 비율.
MinHash 근사 중복 제거는 위키 등 소스 간 중복 제거용.
"""

import hashlib
import re

import numpy as np

_hangul = re.compile(r"[가-힣]")


def hangul_ratio(text: str) -> float:
    """공백 제외 문자 중 한글 음절 비율."""
    stripped = re.sub(r"\s", "", text)
    if not stripped:
        return 0.0
    return len(_hangul.findall(stripped)) / len(stripped)


def repetition_ratio(text: str, n: int = 20) -> float:
    """문자 n-gram 중복 비율 — 보일러플레이트·스팸 감지. 블록이 k번 반복되면 약 1 - 1/k.

    모든 위치에서 n-gram을 뗀다(슬라이딩). 예전에는 0, 20, 40 … 자리에서만 떼서, 길이가 20의
    배수와 어긋나는 문단(예: 507자)을 10번 반복해도 n-gram이 전부 달라 0.0이 나왔다.
    """
    if len(text) < n * 2:
        return 0.0
    grams = [text[i : i + n] for i in range(len(text) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


VAL_FRACTION = 0.005  # data.prepare와 data.prepare_anneal이 같은 값을 써야 한다


def is_val(text: str, fraction: float = VAL_FRACTION) -> bool:
    """문서 내용의 해시로 val 문서인지 정한다.

    예전에는 '처음 나온 문서 N토큰'을 val로 썼다. 그러면 (1) annealing이 교과서·위키·
    instruction을 dedup 없이 여러 번 반복할 때 val 문서가 2회차부터 train에 들어갔고,
    (2) annealing이 같은 데이터셋을 처음부터 다시 읽어 사전학습 val 문서를 train에 넣었다.
    해시로 정하면 같은 문서는 반복 회차·스크립트·순서와 무관하게 늘 같은 쪽이다.
    """
    h = hashlib.blake2b(text[:2000].encode("utf-8", "surrogatepass"), digest_size=8,
                        person=b"bebut-val").digest()
    return int.from_bytes(h, "big") < fraction * 2**64


def keep_document(text: str, korean_source: bool = True) -> bool:
    if len(text) < 200:  # 너무 짧은 문서는 문맥 학습에 도움 안 됨
        return False
    if korean_source and hangul_ratio(text) < 0.3:
        return False
    if repetition_ratio(text) > 0.5:
        return False
    return True


class MinHashDeduper:
    """MinHash 서명 기반 근사 중복 제거.

    문서를 문자 5-gram 집합으로 보고, num_perm개의 해시 함수 각각에 대한 최소값을
    서명으로 삼는다. 두 문서의 서명이 밴드 단위로 하나라도 일치하면 중복으로 판정
    (LSH banding: 8밴드 × 8행이면 자카드 0.5에서 3%, 0.7에서 38%, 0.9에서 99%를 잡는다).

    numpy로 계산한다: 5-gram은 문자 코드를 64비트로 섞어 해시하고, num_perm개의 해시 함수는 서로 다른
    시드와 XOR한 뒤 splitmix64로 섞는다. 예전엔 gram마다 blake2b + 파이썬 큰 정수 연산을 64번 해서
    2,000자 문서 하나에 21ms였다 — 지금은 0.6ms(약 35배). 해시가 바뀌었으므로 경계선(자카드 0.6~0.7)
    문서의 판정은 예전 구현과 조금 다를 수 있다 (탐지 곡선 자체는 같다: tests/test_clean.py).

    등록한 키는 밴드마다 정렬된 uint64 배열 + 작은 집합(최근 등록분)으로 둔다. 예전 파이썬 집합은 문서당
    552바이트라 26B 토큰 데이터(3,300만 문서)에서 메인 프로세스만 18GB를 썼다 — 지금은 약 70바이트.
    """

    MERGE_EVERY = 1 << 20  # 최근 등록분이 이만큼 쌓이면 정렬 배열로 합친다

    def __init__(self, num_perm: int = 64, bands: int = 8, ngram: int = 5, seed: int = 42):
        assert num_perm % bands == 0
        self.num_perm = num_perm
        self.bands = bands
        self.rows = num_perm // bands
        self.ngram = ngram
        self.seeds = np.random.default_rng(seed).integers(0, 1 << 63, num_perm, dtype=np.uint64)
        self._sorted = [np.empty(0, dtype=np.uint64) for _ in range(bands)]
        self._recent: list[set[int]] = [set() for _ in range(bands)]

    @staticmethod
    def _mix(x):
        """splitmix64 끝부분 — uint64 배열을 제자리에서 섞는다 (곱셈은 2^64로 감긴다)."""
        x ^= x >> np.uint64(30)
        x *= np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(27)
        x *= np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
        return x

    def _signature(self, text: str) -> np.ndarray:
        cps = np.frombuffer(text.encode("utf-32-le", "surrogatepass"), dtype="<u4").astype(np.uint64)
        n = len(cps) - self.ngram + 1
        if n <= 0:
            return np.zeros(self.num_perm, dtype=np.uint64)
        h = np.zeros(n, dtype=np.uint64)
        with np.errstate(over="ignore"):
            for j in range(self.ngram):  # 5-gram 해시: 글자를 하나씩 섞어 넣는다
                h = self._mix(h ^ (cps[j : j + n] + np.uint64(0x9E3779B97F4A7C15)))
            grams = np.unique(h)
            sig = np.empty(self.num_perm, dtype=np.uint64)
            for s in range(0, self.num_perm, 8):  # 긴 문서도 메모리가 (8, gram 수)를 넘지 않게
                sig[s : s + 8] = self._mix(grams[None, :] ^ self.seeds[s : s + 8, None]).min(axis=1)
        return sig

    def band_keys(self, text: str) -> list[bytes]:
        """밴드별 해시 키 — 계산 비용의 대부분이 여기라 워커에서 병렬 실행 가능."""
        sig = self._signature(text)
        return [hashlib.blake2b(sig[b * self.rows : (b + 1) * self.rows].tobytes(), digest_size=8).digest()
                for b in range(self.bands)]

    def _has(self, b: int, k: int) -> bool:
        if k in self._recent[b]:
            return True
        arr = self._sorted[b]
        i = int(np.searchsorted(arr, np.uint64(k)))
        return i < len(arr) and int(arr[i]) == k

    def check_keys(self, keys: list[bytes]) -> bool:
        """미리 계산된 키로 중복 판정 + 등록. 조회만이라 매우 빠르다."""
        ints = [int.from_bytes(k, "little") for k in keys]
        if any(self._has(b, k) for b, k in enumerate(ints)):
            return True
        for b, k in enumerate(ints):
            self._recent[b].add(k)
        if len(self._recent[0]) >= self.MERGE_EVERY:
            for b in range(self.bands):
                new = np.fromiter(self._recent[b], dtype=np.uint64, count=len(self._recent[b]))
                self._sorted[b] = np.union1d(self._sorted[b], new)
                self._recent[b] = set()
        return False

    def is_duplicate(self, text: str) -> bool:
        """중복이면 True. 아니면 등록하고 False."""
        return self.check_keys(self.band_keys(text))
