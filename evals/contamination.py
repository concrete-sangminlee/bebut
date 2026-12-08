"""벤치마크 오염 검사 — 평가 문항이 학습 데이터에 들어 있는지 단어 n-gram으로 찾는다.

평가 문항이 학습 데이터에 있으면 점수는 실력이 아니라 기억을 잰다. 이 프로젝트는 이미
SFT 검증 loss에서 그 일을 겪었다(annealing에 SFT 데이터를 넣었기 때문). 여기서는
벤치마크(KMMLU · HAE-RAE · KOBEST)와 자체 문항을 학습 데이터와 대조한다:
SFT(KoAlpaca · KULLM v2), annealing 교과서(maywell/korean_textbooks 17개 구성, mmlu_* 포함),
위키백과(사전학습 1.1% — 260M에서 소진 · annealing 15%), 나무위키(annealing 15%), 사전학습 웹
(FineWeb-2 ko train 전체, 사전학습 82% · annealing 23%). 영어 FineWeb-Edu만 대상에 없다.

방법 (GPT-3·Llama 2의 n-gram 오염 검사와 같은 계열, 단위만 띄어쓰기를 뺀 글자):
- 텍스트를 NFKC 정규화 + 소문자로 바꾸고 문자·숫자(한글·한자·라틴·그리스 등)만 남겨 단어(어절)로
  자른 뒤, 띄어쓰기 없이 이어 붙인 글자열에서 비교한다
- 문항마다 이 글자열의 24글자 조각(모든 위치)을 색인에 넣는다. 10~23글자짜리 짧은 문항은 문항 전체를
  한 덩어리로 넣어, 학습 데이터에서 어절 경계로 시작하고 끝나는 자리에 통째로 있을 때만 걸리게 한다
  (10글자 미만은 '검사 불가')
- 예전엔 단어 8-gram이었다. 한국어는 띄어쓰기가 사람마다 달라 한 곳만 달라도 그 자리를 지나는 키
  8개가 모두 어긋났다 — KMMLU 1,500문항 표본에서 질문의 띄어쓰기 한 곳을 붙이면 그대로 베낀 문항의
  탐지가 95%에서 25%로 떨어졌다. 그리고 5단어 미만인 문항(BoolQ 질문의 28%)은 검사하지 못했다
- 정보가 없는 키는 버린다: 숫자가 아닌 글자가 절반(짧은 문항은 8글자) 미만인 키
  ("1234567의", 수식 조각이 우연히 겹치는 것을 막는다)
- 문항이 여러 필드로 이뤄지면 필드마다 따로 키를 만든다 — 필드 이음새를 가로지르는 키는
  실제 데이터에 나올 수 없는 문자열이라 겹침 비율만 깎는다
- 문항이 여러 표기로 나올 수 있으면(COPA: "전제 그래서 결과", "결과 그래서 전제" …) 표기마다
  키를 만들고 가장 많이 겹친 표기의 비율을 쓴다
- 겹침 = 문항 키 중 학습 데이터에 나온 비율. 기준(기본 0.5) 이상이면 '질문 겹침'

선다형(KMMLU · HAE-RAE · HellaSwag)은 질문 겹침만으로 오염이라 하지 않는다. 시험 문제 줄기는
상투적이라("…에 관한 설명으로 옳지 않은 것은? (다툼이 있으면 판례에 따름)") 같은 줄기가 다른
시험에 보기만 바뀌어 나오는 일이 흔하다. 그래서 문서 안에서 문항의 키가 이어 걸린 구간을
'출현' 하나로 묶고, **그 출현 하나만으로 겹침이 기준 이상이고, 바로 뒤(WINDOW 단어 안)에
정답 보기가 나와야** 오염으로 본다. 정답 표기가 조금 달라도 다른 보기 2개 이상이 (3개까지)
전부 그 자리에 나오면 같은 문항으로 본다. 두 글자 이상인 단어가 없는 보기(ㄱ·ㄴ, 한 자리
숫자)와 줄기 안에 이미 있는 보기는 확인에 쓰지 않고, 그래서 확인할 수 없는 문항은
'unverifiable'로 따로 센다. 보기는 단어 경계에서 맞추되, 한글로 끝나면 조사·어미가 붙어도
된다("담자균류입니다"). 워커가 문서를 읽는 김에 확인하므로 따로 다시 읽지 않는다.

24글자(대략 8어절)를 쓰는 이유: "다음 중 옳지 않은 것은?" 같은 시험 상투구는 10여 글자라 걸리지
않고, 문항 고유의 문장이 그대로 들어 있을 때만 걸린다. 출현 구간 · 정답 보기를 찾는 범위(WINDOW)는
예전처럼 단어 단위다.

BoolQ 지문은 위키백과 문단이라 따로 'boolq_passage'로 잰다. 지문이 학습 데이터에 있는 것은
'지문 노출'이지 문항(질문·정답) 노출이 아니므로 오염 id 목록에는 넣지 않는다.

사용:
  python -m evals.contamination                              # SFT 데이터 대조 (수 분)
  python -m evals.contamination --train koalpaca kullm textbooks wiki namuwiki web \\
      --out logs/contamination.json --out-ids evals/contaminated_ids.json   # 4코어 약 3시간
  python -m evals.contamination --train web:0-1 ...         # 웹 파일 일부만 (정렬 순서 0~24)
  python -m evals.contamination --train-jsonl my_sft.jsonl   # 직접 만든 데이터
  # 나눠서 훑고 합치기: 출처마다 --save-found, 마지막에 --load-found a.json b.json
  # (--load-found만 주면 새로 훑지 않는다). 근거 출처#행은 키마다 '처음 본' 것 하나라 워커 순서에
  # 따라 달라질 수 있다 (집계는 같다)

결과: 평가 세트별 (문항 수, 검사 가능, 질문 겹침, 오염, 하나라도 겹침) + 문항과 근거(학습 데이터
출처#행) + 오염 문항 id 목록. id 목록은 final_eval.py · eval.py --exclude-ids로 넘겨 오염 문항을
뺀 점수를 낼 수 있다.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from multiprocessing import get_context

CHARS = 24  # 키 길이 (띄어쓰기를 뺀 글자)
MIN_CHARS = 10  # 이보다 짧은 필드는 검사하지 않는다 (10~23글자는 필드 전체가 키 하나)
MIN_SHORT_CONTENT = 8  # 짧은 필드 키에 필요한 숫자 아닌 글자 수 (긴 키는 CHARS의 절반)
WINDOW = 200  # 겹친 줄기 뒤에서 정답 보기를 찾는 범위 (단어)
RUN_GAP = 8  # 키 위치가 이만큼(단어) 안에서 이어지면 같은 출현으로 묶는다
MAX_HITS = 6000  # 문서 하나에서 문항 하나당 기록하는 키 위치 상한 (기출 모음 페이지 대비)
VERSION = "chars-v2"  # 키 방식 — 다른 방식으로 저장한 대조 결과(--save-found)와 섞이지 않게 지문에 넣는다
# 보기 뒤에 붙어도 되는 조사·어미의 첫 글자 ("담자균류입니다", "청문을")
_JOSA = set("이가은는을를의에와과로으도만라란께까보처나랑요다임인입일며고")
_WORD = re.compile(r"[^\W_]+")  # 모든 문자 체계의 문자·숫자 (밑줄 제외)
EXPOSURE_ONLY = {"boolq_passage"}  # 노출만 보고하고 오염 id에는 넣지 않는 평가 세트


def words(text: str) -> list[str]:
    """NFKC(전각 → 반각, 호환 자모 → 일반 자모) + 소문자 후 단어 목록."""
    return _WORD.findall(unicodedata.normalize("NFKC", str(text)).lower())


def _nondigit(s: str) -> int:
    return sum(not c.isdigit() for c in s)


def item_keys(ws: list[str]) -> list[str]:
    """한 필드의 검사 단위 (띄어쓰기를 뺀 글자열): CHARS글자 이상이면 모든 위치의 CHARS글자 조각,
    MIN_CHARS~CHARS-1글자면 필드 전체 하나, 더 짧으면 없음. 숫자 아닌 글자가 모자란 키는 버린다.
    순서를 지키며 중복을 없앤다."""
    s = "".join(ws)
    if len(s) >= CHARS:
        grams = (s[i:i + CHARS] for i in range(len(s) - CHARS + 1))
        return list(dict.fromkeys(g for g in grams if _nondigit(g) >= CHARS // 2))
    if len(s) >= MIN_CHARS and _nondigit(s) >= MIN_SHORT_CONTENT:
        return [s]
    return []


def form_keys(form) -> list[str]:
    """표기 하나(필드 목록)의 키 — 필드마다 따로 만든다 (이음새를 가로지르지 않는다)."""
    keys = []
    for field in form:
        keys += item_keys(words(field))
    return list(dict.fromkeys(keys))


def choice_check(stem: str, answer: str, options) -> tuple:
    """선다형 확인용 (정답, 다른 보기들) — 정규화한 문자열. 쓸 수 없는 보기는 뺀다:
    두 글자 이상인 단어가 없거나(ㄱ·ㄴ, 한 자리 숫자, 1.5) 줄기 안에 이미 있는 말
    (줄기가 겹치면 저절로 나온다)."""
    s = f" {' '.join(words(stem))} "

    def usable(t):
        ws = words(t)
        t = " ".join(ws)
        return t if any(len(w) >= 2 for w in ws) and f" {t}" not in s else None

    ans = usable(answer)
    others = tuple(dict.fromkeys(o for o in map(usable, options) if o and o != ans))
    return ans, others


def follows(option: str, win: str) -> bool:
    """win(앞뒤에 공백을 붙인 단어열)에 보기가 단어 경계에서 나오는가. 끝은 공백이어야 하고,
    보기가 한글로 끝나면 조사·어미가 붙어도 된다 — "120"은 "1200"에, "자낭균"은 "자낭균류"에
    걸리지 않지만 "담자균류"는 "담자균류입니다"에 걸린다."""
    k = win.find(f" {option}")
    while k >= 0:
        nxt = win[k + 1 + len(option)]  # win이 공백으로 끝나므로 항상 있다
        if nxt == " " or ("가" <= option[-1] <= "힣" and nxt in _JOSA):
            return True
        k = win.find(f" {option}", k + 1)
    return False


# ---------------- 평가 세트: (평가 세트, id, 표기 목록[, (정답, 보기들)[, 정답에만 있는 단어]]) ----------------
# id 형식은 eval.py의 --exclude-ids와 같다: <벤치마크>/<설정>/<test 인덱스>
# 표기 목록: [[필드, ...], ...] — 가장 많이 겹친 표기로 판정한다. 문자열 하나도 받는다.
# (정답, 보기들)이 있으면 선다형 — 줄기 뒤에 정답이 이어 나와야 오염이다.


def haerae_fields(question: str) -> list[str]:
    """HAE-RAE 질문은 1,538개 중 623개가 "질문 ### 참고:지문" 형태이고, 98개는 지문 자리에 문자열
    "nan"이 들어 있다. 통째로 한 필드로 두면 8-gram이 "참고"·"nan"을 가로질러 — 학습 데이터에
    그대로 베껴져 있어도 그런 키는 나올 수 없다 — 짧은 질문은 키가 하나도 맞지 않았다.
    질문과 지문을 따로 키로 만들고, 머리글과 nan은 버린다."""
    parts = re.split(r"#+\s*참고\s*:", question)
    return [p.strip() for p in parts if p.strip() and p.strip().lower() not in ("nan", "none")]


def copa_forms(row) -> list[list[str]]:
    """COPA 문항이 텍스트에 나올 수 있는 표기들. 전제·답은 대개 2~4어절이라 따로는 검사할 수
    없고, 이어 쓴 문장으로만 잡힌다. 첫 표기는 eval.format_copa가 만드는 채점 문맥과 같다."""
    p, a = row["premise"], row[f"alternative_{row['label'] + 1}"]
    if row["question"] == "원인":  # 전제가 결과, 답이 원인
        return [[f"{p} 왜냐하면 {a}"], [f"{p} {a}"], [f"{a} 그래서 {p}"], [f"{a} {p}"]]
    return [[f"{p} 그래서 {a}"], [f"{p} {a}"]]


def copa_must(row):
    """정답에만 있는 단어. '여자는 머리를 잘랐다' / '여자는 머리를 길렀다'처럼 두 답이 앞부분을
    공유하면, 전제 + 오답만 있는 글도 키의 절반을 채워 오염으로 잡혔다. 겹친 키 중 하나는
    이 단어를 담아야 오염이다."""
    right = set(words(row[f"alternative_{row['label'] + 1}"]))
    wrong = set(words(row[f"alternative_{2 - row['label']}"]))
    return frozenset(right - wrong) or None


def iter_evals(names):
    from datasets import get_dataset_config_names, load_dataset

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in names:
        if name == "kmmlu":
            for sub in get_dataset_config_names("HAERAE-HUB/KMMLU"):
                for i, r in enumerate(load_dataset("HAERAE-HUB/KMMLU", sub, split="test")):
                    options = [r[k] for k in "ABCD"]
                    yield name, f"kmmlu/{sub}/{i}", r["question"], (options[int(r["answer"]) - 1], options)
        elif name == "haerae":
            for cat in get_dataset_config_names("HAERAE-HUB/HAE_RAE_BENCH_1.0"):
                for i, r in enumerate(load_dataset("HAERAE-HUB/HAE_RAE_BENCH_1.0", cat, split="test")):
                    keys = [k for k in "abcde" if isinstance(r.get(k), str)
                            and r[k].strip() not in ("", "None", "nan")]
                    ans = str(r["answer"]).strip().lower()
                    yield (name, f"haerae/{cat}/{i}", [haerae_fields(r["question"])],
                           (r[ans] if ans in keys else "", [r[k] for k in keys]))
        elif name in ("copa", "boolq", "hellaswag"):
            for i, r in enumerate(load_dataset("skt/kobest_v1", name, split="test")):
                item_id = f"kobest/{name}/{i}"
                if name == "copa":
                    yield name, item_id, copa_forms(r), None, copa_must(r)
                elif name == "boolq":  # 질문이 문항, 지문은 위키백과 문단이라 노출만 따로 잰다
                    yield name, item_id, r["question"]
                    yield "boolq_passage", item_id, r["paragraph"]
                else:  # 문맥이 겹치고 그 뒤에 정답 결말이 이어지면 오염
                    endings = [r[f"ending_{k}"] for k in range(1, 5)]
                    yield name, item_id, r["context"], (endings[r["label"]], endings)
        elif name in ("heldout", "math"):
            fn = "heldout_ko.json" if name == "heldout" else "math_heldout_ko.json"
            with open(os.path.join(root, "evals", fn), encoding="utf-8") as f:
                for i, q in enumerate(json.load(f)):
                    yield name, f"{name}/{i}", q["q"]
        else:
            raise ValueError(f"모르는 평가 세트: {name}")


# ---------------- 학습 데이터: (출처, 행 번호, 텍스트) ----------------

TRAIN_SOURCES = {
    "koalpaca": [("beomi/KoAlpaca-v1.1a", None, ("instruction", "output"))],
    "kullm": [("nlpai-lab/kullm-v2", None, ("instruction", "input", "output"))],
    "wiki": [("wikimedia/wikipedia", "20231101.ko", ("text",))],         # 1.4GB
    "namuwiki": [("heegyu/namuwiki-extracted", None, ("text",))],      # 9.7GB
}
WEB_DIR = "datasets/HuggingFaceFW/fineweb-2/data/kor_Hang/train"  # parquet 25개, 106GB


def _web_parts(spec):
    """사전학습 웹(FineWeb-2 ko train). "web"은 전체, "web:2-9"는 정렬 순서로 2~9번 파일.
    파일마다 따로 읽어 근거가 '파일#행'으로 남는다 — 커서 나눠 훑을 때(--save-found) 쓴다."""
    from huggingface_hub import HfFileSystem

    files = sorted(f.rsplit("/", 1)[1] for f in HfFileSystem().ls(WEB_DIR, detail=False))
    lo, hi = (0, len(files) - 1) if spec == "web" else map(int, spec[4:].split("-"))
    return [("parquet", [f"hf://{WEB_DIR}/{fn}"], ("text",)) for fn in files[lo:hi + 1]]


def _parts(name):
    if name == "textbooks":
        from data.prepare_anneal import TEXTBOOK_PARTS  # annealing에 실제로 쓴 구성 그대로

        return [(ds, cfg, ("text",)) for ds, cfg in TEXTBOOK_PARTS]
    if name == "web" or name.startswith("web:"):
        return _web_parts(name)
    if name not in TRAIN_SOURCES:
        raise ValueError(f"모르는 학습 데이터: {name}")
    return TRAIN_SOURCES[name]


ROW_FIELDS = ("messages", "prompt", "instruction", "input", "chosen", "rejected", "output", "text")


def row_text(row) -> str:
    """JSONL 한 행의 텍스트 — SFT(messages, instruction/input/output)와 DPO(prompt/messages + chosen/
    rejected, 문자열이든 대화 목록이든) 형식을 모두 읽는다. 예전엔 DPO 행이 빈 문자열이 돼 이 저장소의
    선호도 데이터는 언제나 '오염 0'으로 나왔고, content가 null인 메시지 하나에 TypeError로 멈췄다."""
    parts = []

    def add(v):
        if isinstance(v, str):
            parts.append(v)
        elif isinstance(v, dict):
            add(v.get("content"))
        elif isinstance(v, list):
            for x in v:
                add(x)

    for k in ROW_FIELDS:
        add(row.get(k))
    return " ".join(parts)


def iter_train(names, jsonl_paths=(), limit=None):
    for name in names:
        from datasets import load_dataset  # --train-jsonl만 줄 때는 datasets가 없어도 된다

        for ds_name, cfg, fields in _parts(name):
            if isinstance(cfg, list):  # parquet 파일을 직접 읽는다 (웹)
                src = "HuggingFaceFW/fineweb-2/kor_Hang/" + cfg[0].rsplit("/", 1)[1].removesuffix(".parquet")
                rows = load_dataset(ds_name, data_files=cfg, split="train", streaming=True)
            else:
                src = ds_name + (f"/{cfg}" if cfg else "")
                rows = load_dataset(ds_name, cfg, split="train", streaming=True)
            for i, r in enumerate(rows):
                if limit and i >= limit:
                    break
                yield src, i, " ".join(str(r.get(f) or "") for f in fields)
    for path in jsonl_paths:
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if limit and i >= limit:
                    break
                yield path, i, row_text(json.loads(line))


# ---------------- 색인 ----------------


def build_index(eval_items):
    """평가 문항 → (문항별 정보, 색인).

    문항별 정보: (평가 세트, id) → (표시 텍스트, 표기별 키 목록, 선다형 번호 또는 None).
    BoolQ 질문과 지문은 같은 id를 쓰므로 평가 세트까지 묶어 구분한다.
    색인: {"keys": 길이(글자)별 키 집합 — CHARS는 조각 키, 그보다 짧으면 필드 전체 키,
           "key_items": 키 → 그 키를 가진 선다형 문항 번호들,
           "choices": 선다형 번호 → (정답, 다른 보기들, 키 수)}
    """
    per_item, keys, key_items, choices = {}, {}, {}, []
    for item in eval_items:
        bench, item_id, forms = item[:3]
        if isinstance(forms, str):
            forms = [[forms]]
        fk = [form_keys(f) for f in forms]
        text = " / ".join(forms[0])
        cidx, must = None, (item[4] if len(item) > 4 else None)
        if len(item) > 3 and item[3] is not None:  # 선다형은 표기가 하나다
            cidx = len(choices)
            choices.append((*choice_check(text, *item[3]), len(fk[0])))
            for g in dict.fromkeys(g for ks in fk for g in ks):
                key_items.setdefault(g, []).append(cidx)
        per_item[(bench, item_id)] = (text, fk, cidx, must)
        for g in (g for ks in fk for g in ks):
            keys.setdefault(len(g), set()).add(g)
    return per_item, {"keys": keys, "key_items": {g: tuple(v) for g, v in key_items.items()},
                      "choices": choices}


def index_digest(index, threshold) -> str:
    """색인 지문 — 저장해 둔 대조 결과(--save-found)가 같은 색인·설정으로 만든 것인지 확인한다."""
    h = hashlib.sha256(f"{VERSION} {CHARS} {MIN_CHARS} {WINDOW} {RUN_GAP} {MAX_HITS} {threshold}\n".encode())
    for g in sorted(g for ks in index["keys"].values() for g in ks):
        h.update(g.encode() + b"\n")
    h.update(json.dumps(index["choices"], ensure_ascii=False).encode())
    return h.hexdigest()[:16]


# ---------------- 대조 ----------------

_IDX = None  # 워커 안의 색인 (조각 키 집합, 짧은 키 집합, 짧은 키 머리 → 길이들, key_items, choices, 기준)


def _init(idx):
    """워커 초기화. 색인을 인자로 받아야 spawn·forkserver(macOS·Windows 기본, 파이썬 3.14부터
    리눅스 기본)에서도 워커가 빈 색인으로 돌지 않는다. fork면 인자를 복사 없이 물려받는다."""
    global _IDX
    _IDX = idx


def scan_index(index, threshold):
    """색인 → 워커가 쓰는 형태. 짧은 키는 머리 MIN_CHARS글자로 먼저 거른다 (길이마다 훑지 않게)."""
    keys = index["keys"]
    short, heads = set(), {}
    for n, ks in keys.items():
        if n != CHARS:
            short |= ks
            for g in ks:
                heads.setdefault(g[:MIN_CHARS], set()).add(n)
    return (frozenset(keys.get(CHARS, ())), frozenset(short), {h: tuple(sorted(v)) for h, v in heads.items()},
            index["key_items"], index["choices"], threshold)


def doc_hits(ws, long_keys, short_keys, heads):
    """문서(단어 목록)에서 색인 키가 나온 자리 → [(키, 시작 단어, 끝 단어(다음 단어 번호))].

    조각 키는 띄어쓰기를 뺀 글자열의 모든 위치에서 찾는다 — 띄어쓰기가 달라도 같은 자리다. 필드 전체
    키(짧은 문항)는 어절 경계에서 시작하고 끝나는 자리만 본다 ("비가많이와서땅이젖었다"가
    "…젖었다가"의 일부로 걸리지 않게)."""
    d = "".join(ws)
    word_of = []
    starts = []
    for j, w in enumerate(ws):
        starts.append(len(word_of))
        word_of += [j] * len(w)
    out = []
    if long_keys:
        for q in range(len(d) - CHARS + 1):
            g = d[q:q + CHARS]
            if g in long_keys:
                out.append((g, word_of[q], word_of[q + CHARS - 1] + 1))
    if heads:
        start_set = set(starts)
        for j, q in enumerate(starts):
            lens = heads.get(d[q:q + MIN_CHARS])
            if not lens:
                continue
            for n in lens:
                e = q + n
                if e <= len(d) and (e == len(d) or e in start_set) and d[q:e] in short_keys:
                    out.append((d[q:e], j, word_of[e - 1] + 1))
    return out


def _better(a, b):
    """선다형 확인 결과 (출처, 행, 정답이 이어 나옴, 이어 나온 다른 보기 수, 출현 겹침) 중 나은 것."""
    return b if a is None or b[2:] > a[2:] else a


def runs(hits):
    """한 문서 안 키 위치들 [(시작, 끝, 키)] → 이어 걸린 구간(출현)들 [[키 집합, 구간 끝]]."""
    out = []
    for j, e, g in sorted(hits):
        if out and j <= out[-1][1] + RUN_GAP:
            out[-1][0].add(g)
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([{g}, e])
    return out


def _scan(batch):
    """워커: 문서들에서 색인에 있는 키를 찾는다.

    found: 키 → 처음 본 (출처, 행). verified: 선다형 번호 → 가장 나은 확인 결과. 확인은
    출현(이어 걸린 구간)마다 한다 — 그 출현 하나의 겹침이 기준 이상일 때만, 구간 바로 뒤
    WINDOW 단어 안에 정답·다른 보기가 있는지 본다."""
    long_keys, short_keys, heads, key_items, choices, threshold = _IDX
    found, verified = {}, {}
    for src, i, text in batch:
        ws = words(text)
        hits = {}
        for g, j, e in doc_hits(ws, long_keys, short_keys, heads):
            if g not in found:
                found[g] = (src, i)
            for cidx in key_items.get(g, ()):
                h = hits.setdefault(cidx, [])
                if len(h) < MAX_HITS:
                    h.append((j, e, g))
        for cidx, h in hits.items():
            ans, others, nkeys = choices[cidx]
            for ks, end in runs(h):
                if len(ks) / nkeys < threshold:  # 상투구 하나 · 다른 문항의 일부만 걸린 자리
                    continue
                win = f" {' '.join(ws[end:end + WINDOW])} "
                r = (src, i, bool(ans) and follows(ans, win), sum(follows(o, win) for o in others),
                     round(len(ks) / nkeys, 3))
                verified[cidx] = _better(verified.get(cidx), r)
    return found, verified


def _batches(it, size=256):
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


def scan(train_iter, index, workers=4, threshold=0.5, progress_every=200_000, start_method=None):
    """학습 데이터를 훑는다 → (found, verified, 출처별 행 수). threshold는 report와 같은 값을 쓴다.
    start_method: None이면 플랫폼 기본 (fork · spawn · forkserver 모두 같은 결과)."""
    idx = scan_index(index, threshold)
    found, verified, rows, counts, t0 = {}, {}, 0, {}, time.time()

    def counted():
        nonlocal rows
        for src, i, text in train_iter:
            rows += 1
            counts[src] = counts.get(src, 0) + 1
            if rows % progress_every == 0:
                print(f"  {rows:,}행 훑음, 겹친 키 {len(found):,} ({time.time() - t0:.0f}s)",
                      file=sys.stderr, flush=True)
            yield src, i, text

    def merge(part):
        f, v = part
        for g, ev in f.items():
            found.setdefault(g, ev)
        for c, r in v.items():
            verified[c] = _better(verified.get(c), r)

    if workers > 1:
        ctx = get_context(start_method)
        with ctx.Pool(workers, initializer=_init, initargs=(idx,)) as pool:
            for part in pool.imap_unordered(_scan, _batches(counted()), chunksize=4):
                merge(part)
    else:
        _init(idx)
        for b in _batches(counted()):
            merge(_scan(b))
    return found, verified, counts


def report(per_item, index, found, verified, threshold=0.5, examples=5, limit=50):
    """평가 세트별 집계와 오염 문항 id 목록.

    세트마다 items · checkable · any_match · flagged(질문 겹침 ≥ threshold) ·
    contaminated(오염 — 선다형은 정답까지 이어 나온 것) · unverifiable(질문은 겹쳤지만 쓸 수 있는
    보기가 없어 확인할 수 없는 선다형), examples(오염 문항 앞 몇 개),
    question_only(질문만 겹치고 정답은 안 이어진 선다형 문항), partial(일부만 겹친 문항),
    sources(겹친 문항 수, 근거 출처별). 목록은 겹침 큰 순서로 limit개.
    """
    out, ids = {}, []
    for (bench, item_id), (text, fk, cidx, must) in per_item.items():
        r = out.setdefault(bench, {"items": 0, "checkable": 0, "any_match": 0, "flagged": 0,
                                   "contaminated": 0, "unverifiable": 0, "examples": [], "question_only": [],
                                   "partial": [], "sources": {}})
        r["items"] += 1
        fk = [ks for ks in fk if ks]
        if not fk:
            continue
        r["checkable"] += 1
        overlap, hits = max(((sum(g in found for g in ks) / len(ks), [g for g in ks if g in found])
                             for ks in fk), key=lambda x: x[0])
        if not hits:
            continue
        r["any_match"] += 1
        for s in sorted({found[g][0] for g in hits}):
            r["sources"][s] = r["sources"].get(s, 0) + 1
        src, row = found[hits[0]]
        entry = {"id": item_id, "overlap": round(overlap, 3), "text": text[:160],
                 "evidence": f"{src}#{row}", "match": hits[0]}
        if overlap < threshold:
            r["partial"].append(entry)
            continue
        r["flagged"] += 1
        # 정답에만 있는 단어가 겹친 키에 하나도 없으면 오답 쪽 글이다 (COPA)
        ok = not must or any(w in g for g in hits for w in must)
        if cidx is not None:
            ans, others, _ = index["choices"][cidx]
            if not ans and len(others) < 2:
                r["unverifiable"] += 1
                entry["unverifiable"] = True
            v = verified.get(cidx)
            # 정답이 이어 나오거나, 다른 보기 2개 이상이 (3개까지) 전부 이어 나오면 같은 문항이다
            ok = ok and v is not None and (v[2] or len(others) >= 2 and v[3] >= min(3, len(others)))
            if v is not None:
                entry.update(evidence=f"{v[0]}#{v[1]}", answer_follows=v[2], options_follow=v[3],
                             occurrence_overlap=v[4])
        if not ok:
            r["question_only"].append(entry)
            continue
        r["contaminated"] += 1
        if bench not in EXPOSURE_ONLY:
            ids.append(item_id)
        if len(r["examples"]) < examples:
            r["examples"].append(entry)
    for r in out.values():
        for k in ("question_only", "partial"):
            r[k] = sorted(r[k], key=lambda e: -e["overlap"])[:limit]
        r["sources"] = dict(sorted(r["sources"].items(), key=lambda kv: -kv[1]))
    return out, sorted(ids)


def save_found(path, digest, found, verified, counts):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"index": digest, "train_rows": counts, "found": found, "verified": verified},
                  f, ensure_ascii=False)


def load_found(paths, digest, found, verified, counts):
    """저장해 둔 대조 결과들을 found · verified · counts에 합친다 (같은 색인·설정이어야 한다)."""
    for path in paths:
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
        if saved["index"] != digest:
            sys.exit(f"{path}: 다른 색인으로 만든 결과입니다 ({saved['index']} ≠ {digest}) — 같은 "
                     "--evals · --threshold, 같은 버전의 이 도구로 다시 훑으세요")
        for src, n in saved["train_rows"].items():
            counts[src] = counts.get(src, 0) + n
        for g, ev in saved["found"].items():
            found.setdefault(g, tuple(ev))
        for c, v in saved["verified"].items():  # JSON이라 키는 문자열, 값은 목록으로 돌아온다
            verified[int(c)] = _better(verified.get(int(c)), tuple(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", nargs="+",
                    default=["kmmlu", "haerae", "copa", "boolq", "hellaswag", "heldout", "math"])
    ap.add_argument("--train", nargs="*", default=None,
                    help="koalpaca · kullm · textbooks(교과서 17개 구성) · wiki(1.4GB) · namuwiki(9.7GB) "
                         "· web(사전학습 웹 106GB) · web:A-B(웹 A~B번 파일). 기본 koalpaca kullm, "
                         "--load-found만 주면 새로 훑지 않는다")
    ap.add_argument("--train-jsonl", nargs="*", default=[])
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=None, help="출처별 행 수 제한 (빠른 확인용)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--save-found", default=None, help="대조 결과(겹친 키와 근거)를 저장 — 나눠 훑기용")
    ap.add_argument("--load-found", nargs="*", default=[], help="저장해 둔 대조 결과를 합친다")
    ap.add_argument("--out", default=None, help="결과 JSON 경로")
    ap.add_argument("--out-ids", default=None, help="오염 문항 id 목록 JSON (--exclude-ids로 넘긴다)")
    args = ap.parse_args()
    if args.train is None:
        args.train = [] if args.load_found else ["koalpaca", "kullm"]

    t0 = time.time()
    per_item, index = build_index(iter_evals(args.evals))
    digest = index_digest(index, args.threshold)
    keys = index["keys"]
    print(f"평가 문항 {len(per_item):,}개 (선다형 {len(index['choices']):,}), "
          f"키 {sum(len(k) for k in keys.values()):,}개 색인 "
          f"(길이별 {dict(sorted((n, len(k)) for n, k in keys.items()))}, 지문 {digest}, "
          f"{time.time() - t0:.0f}s)", flush=True)
    found, verified, counts = {}, {}, {}
    if args.train or args.train_jsonl:
        found, verified, counts = scan(iter_train(args.train, args.train_jsonl, args.limit), index,
                                       args.workers, args.threshold)
    if args.save_found:
        save_found(args.save_found, digest, found, verified, counts)
    load_found(args.load_found, digest, found, verified, counts)
    res, ids = report(per_item, index, found, verified, args.threshold)
    print(f"학습 데이터 {sum(counts.values()):,}행 ({time.time() - t0:.0f}s)")
    for src, n in counts.items():
        print(f"  {src}: {n:,}행")
    print(f"\n{'평가 세트':<14} {'문항':>7} {'검사 가능':>9} {'질문 겹침':>9} {'오염':>7} {'하나라도 겹침':>12}"
          f"   (겹침 기준 {args.threshold})")
    for bench, r in res.items():
        print(f"{bench:<14} {r['items']:>7,} {r['checkable']:>9,} {r['flagged']:>9,} {r['contaminated']:>7,} "
              f"{r['any_match']:>12,}" + ("  (노출만 — 오염 id에 넣지 않음)" if bench in EXPOSURE_ONLY else "")
              + (f"  (확인 불가 {r['unverifiable']})" if r["unverifiable"] else ""))
        for ex in r["examples"][:3]:
            print(f"    - {ex['id']} 겹침 {ex['overlap']:.0%} ← {ex['evidence']}: {ex['text'][:70]}")
        if r["sources"]:
            print(f"    근거 출처: {r['sources']}")
    summary = {"method": VERSION, "chars": CHARS, "min_chars": MIN_CHARS, "window": WINDOW, "run_gap": RUN_GAP,
               "threshold": args.threshold, "index": digest,
               "train_rows": counts, "evals": res, "contaminated_total": len(ids),
               "seconds": round(time.time() - t0)}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
        print(f"\n저장: {args.out}")
    if args.out_ids:
        with open(args.out_ids, "w", encoding="utf-8") as f:
            json.dump(ids, f, ensure_ascii=False, indent=0)
        print(f"오염 문항 id {len(ids)}개: {args.out_ids}")


if __name__ == "__main__":
    main()
