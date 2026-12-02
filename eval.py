"""평가: held-out perplexity + KOBEST few-shot.

perplexity: val shard에서 exp(평균 next-token loss). 낮을수록 좋다.

KOBEST(BoolQ·COPA·HellaSwag): 베이스 모델은 지시를 못 따르므로 log-likelihood
스코어링을 쓴다 — 문제를 텍스트로 만들고 각 선택지를 이어붙여 점수를 매긴다.
점수는 비조건부 정규화를 거친다(normalized_score 참고): 로그확률 합만 쓰면 짧거나
흔한 선택지가 문맥과 무관하게 이긴다. 예측 분포도 함께 반환해 쏠림을 감지한다.

2026-11 수정: 선택지 첫 토큰이 채점에서 빠지던 버그를 고쳤다 (choice_span 참고).
그 전에 잰 KOBEST 수치(logs/의 final_eval.json, sft_eval.json, milestones)는 전부
이 버그의 영향을 받았다.

사용 예:
  python eval.py --ckpt checkpoints/base_1b/latest.pt --ppl
  python eval.py --ckpt checkpoints/base_1b/latest.pt --kobest copa --shots 5
"""

import argparse
import json
import math

import torch
import torch.nn.functional as F

from data.dataloader import ShardedDataLoader
from evals.stats import wilson_ci
from sample import load_model, pick_device


@torch.no_grad()
def perplexity(model, loader, iters, device_type, loss_chunk=8192):
    """val shard에서 exp(평균 loss). 청크 CE를 써서 64K vocab logits를 통째로 만들지 않는다.
    모델을 fp32로 읽어도 이 계산은 학습 때와 같은 bf16 autocast다 (RESULTS의 기록값과 같은 조건)."""
    losses = []
    for _ in range(iters):
        x, y = loader.next_batch()
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            _, loss = model(x, y, loss_chunk=loss_chunk)
        losses.append(loss.item())
    mean = sum(losses) / len(losses)
    return torch.exp(torch.tensor(mean)).item(), mean


def token_byte_lengths(tok, vocab_size: int, device) -> torch.Tensor:
    """토큰 id → UTF-8 바이트 수. special token은 0 (텍스트가 아니라서 BPB에서 뺀다)."""
    lens = torch.zeros(vocab_size, dtype=torch.long)
    for i, b in tok.vocab.items():
        if i < vocab_size:
            lens[i] = len(b)
    return lens.to(device)


@torch.no_grad()
def bits_per_byte(model, loader, iters, device_type, tok, chunk=8192):
    """val shard의 bits-per-byte = 전체 손실(비트) / 원문 바이트 수.

    perplexity는 '토큰당' 지표라 토크나이저가 다르면 비교할 수 없다. 64K vocab은 토큰
    하나에 한국어 2~3글자를 담으므로 32K vocab 모델보다 perplexity가 높게 나오는 게
    정상이다. 바이트당으로 바꾸면 어휘 크기·분할 방식과 무관해져 다른 모델과 나란히 놓을
    수 있다. special token(<|eos|> 등)은 바이트가 없으므로 분자·분모에서 모두 뺀다.
    """
    nbytes = token_byte_lengths(tok, model.cfg.vocab_size, next(model.parameters()).device)
    total_nats, total_bytes = 0.0, 0
    for _ in range(iters):
        x, y = loader.next_batch()
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            h = model.hidden_states(x)
        h, y = h.reshape(-1, h.size(-1)), y.reshape(-1)
        for i in range(0, h.size(0), chunk):  # 64K vocab logits를 한 번에 만들지 않는다
            logits = model.lm_head(h[i:i + chunk]).float()
            nll = F.cross_entropy(logits, y[i:i + chunk], reduction="none")
            b = nbytes[y[i:i + chunk]]
            total_nats += float((nll * (b > 0)).sum())
            total_bytes += int(b.sum())
    return total_nats / (math.log(2) * max(1, total_bytes))


def choice_span(tok, context: str, choice: str) -> tuple[list[int], int]:
    """context + choice를 통째로 토큰화하고, choice를 덮는 첫 토큰의 위치를 찾는다.

    **context와 choice를 따로 토큰화해서 길이로 경계를 잡으면 틀린다.** 문맥이 공백으로
    끝나면(\"답: \", \"그래서 \") pretokenizer가 그 공백을 선택지 첫 단어에 붙이기 때문이다:

        encode("답: ")    → [..., ":", " "]
        encode("답: 예")  → [..., ":", " 예"]      ← 공백이 '예'에 붙었다

    예전 구현은 len(encode(context))를 경계로 써서 **선택지 첫 토큰을 항상 빠뜨렸다.**
    BoolQ의 '예'는 한 토큰이라 채점할 토큰이 0개(점수가 늘 0)였고, '아니오'는 '오'
    하나만 채점됐다. '정규화 전 150문항 전부 예', '정규화 후 98% 아니오'라는 기록된
    증상이 둘 다 이것으로 설명된다 — BoolQ는 모델을 측정한 적이 없었다.

    여기서는 전체 토큰의 바이트 오프셋을 누적해, 문맥 안에 완전히 들어가는 토큰까지를
    문맥으로, choice에 한 바이트라도 걸치는 토큰부터를 채점 대상으로 삼는다.
    """
    ids = tok.encode(context + choice)
    ctx_bytes = len(context.encode("utf-8"))
    end, start = 0, 0
    for i, t in enumerate(ids):
        end += len(tok.vocab[t])
        if end <= ctx_bytes:
            start = i + 1
        else:
            break
    if start == 0:
        raise ValueError("문맥이 비어 있으면 첫 토큰의 조건부 확률을 정의할 수 없다")
    return ids, start


def fit_span(ids, start, max_len):
    """모델 문맥(max_len)에 맞게 **앞에서** 자른다 (few-shot 예시·긴 지문부터 잘려 나간다).

    예전엔 길이를 확인하지 않아, 5-shot 독해처럼 긴 프롬프트는 RoPE 테이블 밖으로 나가
    알 수 없는 shape 오류로 죽었다. lm-eval-harness도 같은 방식으로 왼쪽을 자른다.
    """
    over = len(ids) - 1 - max_len
    if over <= 0:
        return ids, start, False
    if start - over < 1:
        raise ValueError(f"선택지만 {len(ids) - start}토큰이라 문맥 {max_len}에 들어가지 않는다")
    return ids[over:], start - over, True


@torch.no_grad()
def score_continuations(model, tok, pairs: list[tuple[str, str]], device, stats=None) -> list[float]:
    """(context, choice) 쌍들의 log P(choice | context)를 한 번의 forward로 계산한다.

    오른쪽 패딩으로 묶고, lm_head는 채점에 필요한 위치에만 적용한다 —
    64K vocab의 전 위치 logits(문항당 수백 MB)를 만들 필요가 없다.
    stats가 있으면 문맥을 잘라낸 시퀀스 수를 stats["truncated"]에 더한다.
    """
    spans = []
    for c, ch in pairs:
        ids, start, cut = fit_span(*choice_span(tok, c, ch), model.cfg.max_seq_len)
        spans.append((ids, start))
        if stats is not None:
            stats["truncated"] = stats.get("truncated", 0) + int(cut)
    L = max(len(ids) for ids, _ in spans) - 1
    x = torch.zeros(len(spans), L, dtype=torch.long)
    rows, pos, tgt = [], [], []
    for b, (ids, start) in enumerate(spans):
        x[b, : len(ids) - 1] = torch.tensor(ids[:-1])
        for t in range(start, len(ids)):  # 위치 t-1의 출력이 토큰 t를 예측한다
            rows.append(b)
            pos.append(t - 1)
            tgt.append(ids[t])
    h = model.hidden_states(x.to(device))
    sel = h[torch.tensor(rows, device=device), torch.tensor(pos, device=device)]
    logp = F.log_softmax(model.lm_head(sel).float(), dim=-1)
    tok_lp = logp.gather(1, torch.tensor(tgt, device=device)[:, None])[:, 0]
    out = torch.zeros(len(spans), dtype=torch.float32, device=device)
    out.index_add_(0, torch.tensor(rows, device=device), tok_lp)
    return out.tolist()


def choice_logprob(model, tok, context: str, choice: str, device) -> tuple[float, int]:
    """context 뒤에 choice가 이어질 로그확률 합과 채점된 토큰 수."""
    ids, start = choice_span(tok, context, choice)
    return score_continuations(model, tok, [(context, choice)], device)[0], len(ids) - start


UNCOND_CONTEXT = "답: "


def normalized_score(model, tok, context: str, choice: str, device) -> float:
    """GPT-3 논문 방식의 비조건부 정규화 점수.

    로그확률 합만 쓰면 '원래 흔한 표현'이 문맥과 무관하게 이긴다. 그래서 문맥 없이
    계산한 로그확률을 뺀다:
        score = log P(choice | context) - log P(choice | 중립 문맥)
    이러면 '문맥이 이 선택지의 확률을 얼마나 끌어올렸는가'만 남는다.
    선택지 길이가 다를 때 생기는 편향도 함께 상쇄된다.
    """
    cond, uncond = score_continuations(
        model, tok, [(context, choice), (UNCOND_CONTEXT, choice)], device)
    return cond - uncond


def format_copa(row):
    conn = "왜냐하면" if row["question"] == "원인" else "그래서"
    ctx = f"{row['premise']} {conn} "
    return ctx, [row["alternative_1"], row["alternative_2"]], row["label"]


def format_boolq(row):
    ctx = f"{row['paragraph']}\n질문: {row['question']}\n답: "
    return ctx, ["아니오", "예"], row["label"]


def format_hellaswag(row):
    return row["context"] + " ", [row[f"ending_{i}"] for i in range(1, 5)], row["label"]


def format_wic(row):
    """WiC: 두 문장에서 [대괄호]로 표시한 낱말이 같은 뜻으로 쓰였나 (label 1 = 같다)."""
    ctx = (f"문장1: {row['context_1']}\n문장2: {row['context_2']}\n"
           f"질문: 두 문장에서 '{row['word']}'의 뜻이 같은가?\n답: ")
    return ctx, ["아니오", "예"], row["label"]


def format_sentineg(row):
    """SentiNeg: 부정 표현이 섞인 짧은 리뷰의 긍부정 (label 1 = 긍정)."""
    return f"문장: {row['sentence']}\n질문: 이 문장은 긍정인가 부정인가?\n답: ", ["부정", "긍정"], row["label"]


# KoBEST 다섯 과제 (KoBEST 논문·polyglot-ko 모델 카드가 보고하는 전부). 예전엔 앞의 셋만 있어 공개 모델의
# 발표 수치와 나란히 놓을 수 없었다
FORMATTERS = {"copa": format_copa, "boolq": format_boolq, "hellaswag": format_hellaswag,
              "wic": format_wic, "sentineg": format_sentineg}
KOBEST_CHANCE = {"copa": 0.5, "boolq": 0.5, "hellaswag": 0.25, "wic": 0.5, "sentineg": 0.5}


def macro_f1(gold, pred):
    """클래스(정답 보기 번호)별 F1의 평균 — KoBEST가 보고하는 지표. 정확도와 달리 한쪽으로 쏠린 예측이
    드러난다: 반반인 과제에서 전부 '예'라고 하면 정확도는 50%지만 macro-F1은 0.33이다."""
    classes = sorted(set(gold) | set(pred))
    if not classes:
        return 0.0
    f1 = []
    for c in classes:
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        fp = sum(g != c and p == c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        f1.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return sum(f1) / len(f1)


def evaluate_choices(model, tok, fmt, train_rows, test_rows, shots, device, skip=None):
    """다지선다 채점. 세 가지 점수를 한 번에 낸다.

    skip: 본 점수에서 뺄 test 행 번호 집합 (오염 문항 — evals/contamination.py). 뺀 문항도
          따로 채점해 excluded_acc로 돌려준다 — 체크포인트로 excluded_acc와 본 점수를 비교하면
          학습 중에 본 문항을 기억해서 얻은 이득(기억 효과)이 나온다.

    acc        log P(choice | context) 합이 가장 큰 선택지 (원시 점수)
    acc_len    위 값을 선택지 UTF-8 바이트 수로 나눈 것 (lm-eval-harness의 acc_bytes. 글자 수로 나누는
               acc_norm과는 다르다 — 한글은 3바이트라 숫자·영문 보기와 섞이면 순위가 달라질 수 있다)
    acc_calib  비조건부 정규화 (normalized_score) — 이 저장소의 기본 지표

    예측 분포도 지표별로 센다. 한쪽으로 쏠리면 정확도는 라벨 분포일 뿐이다.

    items: 지표별 문항 정오 문자열 — test 행 순서대로 '1' 맞힘 · '0' 틀림 · 'x' 오염 제외 ·
    '-' 채점 불가. 두 모델을 같은 문항으로 짝 비교(evals/stats.py, compare_evals.py)하는 데 쓴다.
    """
    prefix = ""
    for i in range(shots):  # few-shot 예시는 train 앞쪽에서 고정 (재현성)
        ctx, choices, label = fmt(train_rows[i])
        prefix += ctx + choices[label] + "\n\n"

    stats = {"truncated": 0}
    uncond_cache: dict[str, float] = {}  # BoolQ의 '예/아니오'처럼 반복되는 선택지는 한 번만
    names = ("acc", "acc_len", "acc_calib")
    correct = dict.fromkeys(names, 0)
    preds = {n: {} for n in names}
    total = excluded = degenerate = 0
    ex_correct = dict.fromkeys(names, 0)
    items = {n: [] for n in names}
    gold, chosen = [], {n: [] for n in names}  # macro-F1용 (오염 제외·채점 불가 문항은 빼고)
    for i, row in enumerate(test_rows):
        held_out = bool(skip) and i in skip
        ctx, choices, label = fmt(row)
        if len(set(choices)) == 1:  # 보기가 전부 같은 문항(KMMLU의 '보기없음'·'복원중' 등) — 채점 불가
            degenerate += 1
            for n in names:
                items[n].append("-")
            continue
        cond = score_continuations(model, tok, [(prefix + ctx, c) for c in choices], device, stats)
        todo = [c for c in dict.fromkeys(choices) if c not in uncond_cache]
        if todo:
            for c, s in zip(todo, score_continuations(
                    model, tok, [(UNCOND_CONTEXT, c) for c in todo], device, stats)):
                uncond_cache[c] = s
        scores = {
            "acc": cond,
            "acc_len": [s / max(1, len(c.encode("utf-8"))) for s, c in zip(cond, choices)],
            "acc_calib": [s - uncond_cache[c] for s, c in zip(cond, choices)],
        }
        for n in names:
            p = max(range(len(choices)), key=scores[n].__getitem__)
            # 같은 보기가 두 번 나오면 점수도 같아 앞쪽이 뽑힌다 — 정답이 뒤쪽 사본이어도 맞힌 것으로
            # (예전엔 이런 KMMLU 문항 7개는 모델이 아무리 좋아도 틀렸다)
            hit = int(choices[p] == choices[label])
            items[n].append("x" if held_out else str(hit))
            if held_out:
                ex_correct[n] += hit
                continue
            preds[n][p] = preds[n].get(p, 0) + 1
            chosen[n].append(label if hit else p)  # 같은 보기가 두 번이면 뒤쪽 사본을 골라도 정답
            correct[n] += hit
        if not held_out:
            gold.append(label)
        excluded += held_out
        total += not held_out
    return {"n": total, **{n: correct[n] / max(1, total) for n in names},
            "ci95": {n: wilson_ci(correct[n], total) for n in names},
            "f1": {n: macro_f1(gold, chosen[n]) for n in names},
            "preds": {n: dict(sorted(v.items())) for n, v in preds.items()},
            "truncated": stats["truncated"], "excluded": excluded, "degenerate": degenerate,
            "items": {n: "".join(v) for n, v in items.items()},
            "excluded_acc": {n: ex_correct[n] / excluded for n in names} if excluded else None}


# ---------------- KMMLU · HAE-RAE ----------------
#
# 형식 두 가지:
#   cloze  "질문\n답: {선택지 내용}"의 로그확률을 비교 (기본). 작은 모델은 보기 목록을 읽고
#          문자로 답하는 형식을 거의 못 해서(무작위 수준), 내용을 직접 채점해야 신호가 남는다.
#   mc     보기를 A~D로 나열하고 "정답: {문자}"를 비교. KMMLU 논문·리더보드와 같은 형식이라
#          다른 모델과 비교할 때 쓴다. 문자 선택지는 문항마다 같아 비조건부 점수가 캐시된다.

LETTERS = "ABCDE"


def _mc_context(question, options):
    lines = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    return f"{question}\n{lines}\n정답: "


def make_kmmlu_formatter(fmt="cloze"):
    """KMMLU 행: question, A, B, C, D, answer(1~4)."""
    def f(row):
        options = [row[k] for k in "ABCD"]
        label = int(row["answer"]) - 1
        if not 0 <= label < 4:
            raise ValueError(f"KMMLU answer 범위 밖: {row['answer']}")
        if fmt == "mc":
            return _mc_context(row["question"], options), list(LETTERS[:4]), label
        return f"{row['question']}\n답: ", options, label
    return f


def _valid_option(v):
    return isinstance(v, str) and v.strip() not in ("", "None", "nan")


def make_haerae_formatter(fmt="cloze"):
    """HAE-RAE Bench 1.0 행: question, a~e(일부 범주는 e가 비어 4지선다), answer('a'~'e')."""
    def f(row):
        keys = [k for k in "abcde" if _valid_option(row.get(k))]
        ans = str(row["answer"]).strip().lower()
        if ans not in keys:
            raise ValueError(f"HAE-RAE 정답 {row['answer']!r}가 보기 {keys}에 없다")
        options, label = [row[k] for k in keys], keys.index(ans)
        if fmt == "mc":
            return _mc_context(row["question"], options), list(LETTERS[: len(options)]), label
        return f"{row['question']}\n답: ", options, label
    return f


def _aggregate(per):
    """설정(과목·범주)별 결과 → micro(문항 가중)·macro(설정 평균) 합계."""
    names = ("acc", "acc_len", "acc_calib")
    n = sum(r["n"] for r in per.values())
    ex = sum(r.get("excluded", 0) for r in per.values())
    out = {"n": n, "truncated": sum(r["truncated"] for r in per.values()), "excluded": ex,
           "degenerate": sum(r.get("degenerate", 0) for r in per.values()),
           "excluded_acc": {k: sum(r["excluded_acc"][k] * r["excluded"] for r in per.values()
                                   if r.get("excluded")) / ex for k in names} if ex else None}
    for k in names:
        out[k] = sum(r[k] * r["n"] for r in per.values()) / max(1, n)
    out["ci95"] = {k: wilson_ci(round(out[k] * n), n) for k in names}
    for k in names:
        out[f"macro_{k}"] = sum(r[k] for r in per.values()) / max(1, len(per))
    out["by_config"] = {c: {**{k: r[k] for k in ("n", *names, "truncated")},
                           "excluded": r.get("excluded", 0),
                           **({"items": r["items"]} if "items" in r else {})} for c, r in per.items()}
    # 지표별 예측 분포 합계 — mc 형식에서 "늘 A" 같은 문자 쏠림을 잡으려면 꼭 있어야 한다
    out["preds"] = {k: {} for k in names}
    for r in per.values():
        for k in names:
            for choice, cnt in r["preds"][k].items():
                out["preds"][k][choice] = out["preds"][k].get(choice, 0) + cnt
    out["preds"] = {k: dict(sorted(v.items())) for k, v in out["preds"].items()}
    return out


def _skip(exclude, prefix, offset=0):
    """'kmmlu/Biology/12' 같은 id 집합 → 이 설정의 test 행 번호 집합 (offset만큼 당겨서)."""
    if not exclude:
        return None
    out = set()
    for e in exclude:
        if e.startswith(prefix):
            tail = e[len(prefix):]
            if tail.isdigit() and int(tail) >= offset:
                out.add(int(tail) - offset)
    return out


def kmmlu_details(model, tok, shots, device, limit=None, fmt="cloze", subjects=None, exclude=None):
    """과목마다 dev 앞쪽 shots개를 few-shot으로, test를 채점한다 (KMMLU 표준 구성)."""
    from datasets import get_dataset_config_names, load_dataset

    subjects = subjects or get_dataset_config_names("HAERAE-HUB/KMMLU")
    f = make_kmmlu_formatter(fmt)
    per, used = {}, []
    for sub in subjects:
        ds = load_dataset("HAERAE-HUB/KMMLU", sub)
        test = ds["test"] if limit is None else ds["test"].select(range(min(limit, len(ds["test"]))))
        k = min(shots, len(ds["dev"]))  # dev는 과목마다 5문항뿐 — 더 달라고 해도 5-shot이다
        used.append(k)
        per[sub] = evaluate_choices(model, tok, f, ds["dev"], test, k, device,
                                    _skip(exclude, f"kmmlu/{sub}/"))
    return {"format": fmt, "shots": min(used, default=shots), **_aggregate(per)}


def haerae_details(model, tok, shots, device, limit=None, fmt="cloze", categories=None, exclude=None):
    """HAE-RAE Bench는 test만 있다. few-shot 예시는 각 범주 test 앞쪽 shots개를 쓰고
    채점에서는 뺀다 (같은 문항으로 예시와 채점을 겹치지 않게)."""
    from datasets import get_dataset_config_names, load_dataset

    categories = categories or get_dataset_config_names("HAERAE-HUB/HAE_RAE_BENCH_1.0")
    f = make_haerae_formatter(fmt)
    per = {}
    for cat in categories:
        rows = load_dataset("HAERAE-HUB/HAE_RAE_BENCH_1.0", cat, split="test")
        shot_rows = rows.select(range(min(shots, len(rows))))
        rest = rows.select(range(len(shot_rows), len(rows)))
        if limit is not None:
            rest = rest.select(range(min(limit, len(rest))))
        # id의 행 번호는 test 전체 기준이라 few-shot으로 뺀 앞부분만큼 당긴다
        per[cat] = evaluate_choices(model, tok, f, shot_rows, rest, len(shot_rows), device,
                                    _skip(exclude, f"haerae/{cat}/", len(shot_rows)))
    return {"format": fmt, "shots": shots, **_aggregate(per)}


BENCHMARKS = ("copa", "boolq", "hellaswag", "wic", "sentineg", "kmmlu", "haerae")


def benchmark_details(model, tok, name, shots, device, limit=None, fmt="cloze", exclude=None):
    """이름 하나로 어떤 벤치마크든 같은 형태의 결과 dict를 돌려준다.
    exclude: 채점에서 뺄 문항 id 집합 (evals/contamination.py --out-ids)."""
    if name == "kmmlu":
        return kmmlu_details(model, tok, shots, device, limit, fmt, exclude=exclude)
    if name == "haerae":
        return haerae_details(model, tok, shots, device, limit, fmt, exclude=exclude)
    return kobest_details(model, tok, name, shots, device, limit, exclude)


def run_benchmarks(model, tok, names, device, kobest_shots=2, shots=5, fmt="cloze", limit=None,
                   exclude=None):
    """여러 벤치마크를 돌려 (kobest 결과, 그 밖의 결과)를 돌려주고 한 줄씩 출력한다.

    KOBEST는 예전 평가와 비교할 수 있게 기존 2-shot을 그대로 쓰고, KMMLU·HAE-RAE는
    표준인 5-shot을 쓴다. 결과 JSON에서 KOBEST는 예전처럼 "kobest" 키에 들어간다.
    """
    kob, other = {}, {}
    for name in names:
        r = benchmark_details(model, tok, name, kobest_shots if name in FORMATTERS else shots,
                              device, limit, fmt, exclude)
        (kob if name in FORMATTERS else other)[name] = r
        line = (f"  {name:<10} calib {r['acc_calib']*100:5.1f}% | raw {r['acc']*100:5.1f}% "
                f"| len {r['acc_len']*100:5.1f}% (n={r['n']}")
        if name in FORMATTERS:
            line += f") macro-F1 {r['f1']['acc_calib']:.3f} | 예측분포 {r['preds']['acc_calib']}"
        else:
            line += f", {r['format']} {r['shots']}-shot) 과목 평균 calib {r['macro_acc_calib']*100:5.1f}%"
        if r["truncated"]:
            line += f" | 문맥 잘림 {r['truncated']}"
        if r.get("excluded"):
            line += (f" | 오염 제외 {r['excluded']} (그 문항만 calib "
                     f"{r['excluded_acc']['acc_calib']*100:.1f}%)")
        print(line, flush=True)
    return kob, other


def load_exclude(path):
    """evals/contamination.py --out-ids가 쓴 JSON 목록 → 집합 (없으면 None)."""
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        return set(json.load(f))


def load_kobest(task, limit=None):
    from datasets import load_dataset

    ds = load_dataset("skt/kobest_v1", task)
    test = ds["test"] if limit is None else ds["test"].select(range(min(limit, len(ds["test"]))))
    return ds["train"], test


def kobest_details(model, tok, task, shots, device, limit=None, exclude=None) -> dict:
    train, test = load_kobest(task, limit)
    return evaluate_choices(model, tok, FORMATTERS[task], train, test, shots, device,
                            _skip(exclude, f"kobest/{task}/"))


def eval_kobest(model, tok, task, shots, device, limit=None):
    """(정확도, 문항 수, 예측 분포) — 기존 호출부 호환용. 정확도는 acc_calib."""
    r = kobest_details(model, tok, task, shots, device, limit)
    return r["acc_calib"], r["n"], r["preds"]["acc_calib"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    ap.add_argument("--ppl", action="store_true")
    ap.add_argument("--shard-dir", default="data/shards_26b")
    ap.add_argument("--kobest", choices=list(FORMATTERS), default=None)
    ap.add_argument("--bench", choices=BENCHMARKS, default=None,
                    help="kobest 과제 또는 kmmlu(45과목)·haerae(6범주)")
    ap.add_argument("--format", choices=["cloze", "mc"], default="cloze",
                    help="kmmlu·haerae 채점 형식 (mc = 리더보드와 같은 보기·문자 형식)")
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--exclude-ids", default=None,
                    help="오염 문항 id 목록 JSON (evals/contamination.py --out-ids) — 빼고 채점")
    args = ap.parse_args()
    if args.kobest and args.bench and args.kobest != args.bench:
        ap.error("--kobest와 --bench는 하나만 (--bench가 KOBEST 과제도 받는다)")

    device = pick_device()
    device_type = "cuda" if device == "cuda" else "cpu" if device == "cpu" else "mps"
    model, tok = load_model(args.ckpt, args.tokenizer, device, torch.float32)  # 채점은 fp32로
    exclude = load_exclude(args.exclude_ids)

    if args.ppl:
        loader = ShardedDataLoader(args.shard_dir, "val", 8, model.cfg.max_seq_len,
                                   seed=123, device=device)
        ppl, loss = perplexity(model, loader, 20, device_type)
        print(f"val perplexity: {ppl:.2f} (loss {loss:.4f})")
        loader.reset()  # 같은 배치로
        print(f"val bits-per-byte: {bits_per_byte(model, loader, 20, device_type, tok):.4f} "
              "(토크나이저와 무관 — 다른 모델과 비교 가능)")

    if args.bench in ("kmmlu", "haerae"):
        r = benchmark_details(model, tok, args.bench, args.shots, device, args.limit, args.format,
                              exclude)
        print(f"{args.bench} ({args.format}, {args.shots}-shot, n={r['n']}, 잘린 문맥 {r['truncated']}, "
              f"오염 제외 {r['excluded']}): "
              f"calib {r['acc_calib']*100:.1f}% | raw {r['acc']*100:.1f}% | len {r['acc_len']*100:.1f}% "
              f"(과목 평균 calib {r['macro_acc_calib']*100:.1f}%)")
        for c, v in r["by_config"].items():
            print(f"  {c:<40} n={v['n']:<5} calib {v['acc_calib']*100:5.1f}%")
    args.kobest = args.kobest or (args.bench if args.bench in FORMATTERS else None)
    if args.kobest:
        r = kobest_details(model, tok, args.kobest, args.shots, device, args.limit, exclude)
        chance = KOBEST_CHANCE[args.kobest]
        print(f"KOBEST {args.kobest} ({args.shots}-shot, n={r['n']}, 오염 제외 {r['excluded']}, "
              f"무작위 기준 {chance*100:.0f}%)")
        # 한쪽으로 쏠려 있으면 정확도가 라벨 분포를 반영할 뿐 성능이 아니다
        for name in ("acc_calib", "acc", "acc_len"):
            print(f"  {name:<9} {r[name]*100:5.1f}%  macro-F1 {r['f1'][name]:.3f}  예측 분포 {r['preds'][name]}")


if __name__ == "__main__":
    main()
