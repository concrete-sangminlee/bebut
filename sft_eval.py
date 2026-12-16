"""SFT 평가 — 베이스 / SFT 에폭0 / SFT 최종을 같은 조건으로 비교.

1) 대화 평가: evals/heldout_ko.json (SFT 데이터와 겹치지 않음을 evals/check_contamination.py로,
   사전학습까지 포함한 학습 데이터 전체는 evals/contamination.py로 확인 — 흔한 질문 하나(heldout/1)가
   웹에 그대로 있어 --exclude-ids를 주면 빼고 채점한다).
   greedy 생성 후 정답 키워드 포함 여부로 채점. '오염대조'는 학습 데이터에 거의 같은 문제가
   있는 것이라 채점에서 빼고 따로 보고한다 — 안 본 문제와의 차이가 기억 효과다.
   정상 종료율(<|im_end|>로 스스로 멈췄는가)과 반복률도 잰다.
2) KoBEST 다섯 과제 전체 문항 (사전학습 최종 평가와 같은 2-shot 형식) — SFT가 기존 능력을 깎았는지 본다.
   acc_calib(기본 지표)·acc·acc_len과 각각의 macro-F1을 기록한다.

결과는 기본으로 logs/sft_eval_v2.json · logs/sft_eval_answers_v2.md에 쓴다. logs/sft_eval.json은
README·RESULTS가 인용하는 기준값이라, 그걸 다시 만들 때만 --out으로 지정한다.

사용:
  python sft_eval.py                                   # 기본 세 모델 → logs/sft_eval_v2.json
  python sft_eval.py --models 최종=checkpoints/sft_1b/latest.pt --repetition-penalty 1.1 --out logs/sft_rep11.json
  python sft_eval.py --skip-kobest                     # 대화 평가만 (빠름)
  python sft_eval.py --benches copa boolq hellaswag wic sentineg kmmlu haerae   # 표준 벤치마크까지
  python sft_eval.py --questions evals/math_big_heldout_ko.json --skip-kobest --calc \
      --models 계산기=checkpoints/calc/sft_1b/latest.pt
  python sft_eval.py --rescore logs/sft_eval.json --exclude-ids evals/contaminated_ids.json --out logs/sft_eval.json
"""
import argparse
import json
import os
import re
import time
from collections import Counter

import torch

from calc import generate_with_calculator, strip_calls
from chat import encode_prompt
from eval import BENCHMARKS, load_exclude, run_benchmarks
from evals.stats import print_comparisons, wilson_ci
from sample import load_model, pick_device

DEFAULT_MODELS = ["베이스=checkpoints/base_1b/latest.pt",
                  "SFT 에폭0=checkpoints/sft_1b/epoch0.pt",
                  "SFT 최종=checkpoints/sft_1b/latest.pt"]


ANSWER_MARKER = re.compile(r"(?:정답|답)\s*(?:은|는|:|=)|따라서|그러므로|즉|결과(?:는|:)")
_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_Q_OPEN, _Q_CLOSE = "['‘\"“]", "['’\"”]"


def final_number(ans):
    """산술 답의 '최종' 숫자. '답은/정답:/따라서/즉/결과는' 뒤에 숫자가 있으면 마지막 표시 뒤의 첫 숫자,
    없으면 마지막 숫자 — 단 검산·확인 뒤, 끝의 괄호('(454 - 443)', '(2단계 풀이)'), 끝에 홀로 남은 번호('1.')는
    보지 않는다. 110.0은 110. 예전엔 그냥 마지막 숫자라 '정답은 11입니다 (454 - 443).'를 443으로 읽었다."""
    marks = list(ANSWER_MARKER.finditer(ans))
    if marks:
        m = re.search(_NUM, ans[marks[-1].end():])
        if m:
            return _norm_num(m.group())
    s = re.split(r"검산|확인해\s*보면|확인:", ans)[0].strip()
    s = re.sub(r"\([^()]*\)[\s.]*$", "", s).strip()
    s = re.sub(r"(?:^|\s)\d+\.\s*$", "", s)
    nums = re.findall(_NUM, s)
    return _norm_num(nums[-1]) if nums else None


def _norm_num(n):
    n = n.replace(",", "")
    return n.split(".")[0] if re.fullmatch(r"-?\d+\.0+", n) else n


def _key_pattern(k):
    """키 → (정규식, 플래그). 're:'로 시작하면 정규식 그대로. 숫자로 시작·끝나는 키는 숫자 경계('3개'가 '13개'에
    걸리지 않게), 영문 키는 단어 경계와 대소문자 무시('cat'이 'category'에 걸리지 않고 'CAT'은 맞게), 키의
    공백은 있어도 없어도 된다('8월 15일' = '8월15일')."""
    if k.startswith("re:"):
        return k[3:], 0
    pat = re.escape(k).replace(r"\ ", r"\s*")
    if k[:1].isdigit():
        pat = r"(?<!\d)" + pat
    if k[-1:].isdigit():
        pat += r"(?!\d)"
    if re.fullmatch(r"[A-Za-z][A-Za-z ]*", k):
        return r"(?<![A-Za-z])" + pat + r"(?![A-Za-z])", re.IGNORECASE
    return pat, 0


def strip_question_echo(ans, question):
    """질문에서 따옴표로 묶은 부분(보기 목록 등)을 답에서 지운다 — 질문을 따라 쓴 답이 그 안의 키워드로
    정답이 되지 않게. 보기 목록은 통째로 묶었든("'가지, 바나나, 사과'") 보기마다 묶었든("'가지', '바나나',
    '사과'") 목록째 지우고, 목록 밖에 홀로 쓴 답('가지입니다')은 남긴다."""
    for quoted in re.findall(_Q_OPEN + r"([^'’\"”]+)" + _Q_CLOSE, question):
        opts = [o.strip() for o in re.split(r"[,，]", quoted) if o.strip()]
        if len(opts) > 1:
            pat = r"\s*[,，]\s*".join(_Q_OPEN + "?" + re.escape(o) + _Q_CLOSE + "?" for o in opts)
            ans = re.sub(pat, " ", ans)
        else:
            ans = ans.replace(quoted, " ")
    return ans


def correct(ans, keys, match=None, question=None, ignore=(), reject=()):
    """정답 키워드가 답에 있으면 정답.

    match="last_number"면 최종 숫자(final_number)만 본다 — 산술 풀이(47 + 38 = 70 + 15 = 85)엔 중간 숫자가
    많아, 아무 데나 있으면 맞다고 치면 틀린 최종 답도 통과한다. question을 주면 질문을 따라 쓴 부분을 지우고
    본다(strip_question_echo). ignore: 보기 전에 답에서 지울 정규식(예: '두 가지'의 '가지'는 채소 이름이
    아니다). reject: 답에 있으면 오답인 정규식(예: 조선 건국자에 '왕건').
    """
    if match == "last_number":
        return final_number(ans) in keys
    if question:
        ans = strip_question_echo(ans, question)
    for pat in ignore:
        ans = re.sub(pat, " ", ans)
    if any(re.search(pat, ans) for pat in reject):
        return False
    for k in keys:
        pat, flags = _key_pattern(k)
        if re.search(pat, ans, flags):
            return True
    return False


def repetitive(ans):
    """반복 루프: 같은 20자 구간이 겹치지 않게 3번 이상, 또는 같은 문장(10자 이상)이 3번 이상.

    예전 규칙(8자 구간이 3번)은 한국어의 평범한 반복 — 주제어를 다시 쓰는 문장('니다. 펭귄은 '), 세 항목
    나열('세요: 운동 루'), '!!!!!!!!!!', 마크다운 표 — 을 루프로 셌다. 커밋된 답변에서 루프로 센 8개 중
    5개가 그랬다(진짜 루프는 '제주도, 제주도, …' 같은 것)."""
    s = re.sub(r"\s+", " ", ans)
    L = 20
    if any(s.count(s[i:i + L]) >= 3 for i in range(len(s) - L + 1)):
        return True
    sents = [x.strip() for x in re.split(r"(?<=[.!?。])\s|\n", ans) if len(x.strip()) >= 10]
    return any(c >= 3 for c in Counter(sents).values())


def chat_eval(model, tok, questions, max_new, repetition_penalty=1.0, excluded=(), calc=False):
    """excluded: 채점에서 뺄 문항 번호(evals/contamination.py가 학습 데이터에서 찾은 것). 빼되
    따로 정답률을 남긴다. 멈춤은 대화 CLI·서버와 같이 <|im_end|>와 <|eos|> 둘 다로 본다
    (예전엔 <|im_end|>만 봐서 <|eos|> 뒤까지 생성해 채점했다).
    calc면 계산기 도구(calc.py)를 켜고 생성한다 — 채점은 주석을 지운 답으로, 원문은 'raw'에 남긴다."""
    stops = [tok.special_tokens["<|im_end|>"], tok.special_tokens["<|eos|>"]]
    device = model.tok_emb.weight.device
    rows = []
    for q in questions:
        ids = encode_prompt(tok, [{"role": "user", "content": q["q"]}])
        extra = {}
        if calc:
            it = generate_with_calculator(model, tok, ids, max_new, stop_ids=stops, temperature=0.0,
                                          repetition_penalty=repetition_penalty)
            stopped = False
            while True:
                try:
                    tid, _ = next(it)
                    stopped |= tid in stops
                except StopIteration as e:
                    info = e.value
                    break
            raw = info["text"].strip()
            ans = strip_calls(raw).strip()
            extra = {"raw": raw, "calls": info["calls"]}
        else:
            out = model.generate(torch.tensor([ids], device=device), max_new, temperature=0.0,
                                 eos_id=stops, repetition_penalty=repetition_penalty)
            gen = out[0, len(ids):].tolist()
            cut = next((j for j, t in enumerate(gen) if t in stops), None)
            ans, stopped = tok.decode(gen[:cut]).strip(), cut is not None
        rows.append({"type": q["type"], "q": q["q"], "answer": ans, "stopped": stopped,
                     "repetitive": repetitive(ans), **extra})
    return rescore({"answers": rows}, questions, excluded)


def rescore(result, questions, excluded=()):
    """답변 목록을 지금의 채점 규칙(정답·반복 루프)으로 채점한다. 저장된 결과(logs/sft_eval.json)에도 쓴다 —
    모델 없이. 문항 파일이 답변과 다르면(문항을 더하거나 순서를 바꾼 파일, 다른 --questions) 멈춘다 — 예전엔
    자리로만 짝지어 다른 질문의 키로 채점한 그럴듯한 정답률을 냈다."""
    by_type, ex, rows = {}, [], result["answers"]
    if len(rows) != len(questions) or any(r.get("q", q["q"]) != q["q"] for q, r in zip(questions, rows)):
        raise ValueError(f"저장된 답변({len(rows)}개)과 문항 파일({len(questions)}개)의 질문이 다르다 — "
                         "답변을 만든 때의 문항 파일로 다시 채점할 것")
    for i, (q, row) in enumerate(zip(questions, rows)):
        ok = (correct(row["answer"], q["a"], q.get("match"), q["q"], q.get("ignore", ()), q.get("reject", ()))
              if q["a"] else None)
        row.update(correct=ok, excluded=i in excluded, repetitive=repetitive(row["answer"]))
        if ok is not None:
            (ex if i in excluded else by_type.setdefault(q["type"], [])).append(ok)
    acc = {t: round(100 * sum(v) / len(v), 1) for t, v in by_type.items()}
    held = [ok for t, v in by_type.items() if t != "오염대조" for ok in v]
    n = max(1, len(rows))
    return {"heldout_acc": round(100 * sum(held) / max(1, len(held)), 1), "by_type": acc,
            # 95% 신뢰구간(%) — 30문항이면 한두 문제 차이는 구간 안이다
            "heldout_ci95": [round(100 * v, 1) for v in wilson_ci(sum(held), len(held))],
            "n_scored": len(held), "excluded": len(ex),
            "excluded_acc": round(100 * sum(ex) / len(ex), 1) if ex else None,
            "stop_rate": round(100 * sum(r["stopped"] for r in rows) / n, 1),
            "repeat_rate": round(100 * sum(r["repetitive"] for r in rows) / n, 1), "answers": rows}


def excluded_items(exclude, questions_path):
    """오염 id 집합 → 이 문항 파일의 문항 번호 집합 (heldout_ko.json → heldout/i, math → math/i)."""
    if not exclude:
        return set()
    prefix = "math/" if "math" in os.path.basename(questions_path) else "heldout/"
    return {int(e[len(prefix):]) for e in exclude if e.startswith(prefix) and e[len(prefix):].isdigit()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="라벨=체크포인트 경로")
    ap.add_argument("--questions", default="evals/heldout_ko.json")
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    ap.add_argument("--max-new", type=int, default=150)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--shots", type=int, default=2)
    ap.add_argument("--calc", action="store_true",
                    help="계산기 도구를 켜고 대화 평가 (계산기 주석으로 학습한 모델 — calc.py)")
    ap.add_argument("--skip-kobest", action="store_true", help="벤치마크를 모두 건너뛴다")
    ap.add_argument("--benches", nargs="+", choices=BENCHMARKS,
                    default=["copa", "boolq", "hellaswag", "wic", "sentineg"], help="kmmlu·haerae도 넣을 수 있다")
    ap.add_argument("--bench-shots", type=int, default=5)
    ap.add_argument("--format", choices=["cloze", "mc"], default="cloze")
    ap.add_argument("--exclude-ids", default=None,
                    help="오염 문항 id 목록 JSON (evals/contamination.py --out-ids) — 대화 평가와 "
                         "벤치마크 모두 빼고 채점하고, 뺀 문항은 따로 정답률을 남긴다")
    ap.add_argument("--rescore", default=None,
                    help="모델 없이, 저장된 결과 JSON(logs/sft_eval.json)의 답변을 지금 규칙으로 다시 채점")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="auto")
    # 기본 출력은 _v2 — logs/sft_eval.json은 README·RESULTS가 인용하는 기준값이라 덮어쓰지 않는다
    # (예전엔 문서의 산술·반복 억제·DPO 평가 명령이 --out 없이 그 파일을 바꿔치웠다)
    ap.add_argument("--out", default="logs/sft_eval_v2.json")
    ap.add_argument("--answers-out", default="logs/sft_eval_answers_v2.md")
    args = ap.parse_args()

    device = pick_device(args.device)
    questions = json.load(open(args.questions, encoding="utf-8"))
    exclude = load_exclude(args.exclude_ids)
    if args.rescore:  # 모델 없이 저장된 답변만 다시 채점
        saved = json.load(open(args.rescore, encoding="utf-8"))
        for label, r in saved.items():
            r.update(rescore(r, questions, excluded_items(exclude, args.questions)))
            print(f"{label}: 대화 정답률 {r['heldout_acc']}% (95% 구간 {r['heldout_ci95']}, "
                  f"채점 {r['n_scored']}문항, 오염 제외 {r['excluded']}) | 유형별 {r['by_type']}")
        json.dump(saved, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"저장: {args.out}")
        print_comparisons(saved)
        return
    results, answers_md = {}, ["# SFT 평가 — 모델별 답변\n"]
    for spec in args.models:
        label, path = spec.split("=", 1)
        t0 = time.time()
        # 채점이 dtype에 흔들리지 않게 fp32로 잰다 (예전 평가와 같은 조건)
        model, tok = load_model(path, args.tokenizer, device, torch.float32)
        print(f"\n===== {label} ({path}) =====", flush=True)
        r = chat_eval(model, tok, questions, args.max_new, args.repetition_penalty,
                      excluded_items(exclude, args.questions), calc=args.calc)
        r["calc"] = args.calc
        r["repetition_penalty"] = args.repetition_penalty  # 같은 모델의 1.0 · 1.1 결과를 파일만 보고 구분한다
        print(f"  대화 정답률(비오염) {r['heldout_acc']}% | 유형별 {r['by_type']}", flush=True)
        print(f"  스스로 멈춤 {r['stop_rate']}% | 반복 루프 {r['repeat_rate']}%", flush=True)
        answers_md.append(f"\n## {label}\n")
        for row in r["answers"]:
            mark = "" if row["correct"] is None else ("O " if row["correct"] else "X ")
            answers_md.append(f"- **[{row['type']}] {row['q']}** {mark}\n"
                              f"  > {row['answer'][:300].replace(chr(10), ' ')}\n")

        r["kobest"], r["bench"] = {}, {}
        if not args.skip_kobest:
            r["kobest"], r["bench"] = run_benchmarks(model, tok, args.benches, device, args.shots,
                                                     args.bench_shots, args.format, args.limit, exclude)

        r["seconds"] = round(time.time() - t0)
        results[label] = r
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    # 먼저 저장한다 — 몇 시간 잰 결과를 출력 단계의 오류로 잃지 않게
    for path in (args.out, args.answers_out):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(results, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    open(args.answers_out, "w", encoding="utf-8").write("\n".join(answers_md))
    print(f"\n저장: {args.out}, {args.answers_out}", flush=True)
    print_comparisons(results)  # 모델 사이의 차이가 잡음보다 큰지 (같은 문항 짝 비교)


if __name__ == "__main__":
    main()
