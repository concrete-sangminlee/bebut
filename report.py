"""측정 결과(logs/*.json) → docs/RESULTS.md에 옮길 마크다운 표와 짝 비교.

remeasure.sh · experiments.sh가 남긴 파일 중 있는 것만 다룬다 — 손으로 숫자를 옮겨 적다 생기는 실수
(다른 열 · 다른 지표 · 구간 빠뜨림)를 없애려고. 벤치마크는 acc_calib(선택지 길이·사전확률 보정)와 95% 구간,
KoBEST는 macro-F1도 함께. 차이는 같은 문항끼리의 짝 비교(McNemar, 다중비교 보정)로 판정한다.

사용:
  python report.py                          # logs/ 아래 결과 → 화면
  python report.py --logs logs --out logs/report.md
  python report.py --old-contamination logs/contamination.json   # 오염 재검사를 예전 방식과 나란히
"""

import argparse
import json
import os

from evals.stats import adjust, compare_results, format_comparison

KOBEST = ["copa", "boolq", "hellaswag", "wic", "sentineg"]
BENCH = ["kmmlu", "haerae"]


def load(logs, name):
    path = os.path.join(logs, name)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def frac(x, ci=None):
    """0~1 비율 → '57.3% [52.1, 62.4]'."""
    if x is None:
        return "—"
    s = f"{x * 100:.1f}%"
    return s + (f" [{ci[0] * 100:.1f}, {ci[1] * 100:.1f}]" if ci else "")


def pct(x, ci=None):
    """이미 백분율인 값(sft_eval의 대화 점수) → 같은 형식."""
    if x is None:
        return "—"
    return f"{x:.1f}%" + (f" [{ci[0]:.1f}, {ci[1]:.1f}]" if ci else "")


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def bench_rows(docs, labels, metric="acc_calib"):
    """KoBEST · KMMLU · HAE-RAE 행 — 모델마다 '점수 [구간]', KoBEST는 F1 행을 따로."""
    rows = []
    for group, names in (("kobest", KOBEST), ("bench", BENCH)):
        for name in names:
            cells = [docs[m].get(group, {}).get(name) for m in labels]
            if not any(cells):
                continue
            n = next(c["n"] for c in cells if c)
            rows.append([f"{name} (n={n})"] + [frac(c.get(metric), (c.get("ci95") or {}).get(metric)) if c else "—"
                                                for c in cells])
            if group == "kobest" and any(c and c.get("f1") for c in cells):
                rows.append([f"{name} macro-F1"] + [frac((c.get("f1") or {}).get(metric)) if c else "—"
                                                     for c in cells])
            # 오염 문항만의 점수 — 기억하는지 (RESULTS §8). eval.py는 지표마다 {acc, acc_len, acc_calib}로 남긴다
            ex = [(c.get("excluded_acc") or {}).get(metric) if c else None for c in cells]
            if any(v is not None for v in ex):
                k = next(c["excluded"] for c in cells if c)
                rows.append([f"{name} 오염 문항만 (n={k})"] + [frac(v) for v in ex])
    return rows


def comparisons(a_doc, a, b_doc, b, title=None):
    """같은 문항끼리 짝 비교 → 코드 블록 (compare_evals.py와 같은 출력)."""
    res = compare_results(a_doc[a], b_doc[b])
    adjust(list(res.values()))
    lines = [f"A = {a}  →  B = {b}" if title is None else title]
    lines += [format_comparison(name, c) for name, c in res.items()] or ["  비교할 공통 항목이 없습니다"]
    return "```\n" + "\n".join(lines) + "\n```"


def pretrain(doc):
    labels = list(doc)
    out = ["### 사전학습 평가 (final_eval_v2.json)", "",
           table(["과제"] + [f"{m} (step {doc[m].get('step')})" for m in labels], bench_rows(doc, labels))]
    for key, name in (("ppl", "perplexity"), ("bpb", "bits-per-byte")):
        splits = sorted({s for m in labels for s in doc[m].get(key) or {}})
        if splits:
            out += ["", table([f"{name} (val)"] + labels,
                              [[s] + [doc[m][key].get(s, "—") for m in labels] for s in splits])]
    if len(labels) >= 2:
        out += ["", comparisons(doc, labels[0], doc, labels[-1])]
    return "\n".join(out)


def chat_rows(doc, labels):
    rows = [["대화 정답률 (비오염)"] + [pct(doc[m].get("heldout_acc"), doc[m].get("heldout_ci95")) for m in labels],
            ["채점 문항 수"] + [doc[m].get("n_scored", "—") for m in labels]]
    for t in sorted({t for m in labels for t in doc[m].get("by_type") or {}}):
        rows.append([f"  {t}"] + [pct((doc[m].get("by_type") or {}).get(t)) for m in labels])
    rows += [["스스로 멈춤"] + [pct(doc[m].get("stop_rate")) for m in labels],
             ["반복 루프"] + [pct(doc[m].get("repeat_rate")) for m in labels]]
    return rows


def chat_section(title):
    """sft_eval 결과 한 파일 → 대화 점수 · 벤치마크 표와 처음 → 마지막 모델의 짝 비교."""
    def section(doc):
        labels = list(doc)
        out = [f"### {title}", "", table(["항목"] + labels, chat_rows(doc, labels) + bench_rows(doc, labels))]
        if len(labels) >= 2:
            out += ["", comparisons(doc, labels[0], doc, labels[-1])]
        return "\n".join(out)
    return section


sft = chat_section("SFT 평가 (sft_eval_v2.json)")
dpo = chat_section("DPO — 기준 SFT와 비교 (sft_eval_dpo.json)")


def bpb(doc):
    models = doc["models"]
    domains = list(dict.fromkeys(d for m in models.values() for d in m["domains"]))
    rows = [[name, f"{m['params'] / 1e6:.0f}M"] + [f"{m['domains'][d]['bpb']:.4f}" if d in m["domains"] else "—"
                                                  for d in domains] for name, m in models.items()]
    return "\n".join(["### 원문 기준 bits-per-byte (text_bpb_bebut.json, 낮을수록 좋다)", "",
                      table(["모델", "파라미터"] + domains, rows)])


def quant(doc):
    rows = []
    for label, r in doc["results"].items():
        ci = r.get("ppl_change_pct_ci95")
        change = "기준" if "ppl_change_pct" not in r else (
            f"{r['ppl_change_pct']:+.2f}%" + (f" [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else ""))
        rows.append([label, f"{r['ppl']:.3f}", change,
                     frac(r.get("top1_agreement")) if "top1_agreement" in r else "—",
                     f"{r['bytes'] / 2**20:.0f}MB" if "bytes" in r else "—"])
    head = f"### 양자화 품질 (quant_quality_bebut.json, {doc.get('model', '')} · {doc.get('chunks')}개 구간)"
    return "\n".join([head, "", table(["형식", "perplexity", "변화 [95% 구간]", "top-1 일치", "크기"], rows)])


def serve(doc):
    where = " ".join(x for x in (doc.get("device"), doc.get("gpu")) if x)
    head = (f"### 서빙 속도 (serve_bench.json — {doc.get('config')} · {where} · {doc.get('dtype')}, "
            f"{doc.get('note', '')})")
    t = table(["동시 요청"] + [str(r["concurrency"]) for r in doc["throughput"]],
              [["합계 tok/s"] + [r["tok_s"] for r in doc["throughput"]]])
    s = table(["prefill_chunk"] + [str(r["prefill_chunk"] or "나누지 않음") for r in doc["stall"]],
              [["흐르던 스트림의 최대 공백"] + [f"{r['max_gap_ms']}ms" for r in doc["stall"]],
               ["긴 요청의 첫 토큰"] + [f"{r['long_first_token_s']}초" for r in doc["stall"]]])
    n = doc["stall"][0]["prompt_tokens"] if doc["stall"] else "?"
    return "\n".join([head, "", t, "", f"긴 프롬프트 {n}토큰이 들어올 때:", "", s])


def math(logs):
    out = []
    for tag, title in (("math", "산술 평가셋 (evals/math_heldout_ko.json)"),
                       ("big", "큰 수 평가셋 (evals/math_big_heldout_ko.json)")):
        plain, calc = load(logs, f"sft_eval_{tag}.json"), load(logs, f"sft_eval_{tag}_calc.json")
        if not plain and not calc:
            continue
        docs = {**(plain or {}), **{f"{k} (계산기 켬)": v for k, v in (calc or {}).items()}}
        labels = list(docs)
        rows = [["정답률"] + [pct(docs[m].get("heldout_acc"), docs[m].get("heldout_ci95")) for m in labels],
                ["문항 수"] + [docs[m].get("n_scored", "—") for m in labels],
                ["스스로 멈춤"] + [pct(docs[m].get("stop_rate")) for m in labels],
                ["반복 루프"] + [pct(docs[m].get("repeat_rate")) for m in labels]]
        out += [f"### {title}", "", table([""] + labels, rows)]
        if plain and "기준" in plain and "산술" in plain:
            out += ["", comparisons(plain, "기준", plain, "산술")]
        if plain and "기준" in plain and calc and "계산기" in calc:
            out += ["", comparisons(plain, "기준", calc, "계산기")]
        out.append("")
    return "\n".join(out).rstrip() or None


def repetition(logs):
    """반복 억제 1.0 · 1.1 (같은 모델을 두 파일에 나눠 잰다)."""
    off, on = load(logs, "sft_eval_rep.json"), load(logs, "sft_eval_rep11.json")
    if not off and not on:
        return None
    docs = {**(off or {}), **(on or {})}
    labels = list(docs)
    out = ["### 반복 억제 (sft_eval_rep.json · sft_eval_rep11.json — 같은 SFT 모델, --repetition-penalty)", "",
           table(["항목"] + labels, chat_rows(docs, labels))]
    if off and on and "억제 없음" in off and "억제 1.1" in on:
        out += ["", comparisons(off, "억제 없음", on, "억제 1.1")]
    return "\n".join(out)


def contamination(doc, old=None):
    rows = []
    for name, e in doc["evals"].items():
        o = (old or {}).get("evals", {}).get(name)
        rows.append([name, e["items"], e.get("checkable", "—"), e.get("flagged", "—"), e["contaminated"]]
                    + ([o["contaminated"] if o else "—"] if old else []))
    header = ["평가", "문항", "검사 가능", "겹침 표시", "오염"] + (["예전 방식 오염"] if old else [])
    total = f"오염 합계 {doc.get('contaminated_total')}" + (
        f" (예전 방식 {old.get('contaminated_total')})" if old else "")
    return "\n".join([f"### 오염 재검사 (contamination_v2.json, 기준 {doc.get('threshold')})", "",
                      table(header, rows), "", total])


def build(logs, old_contamination=None):
    parts = []
    for name, fn in (("final_eval_v2.json", pretrain), ("sft_eval_v2.json", sft), ("text_bpb_bebut.json", bpb),
                     ("quant_quality_bebut.json", quant), ("serve_bench.json", serve)):
        doc = load(logs, name)
        if doc:
            parts.append(fn(doc))
    for m in (math(logs), repetition(logs)):
        if m:
            parts.append(m)
    doc = load(logs, "sft_eval_dpo.json")
    if doc:
        parts.append(dpo(doc))
    doc = load(logs, "contamination_v2.json")
    if doc:
        old = None
        if old_contamination and os.path.exists(old_contamination):
            with open(old_contamination, encoding="utf-8") as f:
                old = json.load(f)
        parts.append(contamination(doc, old))
    return "\n\n".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--old-contamination", default="logs/contamination.json",
                    help="예전 방식의 오염 검사 결과 — 있으면 나란히 놓는다")
    ap.add_argument("--out", default=None, help="마크다운 파일로도 저장")
    args = ap.parse_args()
    text = build(args.logs, args.old_contamination)
    if not text:
        raise SystemExit(f"{args.logs}/ 아래에 결과 파일이 없다 (remeasure.sh · experiments.sh가 만든다)")
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
