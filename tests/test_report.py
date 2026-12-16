"""report.py: 결과 JSON → RESULTS 표. 실제 스크립트 출력으로 끝까지 도는 확인은 remeasure · experiments e2e
테스트에 있고, 여기서는 값이 제 열 · 제 행에 들어가는지와 그 테스트가 못 만드는 파일(양자화 품질)을 본다."""

import json

import report


def bench(acc, n=10, f1=None, items=None):
    return {"n": n, "acc_calib": acc, "ci95": {"acc_calib": [acc - 0.1, acc + 0.1]}, "excluded": 0,
            "excluded_acc": None, **({"f1": {"acc_calib": f1}} if f1 is not None else {}),
            **({"items": {"acc_calib": items}} if items else {})}


def ex(v):
    """eval.py가 남기는 모양 그대로 — 지표마다 오염 문항만의 점수 (예전 테스트는 숫자 하나로 만들어, 실제
    결과에서 report.py가 죽는 것을 못 잡았다)."""
    return {"acc": v - 0.1, "acc_len": v - 0.05, "acc_calib": v}


def test_values_land_in_their_own_column_and_row(tmp_path):
    doc = {"A": {"step": 1, "kobest": {"copa": bench(0.6, f1=0.55, items="1111110000")},
                 "bench": {"kmmlu": {**bench(0.3), "excluded": 5, "excluded_acc": ex(0.8)}}},
           "B": {"step": 2, "kobest": {"copa": bench(0.7, f1=0.65, items="1111111000")},
                 "bench": {"kmmlu": {**bench(0.4), "excluded": 5, "excluded_acc": ex(0.6)}}}}
    (tmp_path / "final_eval_v2.json").write_text(json.dumps(doc), encoding="utf-8")
    out = report.build(str(tmp_path))
    assert "| A (step 1) | B (step 2) |" in out
    assert "| copa (n=10) | 60.0% [50.0, 70.0] | 70.0% [60.0, 80.0] |" in out
    assert "| copa macro-F1 | 55.0% | 65.0% |" in out
    assert "| kmmlu 오염 문항만 (n=5) | 80.0% | 60.0% |" in out  # 기억하는지 — RESULTS §8
    assert "A = A  →  B = B" in out and "짝 비교 n=10, A만 맞힘 0 · B만 맞힘 1" in out


def test_quant_section_and_missing_files(tmp_path):
    assert report.build(str(tmp_path)) == ""  # 결과가 없으면 아무것도 만들지 않는다
    doc = {"model": "sft_1b", "chunks": 8, "results": {
        "torch_fp32": {"ppl": 20.0},
        "q8_0": {"ppl": 20.06, "ppl_change_pct": 0.3, "ppl_change_pct_ci95": [0.1, 0.5], "top1_agreement": 0.968,
                 "bytes": 1.3 * 2**30}}}
    (tmp_path / "quant_quality_bebut.json").write_text(json.dumps(doc), encoding="utf-8")
    out = report.build(str(tmp_path))
    assert "| torch_fp32 | 20.000 | 기준 | — | — |" in out
    assert "| q8_0 | 20.060 | +0.30% [+0.10, +0.50] | 96.8% | 1331MB |" in out
