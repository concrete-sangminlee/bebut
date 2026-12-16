"""experiments.sh를 초소형 모델로 끝까지 돌린다: 데이터 → SFT 둘 → 평가 넷 → 반복 억제 → DPO → 짝 비교.
단계마다 파일 이름 · 라벨이 다음 단계와 맞물려야 한다 —
어긋나면 마지막 짝 비교(compare_evals.py)가 라벨이나 파일을 못 찾는다.
끊긴 학습을 이어 가는지, 평가셋과 겹치는 데이터를 막는지도 본다."""

import json
import os
import shutil
import subprocess
import sys

import pytest
import torch

from data.make_math_sft import generate, overlap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOK = os.path.join(ROOT, "tokenizer", "tokenizer.json")


@pytest.fixture
def ws(tmp_path):
    from configs.ci_eval import model as cfg
    from model import GPT

    torch.manual_seed(0)
    torch.save({"model": GPT(cfg).state_dict(), "step": 0, "config": "ci_eval"}, tmp_path / "base.pt")
    shutil.copy(tmp_path / "base.pt", tmp_path / "sft.pt")  # 기준 SFT 자리 — 베이스와 다른 파일이어야 구분된다
    with open(tmp_path / "sft.jsonl", "w", encoding="utf-8") as f:  # 기본 SFT 데이터 대신 (내려받지 않게)
        for i in range(40):
            f.write(json.dumps({"messages": [{"role": "user", "content": f"질문 {i}번"},
                                             {"role": "assistant", "content": "안녕하세요."}]},
                               ensure_ascii=False) + "\n")
    with open(tmp_path / "prefs.jsonl", "w", encoding="utf-8") as f:  # DPO 선호 쌍
        for i in range(8):
            f.write(json.dumps({"prompt": f"인사 {i}번", "chosen": "안녕하세요.", "rejected": "몰라 몰라 몰라"},
                               ensure_ascii=False) + "\n")
    for name in ("math_heldout_ko.json", "math_big_heldout_ko.json", "heldout_ko.json"):  # 평가셋은 앞 4문항만
        q = json.load(open(os.path.join(ROOT, "evals", name), encoding="utf-8"))[:4]
        (tmp_path / name).write_text(json.dumps(q, ensure_ascii=False), encoding="utf-8")
    return tmp_path


def run(ws, **extra):
    env = {**os.environ, "PYTHONPATH": ROOT, "PY": sys.executable, "DEVICE": "cpu", "OUT": str(ws / "logs"),
           "BASE": str(ws / "base.pt"), "SFT": str(ws / "sft.pt"), "SFT_CONFIG": "ci_eval_sft", "N": "24",
           "DATA_DIR": str(ws / "data"), "MATH_DIR": str(ws / "math"), "CALC_DIR": str(ws / "calc"),
           "TOKENIZER": TOK, "SFT_DATA": str(ws / "sft.jsonl"), "MATH_Q": str(ws / "math_heldout_ko.json"),
           "BIG_Q": str(ws / "math_big_heldout_ko.json"), "CHAT_Q": str(ws / "heldout_ko.json"), "MAX_NEW": "6",
           "DPO_CONFIG": "ci_eval_dpo", "DPO_DIR": str(ws / "dpo"), "SKIP_KOBEST": "1", **extra}
    for k in ("DRY_RUN", "CONTAMINATION", "DPO_DATA"):
        if k not in extra:
            env.pop(k, None)
    r = subprocess.run(["bash", os.path.join(ROOT, "experiments.sh")], env=env, capture_output=True, text=True,
                       timeout=900)
    return r.returncode, r.stdout + r.stderr


def test_experiments_script_end_to_end(ws):
    code, dry = run(ws, DRY_RUN="1")
    assert code == 0, dry[-3000:]
    assert all(x in dry for x in ("data.make_math_sft", "sft.py", "sft_eval.py", "--calc", "compare_evals.py",
                                  "--check-heldout"))
    assert not (ws / "logs").exists() or not os.listdir(ws / "logs")  # 명령만 보여주고 돌리지 않았다
    assert not (ws / "math").exists()
    assert "dpo.py" not in dry and "--b DPO" not in dry  # 선호 쌍을 주지 않으면 DPO는 학습도 비교도 없다
    assert "DPO_DATA(선호 쌍" in dry
    code, dry = run(ws, DRY_RUN="1", DPO_DATA=str(ws / "prefs.jsonl"))
    assert code == 0 and "dpo.py" in dry and "--repetition-penalty 1.1" in dry, dry[-3000:]
    dpo_cmd = next(line for line in dry.splitlines() if "dpo.py" in line)
    assert f"--base {ws / 'sft.pt'}" in dpo_cmd  # DPO는 베이스가 아니라 기준 SFT에서 시작한다

    code, out = run(ws, DPO_DATA=str(ws / "prefs.jsonl"))
    assert code == 0, out[-4000:]
    for d in ("math", "calc"):  # 학습이 끝났다: 모델은 있고 재개 상태는 지워졌다
        files = os.listdir(ws / d / "ci_eval_sft")
        assert "latest.pt" in files and "resume.pt" not in files
    calc_rows = [json.loads(line) for line in open(ws / "data" / "math_sft_calc.jsonl", encoding="utf-8")]
    assert len(calc_rows) == 24 and any("<<" in r["messages"][1]["content"] for r in calc_rows)
    for tag in ("math", "big"):
        plain = json.load(open(ws / "logs" / f"sft_eval_{tag}.json", encoding="utf-8"))
        calc = json.load(open(ws / "logs" / f"sft_eval_{tag}_calc.json", encoding="utf-8"))
        assert list(plain) == ["기준", "산술"] and list(calc) == ["계산기"] and calc["계산기"]["calc"] is True
    assert out.count("A = 기준  →  B = 산술") == 2 and out.count("A = 기준  →  B = 계산기") == 2
    assert "CONTAMINATION=1일 때만" in out
    rep = {t: json.load(open(ws / "logs" / f"sft_eval_{t}.json", encoding="utf-8")) for t in ("rep", "rep11")}
    assert list(rep["rep"]) == ["억제 없음"] and list(rep["rep11"]) == ["억제 1.1"]
    assert [rep[t][m]["repetition_penalty"] for t, m in (("rep", "억제 없음"), ("rep11", "억제 1.1"))] == [1.0, 1.1]
    assert "A = 억제 없음  →  B = 억제 1.1" in out
    files = os.listdir(ws / "dpo" / "ci_eval_dpo")  # DPO는 기준 SFT에서 시작해 끝까지
    assert "latest.pt" in files and "resume.pt" not in files
    dpo = json.load(open(ws / "logs" / "sft_eval_dpo.json", encoding="utf-8"))
    assert list(dpo) == ["기준", "DPO"] and "A = 기준  →  B = DPO" in out

    rep = subprocess.run([sys.executable, os.path.join(ROOT, "report.py"), "--logs", str(ws / "logs")],
                         env={**os.environ, "PYTHONPATH": ROOT}, capture_output=True, text=True, timeout=120)
    assert rep.returncode == 0, rep.stderr[-2000:]
    assert "산술 평가셋" in rep.stdout and "큰 수 평가셋" in rep.stdout
    assert "| 기준 | 산술 | 계산기 (계산기 켬) |" in rep.stdout
    assert rep.stdout.count("A = 기준  →  B = 계산기") == 2
    assert "반복 억제" in rep.stdout and "| 억제 없음 | 억제 1.1 |" in rep.stdout
    assert "A = 억제 없음  →  B = 억제 1.1" in rep.stdout
    assert "DPO" in rep.stdout and "A = 기준  →  B = DPO" in rep.stdout

    code, again = run(ws, DPO_DATA=str(ws / "prefs.jsonl"))  # 다 끝났으면 아무것도 다시 하지 않는다
    assert code == 0 and again.count("[건너뜀]") == 13, again[-3000:]
    assert "sft.py --" not in again and "dpo.py --" not in again


def test_interrupted_training_resumes(ws):
    """resume.pt가 남은 학습은 --base로 새로 시작하지 않고(sft.py가 거절한다) --resume으로 이어 간다.
    학습 중에도 저장되는 latest.pt를 '끝났다'로 읽지 않는다."""
    code, out = run(ws)
    assert code == 0, out[-3000:]
    d = ws / "math" / "ci_eval_sft"
    data = [str(ws / "sft.jsonl"), str(ws / "data" / "math_sft.jsonl")]
    os.remove(d / "latest.pt")  # 중간에 끊긴 상태를 만든다: step 1에서 멈춘 학습
    r = subprocess.run([sys.executable, os.path.join(ROOT, "sft.py"), "--base", str(ws / "base.pt"),
                        "--config", "ci_eval_sft", "--tokenizer", TOK, "--data", data[0], "--extra-data", data[1],
                        "--out-dir", str(ws / "math"), "--device", "cpu", "--stop-after", "1"],
                       env={**os.environ, "PYTHONPATH": ROOT}, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and (d / "resume.pt").exists(), r.stdout[-2000:] + r.stderr[-2000:]
    (d / "latest.pt").write_bytes(b"mid-training")  # 학습 중에 저장된 latest.pt가 있어도 (비어 있지 않다)
    result = ws / "logs" / "sft_eval_math.json"  # 끝난 모델로 잰 예전 결과 — 이제 모델이 바뀌었다

    # 이어 가던 학습이 또 실패하면(여기선 데이터가 사라짐) 덜 끝난 모델을 평가하지 않는다. 예전엔 중간 모델의
    # 평가가 남아, 학습을 마저 끝낸 뒤에도 '이미 있다'로 건너뛰었다
    code, out = run(ws, SFT_DATA=str(ws / "gone.jsonl"))
    assert code == 1 and "실패한 단계: 2. 산술 SFT" in out, out[-3000:]
    assert "[다시 잰다]" in out and "학습이-덜-끝남" in out and not result.exists()
    assert (ws / "logs" / "sft_eval_math_calc.json").exists()  # 계산기 쪽은 그대로

    code, out = run(ws)
    assert code == 0, out[-3000:]
    assert "끊긴 학습을 이어 간다" in out and "--resume" in out and "resume.pt" not in os.listdir(d)
    assert torch.load(d / "latest.pt", map_location="cpu")["config"] == "ci_eval_sft"  # 이어 간 학습이 끝까지
    assert result.exists() and result.stat().st_mtime >= (d / "latest.pt").stat().st_mtime  # 끝난 모델로 다시 쟀다


def test_data_overlapping_the_heldout_set_is_refused(ws, tmp_path):
    train, _ = generate(30, 0, 0)
    leaked = [{"type": "계산", "q": "x", "a": ["1"], "match": "last_number", "meta": train[3]["meta"]}]
    m = train[3]["meta"]
    assert len(overlap(train, leaked)) == 1
    # 덧셈 · 곱셈은 순서를 바꿔도 같은 문제다 (generate가 나누는 기준과 같게) — 예전엔 놓쳤다
    for op in ("add", "mul"):
        row = {"meta": {"op": op, "a": 14, "b": 78}}
        assert overlap([row], [{"meta": {"op": op, "a": 78, "b": 14}}]) != []
    assert overlap([{"meta": {"op": "sub", "a": 78, "b": 14}}], [{"meta": {"op": "sub", "a": 14, "b": 78}}]) == []
    assert m["op"] in ("add", "sub", "mul", "div")
    bad = tmp_path / "leak.json"
    bad.write_text(json.dumps(leaked, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "out.jsonl"
    r = subprocess.run([sys.executable, "-m", "data.make_math_sft", "--n", "30", "--out", str(out), "--test-out",
                        os.devnull, "--check-heldout", str(bad)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "겹친다" in r.stderr and not out.exists()
