"""사전학습 루프의 견고성 (7차 감사): 재시작해도 NaN 연속 횟수를 잇는다, 기존 폴더를 덮어쓰지 않는다,
val 열이 annealing에서 바뀌지 않는다, 스냅샷이 latest.pt와 독립이다, 잘린 metrics 행, 재개할 때 설정·데이터
검사, annealing 데이터 조기 검사, fsync, 그리고 스케줄 · 고정 val · gradient 누적 · 셔플의 회귀 테스트
(예전 테스트는 이 넷을 고장 내도 통과했다)."""

import os
import shutil
import subprocess
import sys
import types

import numpy as np
import pytest
import torch

from data.dataloader import ShardedDataLoader
from tests.conftest import ROOT
from tests.test_train_e2e import common, make_workspace, run_train, run_train_raw


@pytest.fixture(scope="module")
def workspace(tmp_path_factory, tiny_tok):
    return make_workspace(tmp_path_factory.mktemp("robust"), tiny_tok)


def _fake_config(name, **over):
    """ci_tiny에서 학습 설정 몇 개만 바꾼 설정 모듈을 메모리에 등록한다 (train.main이 import한다)."""
    from configs import ci_tiny

    mod = types.ModuleType(f"configs.{name}")
    mod.model, mod.train = ci_tiny.model, {**ci_tiny.train, **over}
    sys.modules[f"configs.{name}"] = mod
    return mod


def _cli(monkeypatch, *argv):
    import train

    monkeypatch.setattr(sys, "argv", ["train.py", *argv])
    with pytest.raises(SystemExit) as e:
        train.cli()
        raise SystemExit(0)
    return e.value.code


def test_nan_streak_is_resumed_and_stops_with_code_3(workspace, monkeypatch, capsys):
    """같은 자리에서 계속 터지는 고장: 예전엔 연속 횟수가 재시작마다 0이 되어, 저장 주기가 짧으면 재시작할
    때마다 몇 step씩 데이터만 넘기다 가중치가 멈춘 채 '학습 완료'로 끝났다(길면 같은 자리에서 끝없이 재시도)."""
    d, tok = workspace
    _fake_config("ci_nan", max_lr=1e4, warmup_steps=1, max_steps=40, save_every=2, eval_every=1000,
                 milestone_every=None, anneal_from_step=None)
    args = ["--config", "ci_nan", "--shard-dir", str(d / "web"), "--tokenizer", str(tok), "--out-dir", str(d / "nan")]
    assert _cli(monkeypatch, *args) == 3
    ck = d / "nan" / "ci_nan" / "latest.pt"
    steps = []
    for _ in range(4):  # run_training.sh처럼 마지막 체크포인트에서 다시 띄운다
        assert _cli(monkeypatch, *args, "--resume", str(ck)) == 3
        steps.append(torch.load(ck, weights_only=False)["step"])
    assert len(set(steps)) == 1  # 진전 없이 같은 자리에서 멈춘다 — 완료로 넘어가지 않는다
    assert "학습 완료" not in capsys.readouterr().out
    assert torch.load(ck, weights_only=False)["bad_steps"] > 0


def test_supervisor_does_not_retry_after_nonfinite_abort(tmp_path):
    """run_training.sh: 종료 코드 3이면 재시도(120초 대기 후 같은 자리에서 또 실패)하지 않고 멈춘다."""
    shutil.copy(os.path.join(ROOT, "run_training.sh"), tmp_path)
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    fake = tmp_path / ".venv" / "bin" / "python"
    # 시작 전 확인(-c로 config import)은 진짜 파이썬으로, train.py는 코드 3으로 끝나는 흉내
    fake.write_text(f'#!/bin/bash\nif [ "$1" = "-c" ]; then exec {sys.executable} "$@"; fi\nexit 3\n')
    fake.chmod(0o755)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "__init__.py").write_text("")
    (tmp_path / "configs" / "ci_tiny.py").write_text("")
    (tmp_path / "x").mkdir()
    r = subprocess.run(["bash", str(tmp_path / "run_training.sh"), "ci_tiny", "x"], capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 3
    assert "코드 3" in (tmp_path / "train_ci_tiny.log").read_text()


def test_fresh_start_does_not_clobber_an_existing_run(workspace):
    d, tok = workspace
    base = ["--shard-dir", str(d / "web"), "--tokenizer", str(tok), "--out-dir", str(d / "fresh")]
    run_train(*base, "--stop-after", "3", cwd=d)
    metrics = (d / "fresh" / "ci_tiny" / "metrics.csv").read_text()
    r = run_train_raw(*base, "--stop-after", "1", cwd=d)  # --resume을 빠뜨렸다
    assert r.returncode != 0 and "--resume" in r.stdout + r.stderr
    assert torch.load(d / "fresh" / "ci_tiny" / "latest.pt", weights_only=False)["step"] == 3
    assert (d / "fresh" / "ci_tiny" / "metrics.csv").read_text() == metrics


def test_val_loss_column_keeps_measuring_the_web_val_after_annealing(workspace):
    from configs.ci_tiny import model as mcfg
    from configs.ci_tiny import train as tcfg
    from model import GPT
    from train import estimate_val_loss

    d, tok = workspace
    run_train(*common(d, tok, "vl"), "--stop-after", "8", cwd=d)  # step 8: annealing 첫 step이자 평가 step
    ck = torch.load(d / "vl" / "ci_tiny" / "latest.pt", weights_only=False)
    assert ck["step"] == 8 and ck["annealing"]
    model = GPT(mcfg)
    model.load_state_dict(ck["model"])
    rows = (d / "vl" / "ci_tiny" / "metrics.csv").read_text().splitlines()
    header = rows[0].split(",")
    row = dict(zip(header, rows[-1].split(",")))
    for col, name in (("val_loss", "web"), ("val_loss_anneal", "anneal")):
        loader = ShardedDataLoader(str(d / name), "val", tcfg["batch_size"], mcfg.max_seq_len, seed=123, mode="epoch")
        want = estimate_val_loss(model, loader, None, "cpu", tcfg["loss_chunk"])
        assert float(row[col]) == pytest.approx(want, abs=1e-4), col


def test_snapshots_are_independent_of_latest(workspace):
    """스냅샷을 latest.pt의 하드링크로 만들면, latest.pt를 제자리에 덮어써 되돌릴 때(cp) 최종 스냅샷도 바뀐다."""
    d, tok = workspace
    run_train(*common(d, tok, "snap"), cwd=d)
    ckdir = d / "snap" / "ci_tiny"
    assert os.stat(ckdir / "latest.pt").st_ino != os.stat(ckdir / "step_000011.pt").st_ino
    shutil.copyfile(ckdir / "step_000006.pt", ckdir / "latest.pt")  # 되돌리기
    assert torch.load(ckdir / "step_000011.pt", weights_only=False)["step"] == 11


def test_truncated_last_metrics_row_is_dropped(tmp_path):
    from train import METRIC_FIELDS, open_metrics

    path = tmp_path / "metrics.csv"
    rows = "".join(f"{i},1e-4,2.0,,,1.0,\n" for i in range(1201))
    path.write_text(",".join(METRIC_FIELDS) + "\n" + rows + "12")  # 죽은 실행이 쓰다 만 줄
    f, w = open_metrics(str(path), start_step=1201)
    w.writerow({"step": 1201, "lr": "1e-4", "train_loss": "1.9", "val_loss": "", "tokens_per_sec": "",
                "grad_norm": "1.0", "val_loss_anneal": ""})
    f.close()
    steps = [int(r.split(",")[0]) for r in path.read_text().splitlines()[1:]]
    assert steps == list(range(1202))


def test_resume_checks_data_and_config(workspace, monkeypatch):
    """재개할 때 데이터나 학습 설정이 저장 때와 다르면 멈춘다. 예전엔 다른 shard로 재개해도 조용히 진행해
    epoch 모드의 위치가 다른 순열을 가리켰고, 바꾼 weight_decay는 옵티마이저 상태에 덮여 무시됐다."""
    d, tok = workspace
    base = ["--tokenizer", str(tok), "--out-dir", str(d / "chk")]
    run_train("--shard-dir", str(d / "web"), *base, "--stop-after", "3", cwd=d)
    ck = str(d / "chk" / "ci_tiny" / "latest.pt")
    (d / "web2").mkdir(exist_ok=True)
    for split, n in (("train", 52_000), ("val", 4_000)):
        np.random.default_rng(5).integers(0, 600, n).astype(np.uint16).tofile(d / "web2" / f"{split}_000000.bin")
    r = run_train_raw("--shard-dir", str(d / "web2"), *base, "--resume", ck, "--stop-after", "4", cwd=d)
    assert r.returncode != 0 and "학습 데이터가" in r.stdout + r.stderr

    _fake_config("ci_tiny_wd", weight_decay=0.0, max_lr=1e-3)
    args = ["--config", "ci_tiny_wd", "--shard-dir", str(d / "web"), *base, "--resume", ck, "--stop-after", "4"]
    import train

    monkeypatch.setattr(sys, "argv", ["train.py", *args])
    with pytest.raises(SystemExit, match="max_lr.*weight_decay|weight_decay.*max_lr"):
        train.main()
    assert _cli(monkeypatch, *args, "--allow-config-change") == 0
    new = torch.load(d / "chk" / "ci_tiny_wd" / "latest.pt", weights_only=False)
    assert new["optimizer"]["param_groups"][0]["weight_decay"] == 0.0  # 설정의 값이 쓰였다


def test_bad_anneal_dir_fails_before_training(workspace):
    d, tok = workspace
    r = run_train_raw("--shard-dir", str(d / "web"), "--anneal-shard-dir", str(d / "nope"), "--tokenizer", str(tok),
                      "--out-dir", str(d / "badann"), cwd=d)
    assert r.returncode != 0 and "annealing 데이터" in r.stdout + r.stderr
    assert not (d / "badann" / "ci_tiny" / "latest.pt").exists()
    assert not (d / "badann" / "ci_tiny" / "metrics.csv").exists()


def test_atomic_save_fsyncs_before_rename(tmp_path, monkeypatch):
    import train

    calls = []
    real_fsync, real_replace = os.fsync, os.replace
    monkeypatch.setattr(os, "fsync", lambda fd: (calls.append("fsync"), real_fsync(fd))[1])
    monkeypatch.setattr(os, "replace", lambda a, b: (calls.append("replace"), real_replace(a, b))[1])
    train.atomic_save({"x": torch.ones(3)}, str(tmp_path / "c.pt"))
    assert calls[:2] == ["fsync", "replace"] and calls.count("fsync") >= 2  # 파일, 그리고 디렉터리
    assert torch.equal(torch.load(tmp_path / "c.pt")["x"], torch.ones(3))


def test_lr_schedule_is_wsd():
    from configs.ci_tiny import train as cfg
    from train import lr_at

    mx, mn, w, n = cfg["max_lr"], cfg["min_lr"], cfg["warmup_steps"], cfg["max_steps"]
    decay = int(n * 0.8)
    assert lr_at(0, cfg) == pytest.approx(mx / w) and lr_at(w - 1, cfg) == pytest.approx(mx)
    assert all(lr_at(s, cfg) == pytest.approx(mx) for s in range(w, decay + 1))
    tail = [lr_at(s, cfg) for s in range(decay, n + 1)]
    assert tail[-1] == pytest.approx(mn) and np.allclose(np.diff(tail), np.diff(tail)[0])  # 선형으로 min_lr까지


def test_val_loss_uses_the_same_windows_every_time(workspace):
    from configs.ci_tiny import model as mcfg
    from model import GPT
    from train import estimate_val_loss

    d, _ = workspace
    torch.manual_seed(0)
    model = GPT(mcfg)
    a = ShardedDataLoader(str(d / "web"), "val", 4, mcfg.max_seq_len, seed=123, mode="epoch")
    v1 = estimate_val_loss(model, a, None, "cpu")
    a.next_batch()  # 학습 중에 로더가 움직여도
    assert estimate_val_loss(model, a, None, "cpu") == v1
    b = ShardedDataLoader(str(d / "web"), "val", 2, mcfg.max_seq_len, seed=123, mode="epoch")
    assert estimate_val_loss(model, b, None, "cpu") == pytest.approx(v1, rel=1e-3)  # batch_size와 무관


def test_grad_accumulation_matches_one_big_batch(workspace):
    from configs.ci_tiny import model as mcfg
    from model import GPT
    from train import accumulate_grads

    d, _ = workspace
    grads = []
    for B, accum in ((4, 1), (2, 2)):
        torch.manual_seed(0)
        model = GPT(mcfg)
        loader = ShardedDataLoader(str(d / "web"), "train", B, mcfg.max_seq_len, mode="epoch")
        loss = accumulate_grads(model, loader, accum, "cpu")
        grads.append((float(loss), torch.cat([p.grad.flatten() for p in model.parameters()])))
    assert grads[0][0] == pytest.approx(grads[1][0], rel=2e-2)
    assert torch.allclose(grads[0][1], grads[1][1], rtol=5e-2, atol=1e-4)


def test_epoch_mode_actually_shuffles(tmp_path):
    """예전 테스트는 에폭마다 내용이 다른지만 봐서, 순열을 빼도(경계 이동만으로 내용이 달라져) 통과했다."""
    np.random.default_rng(0).integers(0, 600, 20_000).astype(np.uint16).tofile(tmp_path / "train_000000.bin")
    dl = ShardedDataLoader(str(tmp_path), "train", 4, 32, mode="epoch")
    n = dl.windows_per_epoch()
    p0 = dl._epoch_layout(0)[1].copy()
    p1 = dl._epoch_layout(1)[1].copy()
    assert sorted(p0.tolist()) == list(range(n))
    assert not (p0 == np.arange(n)).all() and not (p0 == p1).all()
    assert np.abs(np.diff(p0)).mean() > n / 10  # 이웃 윈도우가 이어 나오지 않는다


def test_bench_cli_runs_on_small_configs():
    for args in (["--config", "ci_tiny", "--steps", "4"], ["--config", "ci_eval", "--steps", "3"]):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "bench.py"), *args], capture_output=True, text=True,
                           timeout=300, env={**os.environ, "PYTHONPATH": ROOT}, cwd=ROOT)
        assert r.returncode == 0, r.stderr[-1500:]
        assert "tok/s" in r.stdout
    r = subprocess.run([sys.executable, os.path.join(ROOT, "bench.py"), "--config", "ci_tiny", "--steps", "2"],
                       capture_output=True, text=True, timeout=60, env={**os.environ, "PYTHONPATH": ROOT}, cwd=ROOT)
    assert r.returncode != 0 and "--steps" in r.stderr
