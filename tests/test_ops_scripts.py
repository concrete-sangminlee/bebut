"""운영 스크립트(run_training.sh · watch_milestones.sh · resume.sh) — 임시 폴더에 복사해 가짜 파이썬으로 돌린다.

예전 문제: config 이름 오타나 .venv가 없어도 run_training.sh가 200번(약 4일) 조용히 재시도했고, 감시를
띄운 방식(인자 유무)에 따라 resume.sh가 이미 떠 있는 감시를 못 보고 하나 더 띄웠다. resume.sh는 step
하나를 읽으려고 체크포인트 전체(1.2B면 14GB)를 weights_only=False로 읽었다.
"""

import os
import shutil
import signal
import subprocess
import sys
import time

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytestmark = pytest.mark.skipif(shutil.which("flock") is None, reason="flock 없음")

# -c(설정 확인)와 heredoc(resume.sh의 step 읽기)는 진짜 파이썬으로, train.py · eval_milestones.py는 흉내
FAKE_PY = f"""#!/bin/bash
if [ "$1" = "-c" ] || [ "$1" = "-" ]; then exec {sys.executable} "$@"; fi
echo "$@" >> calls.log
exit "${{FAKE_CODE:-1}}"
"""


@pytest.fixture
def repo(tmp_path):
    for name in ("run_training.sh", "watch_milestones.sh", "resume.sh"):
        shutil.copy(os.path.join(ROOT, name), tmp_path / name)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "__init__.py").write_text("")
    (tmp_path / "configs" / "toy.py").write_text("train = {'max_steps': 10}\n")
    (tmp_path / "shards").mkdir()
    py = tmp_path / "fakepy"
    py.write_text(FAKE_PY)
    py.chmod(0o755)
    return tmp_path


def run(repo, script, *args, timeout=60, **env):
    e = {**os.environ, "PY": str(repo / "fakepy"), "RETRY_WAIT": "0", "FASTFAIL_BACKOFF": "0", **env}
    return subprocess.run(["bash", str(repo / script), *args], cwd=repo, env=e, capture_output=True, text=True,
                          timeout=timeout)


def calls(repo):
    p = repo / "calls.log"
    return p.read_text().splitlines() if p.exists() else []


def test_run_training_preflight_stops_before_retrying(repo):
    r = run(repo, "run_training.sh", "toyy", "shards", MAX_RETRIES="5")  # config 오타
    assert r.returncode == 2 and "configs.toyy" in r.stderr and calls(repo) == []
    r = run(repo, "run_training.sh", "toy", "없는폴더", MAX_RETRIES="5")
    assert r.returncode == 2 and "shard" in r.stderr and calls(repo) == []


@pytest.mark.parametrize("code", [2, 127])
def test_run_training_fatal_exit_codes_are_not_retried(repo, code):
    r = run(repo, "run_training.sh", "toy", "shards", MAX_RETRIES="5", FAKE_CODE=str(code))
    assert r.returncode == code and len(calls(repo)) == 1


def test_run_training_still_retries_ordinary_failures(repo):
    r = run(repo, "run_training.sh", "toy", "shards", MAX_RETRIES="2", FAKE_CODE="1")
    assert r.returncode == 1 and len(calls(repo)) == 3  # 처음 + 재시도 2번


def _start(repo, script, *args, **env):
    e = {**os.environ, "PY": str(repo / "fakepy"), **env}
    return subprocess.Popen(["bash", str(repo / script), *args], cwd=repo, env=e, start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _wait_for(path, timeout=20):
    end = time.time() + timeout
    while time.time() < end and not os.path.exists(path):
        time.sleep(0.05)
    assert os.path.exists(path), path


def test_single_instance_locks(repo):
    """인자 없이 띄운 감시와 config를 준 감시가 같은 잠금을 쓴다 (기본 config는 base_1b)."""
    (repo / "configs" / "base_1b.py").write_text("train = {'max_steps': 10}\n")
    watch = _start(repo, "watch_milestones.sh")  # 문서대로 인자 없이
    train = _start(repo, "run_training.sh", "toy", "shards", FAKE_CODE="1", RETRY_WAIT="30", MAX_RETRIES="3")
    try:
        _wait_for(repo / "calls.log")  # run_training.sh가 잠금을 잡고 train.py(가짜)까지 불렀다
        r = run(repo, "watch_milestones.sh", "base_1b", timeout=10)
        assert r.returncode == 0 and "이미 실행 중" in r.stderr
        r = run(repo, "run_training.sh", "toy", "shards", timeout=10)
        assert r.returncode == 1 and "이미 실행 중" in r.stderr
        torch.save({"step": 3}, repo / "checkpoints" / "toy" / "latest.pt")
        r = run(repo, "resume.sh", "toy", "shards", timeout=10)  # 재시도 대기 중인 감시도 잠금으로 본다
        assert r.returncode == 1 and "이미 떠 있습니다" in r.stdout
    finally:
        for p in (watch, train):
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


def test_resume_reads_step_safely(repo):
    """step만 mmap · weights_only=True로 읽는다 — 완료된 학습은 다시 띄우지 않는다."""
    (repo / "checkpoints" / "toy").mkdir(parents=True)
    torch.save({"step": 9, "model": {"w": torch.zeros(4)}, "optimizer": {"state": {}}},
               repo / "checkpoints" / "toy" / "latest.pt")
    r = run(repo, "resume.sh", "toy", "shards", timeout=60)
    assert r.returncode == 0 and "이미 완료된 학습" in r.stdout, r.stdout + r.stderr
