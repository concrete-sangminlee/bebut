"""문서와 셸 스크립트에 적힌 명령의 플래그가 실제 스크립트에 있는지 확인한다.

README · docs/*.md · docs/index.html · 저장소의 *.sh에서 `python X.py --flag …` / `python -m pkg.mod --flag …`
(셸 스크립트의 `"$PY" X.py …` 포함) 줄을 모아, 각 스크립트의 --help에 그 플래그가 있는지 본다.
예전에 문서는 바뀐 플래그·기본값을 따라가지 못했다(예: 인자 없는 `python -m evals.contamination`을
전체 대조처럼 적었다).
"""

import functools
import os
import re
import subprocess
import sys

import pytest

from tests.conftest import ROOT

DOCS = ["README.md", "docs/RESULTS.md", "docs/INFERENCE.md", "docs/OPERATIONS.md", "docs/index.html",
        "CONTRIBUTING.md"] + sorted(f for f in os.listdir(ROOT) if f.endswith(".sh"))


def doc_commands():
    out = []
    for doc in DOCS:
        path = os.path.join(ROOT, doc)
        if not os.path.exists(path):
            continue
        text = open(path, encoding="utf-8").read().replace("\\\n", " ")  # 줄 이어쓰기
        for line in text.splitlines():
            for m in re.finditer(r"(?:python3?|\"\$PY\")\s+(-m\s+([\w.]+)|([\w/]+\.py))((?:\s+[^\s`|&;<>#]+)*)",
                                 line):
                target = m.group(2) or m.group(3)
                flags = re.findall(r"(?<!\S)(--[a-z][\w-]*)", m.group(4) or "")
                if flags:
                    out.append((doc, target, tuple(flags)))
    return out


OPTIONAL = ("transformers", "llama_cpp", "gguf", "safetensors", "datasets", "huggingface_hub")


def optional_dep_missing(stderr: str) -> str | None:
    """--help가 선택 의존성이 없어서 실패했으면 그 이름. 다른 실패(리팩터링 뒤의 import 오류 등)는 None —
    예전엔 --help 실패를 모두 건너뛰어, 깨진 스크립트의 문서 플래그가 검사 없이 지나갔다."""
    m = re.search(r"ModuleNotFoundError: No module named '([\w.]+)'", stderr)
    return m.group(1) if m and m.group(1).split(".")[0] in OPTIONAL else None


@functools.lru_cache(maxsize=None)
def help_text(target):
    """(--help 출력, 건너뛸 이유). 저장소 밖 스크립트나 선택 의존성이 없으면 출력 없이 이유만."""
    if target.endswith(".py"):
        if not os.path.exists(os.path.join(ROOT, target)):
            return None, "저장소 밖 스크립트"  # llama.cpp의 convert_hf_to_gguf.py 같은
        cmd = [sys.executable, target, "--help"]
    else:
        mod = os.path.join(ROOT, *target.split(".")) + ".py"
        if not os.path.exists(mod):
            return None, "저장소 밖 모듈"
        cmd = [sys.executable, "-m", target, "--help"]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120,
                       env={**os.environ, "PYTHONPATH": ROOT})
    if r.returncode == 0:
        return r.stdout + r.stderr, None
    dep = optional_dep_missing(r.stderr)
    if dep:
        return None, f"선택 의존성 {dep} 없음"
    raise AssertionError(f"`{target} --help`가 실패했다 (코드 {r.returncode}):\n{r.stderr[-1500:]}")


CASES = doc_commands()


def test_docs_have_commands():
    assert len(CASES) > 15  # 추출이 깨지면 아래 검사가 아무것도 안 하게 된다


@pytest.mark.parametrize("doc,target,flags", CASES, ids=[f"{d}:{t}" for d, t, _ in CASES])
def test_documented_flags_exist(doc, target, flags):
    text, why = help_text(target)
    if text is None:
        pytest.skip(f"{target}: {why}")
    missing = [f for f in flags if not re.search(rf"(?<![\w-]){re.escape(f)}(?![\w-])", text)]
    assert not missing, f"{doc}의 `{target}` 명령에 없는 플래그: {missing}"


def test_broken_script_is_not_skipped():
    assert optional_dep_missing("Traceback...\nModuleNotFoundError: No module named 'transformers'") == "transformers"
    assert optional_dep_missing("ModuleNotFoundError: No module named 'llama_cpp.llama'") == "llama_cpp.llama"
    assert optional_dep_missing("ModuleNotFoundError: No module named 'chat_utils'") is None  # 저장소 안의 깨진 import
    assert optional_dep_missing("ImportError: cannot import name 'fit' from 'chat'") is None
