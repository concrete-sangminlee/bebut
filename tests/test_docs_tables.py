"""마크다운 표가 중간에 끊기지 않았는지. RESULTS §2 표 가운데에 각주(‡) 줄이 끼어 있어 KOBEST 세 행
(HellaSwag −6.2%p 포함)이 표가 아니라 `| … |` 문단으로 보였다. 표 행은 표 안에 있거나, 머리 행이면
바로 다음 줄이 구분선(|---|)이어야 한다."""

import glob
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = sorted(glob.glob(os.path.join(ROOT, "*.md")) + glob.glob(os.path.join(ROOT, "docs", "*.md")))
SEP = re.compile(r"^\|\s*:?-{3,}")


def broken_rows(text):
    lines, bad, in_code = text.split("\n"), [], False
    body = [re.sub(r"^(>\s?)+", "", ln).strip() for ln in lines]  # 인용문 속 표도 같은 규칙
    for i, ln in enumerate(body):
        if lines[i].lstrip().startswith("```"):
            in_code = not in_code
        if in_code or not ln.startswith("|"):
            continue
        prev_is_row = i > 0 and body[i - 1].startswith("|")
        next_is_sep = i + 1 < len(body) and SEP.match(body[i + 1])
        if not prev_is_row and not next_is_sep:
            bad.append((i + 1, ln[:60]))
    return bad


def test_detector():
    ok = "| a | b |\n|---|---|\n| 1 | 2 |\n\n문단\n\n> | x |\n> |---|\n> | y |"
    assert broken_rows(ok) == []
    assert broken_rows("| a |\n|---|\n| 1 |\n\n각주\n| 2 |") == [(6, "| 2 |")]


@pytest.mark.parametrize("path", DOCS, ids=[os.path.relpath(p, ROOT) for p in DOCS])
def test_tables_are_not_split(path):
    assert broken_rows(open(path, encoding="utf-8").read()) == []
