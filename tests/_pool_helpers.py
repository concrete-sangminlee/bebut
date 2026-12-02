"""워커 프로세스에서 실행할 함수 — 피클로 넘겨야 해서 테스트 파일 밖의 모듈 수준에 둔다."""

import os


def square(x):
    return x * x


def die_on_three(x):
    if x == 3:
        os._exit(1)  # OOM killer에 죽은 워커처럼 — 예외도 정리도 없이
    return x


def bad_init():
    raise RuntimeError("초기화 실패")
