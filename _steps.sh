# remeasure.sh · experiments.sh가 함께 쓰는 단계 실행기 (source 해서 쓴다).
#   step <이름> <결과 파일> <필요한 파일...> -- <명령...>
# 결과 파일이 이미 있으면 건너뛰고(이어서 하기), 필요한 파일(체크포인트)이 없으면 건너뛴 단계로 모으고,
# 명령이 실패하면 실패한 단계로 모은다 — 한 단계가 막혀도 나머지는 계속한다. DRY_RUN이면 명령만 출력.
# 부르는 쪽이 SKIPPED=() · FAILED=()를 만들고, 끝에 finish로 모아 알린다.

show() {  # 명령을 읽기 좋게 출력한다 (공백이 든 인자만 따옴표로)
  local a
  printf ' '
  for a in "$@"; do
    case "$a" in
      *" "*) printf ' "%s"' "$a" ;;
      *) printf ' %s' "$a" ;;
    esac
  done
  echo
}

step() {
  local name="$1" out="$2" missing=()
  shift 2
  while [ "$1" != "--" ]; do
    [ -f "$1" ] || missing+=("$1")
    shift
  done
  shift
  if [ -s "$out" ]; then
    echo "[건너뜀] $name — $out 이 이미 있다"
    return 0
  fi
  echo
  echo "[$(date +%F\ %T)] $name"
  show "$@"
  [ -n "${DRY_RUN:-}" ] && return 0
  if [ ${#missing[@]} -gt 0 ]; then
    echo "  체크포인트가 없어 건너뛴다: ${missing[*]}"
    SKIPPED+=("$name")
    return 0
  fi
  "$@" || FAILED+=("$name")
}

compare() {  # compare <A 결과 파일> <B 결과 파일> <A 라벨> <B 라벨> — 같은 문항끼리 짝 비교 (McNemar)
  { [ -s "$1" ] && [ -s "$2" ]; } || [ -n "${DRY_RUN:-}" ] || return 0
  local files=("$1")
  [ "$1" != "$2" ] && files+=("$2")
  echo
  show "$PY" compare_evals.py "${files[@]}" --a "$3" --b "$4"
  [ -n "${DRY_RUN:-}" ] && return 0
  "$PY" compare_evals.py "${files[@]}" --a "$3" --b "$4" || FAILED+=("비교: $3 → $4")
}

finish() {  # finish <끝 메시지> — 건너뛴 · 실패한 단계를 알리고, 실패가 있으면 1로 끝난다
  echo
  [ ${#SKIPPED[@]} -gt 0 ] && printf '건너뛴 단계: %s\n' "${SKIPPED[@]}"
  if [ ${#FAILED[@]} -gt 0 ]; then
    printf '실패한 단계: %s\n' "${FAILED[@]}"
    exit 1
  fi
  echo "$1"
}
