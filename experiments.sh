#!/bin/bash
# 학습이 필요한 남은 실험(docs/RESULTS.md §6)을 순서대로 돌린다 — 평가만 하는 remeasure.sh의 짝.
#
#   1. 산술 데이터    자리별 풀이 대화 2만 개 (평가셋과 조합이 겹치면 실패)        → data/math_sft.jsonl
#   2. 산술 SFT      기준 SFT와 같은 설정 + 산술 데이터                           → checkpoints/math/sft_1b/latest.pt
#   3. 계산기 데이터  계산기 주석(<<식=결과>>) 풀이 2만 개, 큰 수 30%              → data/math_sft_calc.jsonl
#   4. 계산기 SFT    기준 SFT와 같은 설정 + 계산기 데이터                          → checkpoints/calc/sft_1b/latest.pt
#   5. 산술 평가     산술 평가셋 200문항: 기준 · 산술, 그리고 계산기(도구 켬)      → logs/sft_eval_math{,_calc}.json
#   6. 큰 수 평가    큰 수 평가셋 200문항: 같은 세 모델                           → logs/sft_eval_big{,_calc}.json
#   7. 오염 재검사   CONTAMINATION=1일 때만 — 원본 106GB를 내려받는다(4코어 3~4시간) → logs/contamination_v2.json
#   8. 반복 억제     기준 SFT를 대화 문항으로, --repetition-penalty 1.0 · 1.1         → logs/sft_eval_rep{,11}.json
#   9. DPO          DPO_DATA(선호 쌍)를 줄 때만 — 기준 SFT에서 시작                → checkpoints/dpo/dpo_1b/latest.pt
#  10. DPO 평가     대화 문항 + KOBEST: 기준 SFT · DPO                             → logs/sft_eval_dpo.json
#   끝으로 기준 → 산술, 기준 → 계산기, 억제 없음 → 억제 1.1, 기준 → DPO를 같은 문항끼리 짝 비교(McNemar)해
#   차이가 표본 오차보다 큰지 출력한다.
#
# 1.2B SFT는 하나에 약 5.5시간(GPU 한 장)이다. 결과가 이미 있는 단계는 건너뛰고, 학습이 중간에 끊겼으면
# (resume.pt가 남아 있으면) 다시 부를 때 이어서 학습한다. 한 단계가 실패해도 나머지는 계속하고 끝에 모아 알린다.
#
# 사용: ./experiments.sh                     # 학습·평가 전부
#       CONTAMINATION=1 ./experiments.sh     # 오염 재검사까지
#       DPO_DATA=prefs.jsonl ./experiments.sh  # DPO까지 (hf:<dataset>[:<split>]도 된다 — dpo.py 참고)
#       DRY_RUN=1 ./experiments.sh           # 돌릴 명령만 출력
# 환경변수: PY, DEVICE(auto), OUT(logs), BASE(사전학습 체크포인트), SFT(비교 기준 SFT 모델), SFT_CONFIG(sft_1b),
#          N(학습 대화 수, 20000), DATA_DIR(data), MATH_DIR(checkpoints/math), CALC_DIR(checkpoints/calc),
#          TOKENIZER, SFT_DATA(sft.py --data — 기본은 KoAlpaca + KULLM v2), MATH_Q · BIG_Q · CHAT_Q(평가셋), MAX_NEW,
#          DPO_DATA, DPO_CONFIG(dpo_1b), DPO_DIR(checkpoints/dpo), SKIP_KOBEST(1이면 DPO 평가에서 KOBEST를 뺀다)
set -u
cd "$(dirname "$0")"

PY="${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python)}"
DEVICE="${DEVICE:-auto}"
OUT="${OUT:-logs}"
BASE="${BASE:-checkpoints/base_1b/latest.pt}"
SFT="${SFT:-checkpoints/sft_1b/latest.pt}"
SFT_CONFIG="${SFT_CONFIG:-sft_1b}"
N="${N:-20000}"
DATA_DIR="${DATA_DIR:-data}"
MATH_DIR="${MATH_DIR:-checkpoints/math}"
CALC_DIR="${CALC_DIR:-checkpoints/calc}"
TOKENIZER="${TOKENIZER:-tokenizer/tokenizer.json}"
MATH_Q="${MATH_Q:-evals/math_heldout_ko.json}"
BIG_Q="${BIG_Q:-evals/math_big_heldout_ko.json}"
CHAT_Q="${CHAT_Q:-evals/heldout_ko.json}"
DPO_CONFIG="${DPO_CONFIG:-dpo_1b}"
DPO_DIR="${DPO_DIR:-checkpoints/dpo}"
DPO="$DPO_DIR/$DPO_CONFIG/latest.pt"
MATH_DATA="$DATA_DIR/math_sft.jsonl"
CALC_DATA="$DATA_DIR/math_sft_calc.jsonl"
MATH="$MATH_DIR/$SFT_CONFIG/latest.pt"
CALC="$CALC_DIR/$SFT_CONFIG/latest.pt"
SFT_DATA_ARGS=()
[ -n "${SFT_DATA:-}" ] && SFT_DATA_ARGS=(--data "$SFT_DATA")
EVAL_ARGS=(--tokenizer "$TOKENIZER" --skip-kobest --device "$DEVICE")
[ -n "${MAX_NEW:-}" ] && EVAL_ARGS+=(--max-new "$MAX_NEW")
mkdir -p "$OUT" "$DATA_DIR"

SKIPPED=()
FAILED=()
# shellcheck source=_steps.sh
source ./_steps.sh   # show · step · compare · finish

# 데이터: 평가셋 두 개와 (연산, 피연산자) 조합이 하나라도 겹치면 쓰지 않는다 (평가가 기억을 재게 된다)
step "1. 산술 데이터" "$MATH_DATA" -- \
  "$PY" -m data.make_math_sft --n "$N" --out "$MATH_DATA" --test-out /dev/null \
  --check-heldout "$MATH_Q" "$BIG_Q"

# train <이름> <출력 폴더> <설정> <시작 체크포인트> <필요한 파일> -- <스크립트와 인자...> — sft.py · dpo.py 공통.
# 끝난 학습(latest.pt만 있고 resume.pt는 없음)은 건너뛰고, 끊긴 학습(resume.pt가 있음)은 --base 대신 --resume으로
# 같은 데이터 인자를 주어 이어 간다 (두 스크립트 모두 resume.pt가 남았는데 --base를 받으면 거절한다)
train() {
  local name="$1" root="$2" config="$3" dir="$2/$3" start=(--base "$4") need="$4" data="$5"
  shift 6
  if [ -f "$dir/resume.pt" ]; then
    start=(--resume "$dir/resume.pt")
    need="$dir/resume.pt"
    echo
    echo "$name: $dir/resume.pt가 있다 — 끊긴 학습을 이어 간다"
  fi
  local out="$dir/latest.pt"
  [ -f "$dir/resume.pt" ] && out="$dir/.not-done"   # latest.pt는 학습 중에도 저장된다 — 끝난 것이 아니다
  step "$name" "$out" "$need" ${data:+"$data"} -- \
    "$PY" "$@" "${start[@]}" --config "$config" --tokenizer "$TOKENIZER" --out-dir "$root" --device "$DEVICE"
}
sft_train() {  # sft_train <이름> <출력 폴더> <추가 데이터>
  train "$1" "$2" "$SFT_CONFIG" "$BASE" "$3" -- \
    sft.py ${SFT_DATA_ARGS[@]+"${SFT_DATA_ARGS[@]}"} --extra-data "$3"
}

sft_train "2. 산술 SFT" "$MATH_DIR" "$MATH_DATA"

step "3. 계산기 데이터" "$CALC_DATA" -- \
  "$PY" -m data.make_math_sft --calc --big-ratio 0.3 --n "$N" --out "$CALC_DATA" --test-out /dev/null \
  --check-heldout "$MATH_Q" "$BIG_Q"

sft_train "4. 계산기 SFT" "$CALC_DIR" "$CALC_DATA"

# 끝난 학습의 모델만 평가한다 — resume.pt가 남아 있으면 latest.pt는 학습 중간의 것이라(학습 단계가 실패했거나
# --stop-after) 없는 파일을 요구해 평가를 건너뛰게 한다. 예전엔 중간 모델을 평가한 결과가 남아, 학습을 마저 끝낸
# 뒤에도 '이미 있다'로 건너뛰었다
ready() {  # ready <출력 폴더> [설정] — 평가에 쓸 체크포인트 경로 (학습이 덜 끝났으면 없는 경로)
  local dir="$1/${2:-$SFT_CONFIG}"
  if [ -f "$dir/resume.pt" ]; then
    echo "$dir/학습이-덜-끝남(resume.pt가-남아-있다)"
  else
    echo "$dir/latest.pt"
  fi
}
# 평가한 뒤에 모델이 바뀌었으면(이어서 학습을 끝냈다) 그 결과는 옛것이다 — 치워 두고 다시 잰다
drop_stale() {  # drop_stale <결과 파일> <모델...>
  local out="$1" m
  shift
  [ -s "$out" ] || return 0
  for m in "$@"; do
    if [ -f "$m" ] && [ "$m" -nt "$out" ]; then
      echo "[다시 잰다] $out — $m 이 그 뒤에 바뀌었다 (옛 결과는 $out.stale)"
      [ -n "${DRY_RUN:-}" ] || mv "$out" "$out.stale"
      return 0
    fi
  done
}
MATH_READY="$(ready "$MATH_DIR")"
CALC_READY="$(ready "$CALC_DIR")"

# 평가: 계산기 모델만 도구를 켜고 따로 잰다 (sft_eval.py의 --calc는 파일 안의 모든 모델에 걸린다).
# 문항이 같으므로 파일이 달라도 짝 비교가 된다
for set in "5. 산술 평가:math:$MATH_Q" "6. 큰 수 평가:big:$BIG_Q"; do
  IFS=: read -r name tag q <<< "$set"
  drop_stale "$OUT/sft_eval_$tag.json" "$SFT" "$MATH"
  drop_stale "$OUT/sft_eval_${tag}_calc.json" "$CALC"
  step "$name — 기준 · 산술" "$OUT/sft_eval_$tag.json" "$SFT" "$MATH_READY" -- \
    "$PY" sft_eval.py --questions "$q" "${EVAL_ARGS[@]}" --models "기준=$SFT" "산술=$MATH" \
    --out "$OUT/sft_eval_$tag.json" --answers-out "$OUT/sft_eval_${tag}_answers.md"
  step "$name — 계산기" "$OUT/sft_eval_${tag}_calc.json" "$CALC_READY" -- \
    "$PY" sft_eval.py --questions "$q" "${EVAL_ARGS[@]}" --calc --models "계산기=$CALC" \
    --out "$OUT/sft_eval_${tag}_calc.json" --answers-out "$OUT/sft_eval_${tag}_calc_answers.md"
done

if [ -n "${CONTAMINATION:-}" ]; then
  # 새 방식(띄어쓰기를 뺀 24글자 조각) — 오염 id는 따로 써 두고, 확인한 뒤 evals/contaminated_ids.json을 바꾼다
  step "7. 오염 재검사" "$OUT/contamination_v2.json" -- \
    "$PY" -m evals.contamination --train koalpaca kullm textbooks wiki namuwiki web \
    --out "$OUT/contamination_v2.json" --out-ids "$OUT/contaminated_ids_v2.json"
else
  echo
  echo "[건너뜀] 7. 오염 재검사 — CONTAMINATION=1일 때만 (원본 106GB를 내려받는다)"
fi

# 반복 억제: 같은 모델 · 같은 문항, 생성 때 이미 나온 토큰의 점수만 깎는다 (sft_eval.py --repetition-penalty).
# 억제는 파일 안의 모든 모델에 걸리므로 두 파일로 나눠 재고, 라벨을 달리해 짝 비교한다
CHAT_ARGS=(--questions "$CHAT_Q" --exclude-ids evals/contaminated_ids.json --tokenizer "$TOKENIZER" --device "$DEVICE")
[ -n "${MAX_NEW:-}" ] && CHAT_ARGS+=(--max-new "$MAX_NEW")
for set in "억제 없음:1.0:rep" "억제 1.1:1.1:rep11"; do
  IFS=: read -r label rp tag <<< "$set"
  drop_stale "$OUT/sft_eval_$tag.json" "$SFT"
  step "8. 반복 억제 — $label" "$OUT/sft_eval_$tag.json" "$SFT" -- \
    "$PY" sft_eval.py "${CHAT_ARGS[@]}" --skip-kobest --repetition-penalty "$rp" --models "$label=$SFT" \
    --out "$OUT/sft_eval_$tag.json" --answers-out "$OUT/sft_eval_${tag}_answers.md"
done

# DPO: 선호 쌍 데이터는 저장소에 없다 — 주었을 때만 (기준 SFT에서 시작, 1.2B 기준 dpo_1b 설정)
if [ -n "${DPO_DATA:-}" ]; then
  dpo_data_file=""
  case "$DPO_DATA" in hf:*) ;; *) dpo_data_file="$DPO_DATA" ;; esac   # 내려받는 데이터셋은 미리 볼 파일이 없다
  train "9. DPO" "$DPO_DIR" "$DPO_CONFIG" "$SFT" "$dpo_data_file" -- dpo.py --data "$DPO_DATA"
  DPO_READY="$(ready "$DPO_DIR" "$DPO_CONFIG")"
  DPO_EVAL_ARGS=("${CHAT_ARGS[@]}")
  [ -n "${SKIP_KOBEST:-}" ] && DPO_EVAL_ARGS+=(--skip-kobest)
  drop_stale "$OUT/sft_eval_dpo.json" "$SFT" "$DPO"
  step "10. DPO 평가" "$OUT/sft_eval_dpo.json" "$SFT" "$DPO_READY" -- \
    "$PY" sft_eval.py "${DPO_EVAL_ARGS[@]}" --models "기준=$SFT" "DPO=$DPO" \
    --out "$OUT/sft_eval_dpo.json" --answers-out "$OUT/sft_eval_dpo_answers.md"
else
  echo
  echo "[건너뜀] 9 · 10. DPO — DPO_DATA(선호 쌍 JSONL 또는 hf:<dataset>)를 줄 때만"
fi

for tag in math big; do
  compare "$OUT/sft_eval_$tag.json" "$OUT/sft_eval_$tag.json" "기준" "산술"
  compare "$OUT/sft_eval_$tag.json" "$OUT/sft_eval_${tag}_calc.json" "기준" "계산기"
done

compare "$OUT/sft_eval_rep.json" "$OUT/sft_eval_rep11.json" "억제 없음" "억제 1.1"
[ -n "${DPO_DATA:-}" ] && compare "$OUT/sft_eval_dpo.json" "$OUT/sft_eval_dpo.json" "기준" "DPO"

finish "끝. 결과는 $OUT/ 아래에 있다 — \`$PY report.py --logs $OUT\`가 docs/RESULTS.md에 옮길 표를 만든다."
