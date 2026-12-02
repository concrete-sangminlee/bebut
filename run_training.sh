#!/bin/bash
# 장기 학습 감시 스크립트.
#
# 43일짜리 학습은 일시적 OOM(같은 GPU의 다른 프로세스), 네트워크 끊김, 드라이버
# 하이컵 등으로 죽을 수 있다. 그때마다 사람이 붙어 있을 수 없으므로, 죽으면
# 마지막 체크포인트에서 자동으로 이어받는다.
#
# 사용: ./run_training.sh <config> <shard-dir>
set -u

CONFIG="${1:-base_1b}"
SHARD_DIR="${2:-data/shards_26b}"
CKPT="checkpoints/$CONFIG/latest.pt"
LOG="train_$CONFIG.log"
PY="${PY:-.venv/bin/python}"
MAX_RETRIES="${MAX_RETRIES:-200}"
RETRY_WAIT="${RETRY_WAIT:-120}"
# 시작하자마자 죽는 경우(대개 다른 프로세스가 GPU를 점유해 OOM)는 바로 재시도해봐야
# 똑같이 죽는다. 연속 즉시 실패가 쌓이면 대기 시간을 늘려 GPU가 비기를 기다린다.
FASTFAIL_SEC="${FASTFAIL_SEC:-600}"
FASTFAIL_BACKOFF="${FASTFAIL_BACKOFF:-1800}"

cd "$(dirname "$0")"
mkdir -p "checkpoints/$CONFIG"
# 같은 config의 감시는 하나만 — 인자 없이 띄운 것과 base_1b로 띄운 것도 같은 잠금을 쓴다.
# 예전엔 pgrep으로 명령줄을 비교해 띄운 방식에 따라 놓쳤고, 같은 latest.pt로 학습 둘이 돌 수 있었다
exec 9>"checkpoints/$CONFIG/.run_training.lock"
if ! flock -n 9; then
    echo "run_training.sh $CONFIG 가 이미 실행 중입니다." >&2
    exit 1
fi
# 재시도로 고쳐지지 않는 실수는 시작 전에 잡는다 — 예전엔 config 이름 오타나 .venv가 없어도
# 200번 재시도(약 4일)를 조용히 한 뒤에야 끝났다
if ! "$PY" -c "import importlib, sys; importlib.import_module('configs.' + sys.argv[1])" "$CONFIG" 2>> "$LOG"; then
    echo "실행할 수 없습니다: $PY 로 configs.$CONFIG 를 읽지 못했습니다 ($LOG 참고)" | tee -a "$LOG" >&2
    exit 2
fi
if [ ! -d "$SHARD_DIR" ]; then
    echo "shard 폴더가 없습니다: $SHARD_DIR" | tee -a "$LOG" >&2
    exit 2
fi
# 메모리 단편화 완화 — 같은 GPU를 다른 프로세스와 공유할 때 도움이 된다
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

fastfails=0
for attempt in $(seq 0 $MAX_RETRIES); do
    started=$(date +%s)
    if [ -f "$CKPT" ]; then
        echo "=== [$(date '+%F %T')] 재개 (시도 $attempt) ===" >> "$LOG"
        "$PY" train.py --config "$CONFIG" --shard-dir "$SHARD_DIR" --resume "$CKPT" >> "$LOG" 2>&1
    else
        echo "=== [$(date '+%F %T')] 시작 ===" >> "$LOG"
        "$PY" train.py --config "$CONFIG" --shard-dir "$SHARD_DIR" >> "$LOG" 2>&1
    fi
    code=$?

    if [ $code -eq 0 ]; then
        echo "=== [$(date '+%F %T')] 정상 종료 ===" >> "$LOG"
        exit 0
    fi
    if [ $code -eq 3 ]; then
        # train.py가 비정상(NaN/inf) step이 연속돼 멈췄다. 연속 횟수는 체크포인트에 저장되므로 같은
        # 체크포인트에서 다시 띄우면 같은 자리에서 또 멈춘다 — 재시도로 GPU를 태우지 말고 사람을 부른다
        echo "=== [$(date '+%F %T')] 비정상 step 연속으로 중단(코드 3) — 재시도하지 않는다." \
             "학습률·데이터를 확인한 뒤 다시 띄울 것 ===" >> "$LOG"
        exit 3
    fi
    if [ $code -eq 2 ] || [ $code -eq 126 ] || [ $code -eq 127 ]; then
        # 2: 인자 오류(argparse), 126/127: 실행 파일 문제 — 다시 해도 같다
        echo "=== [$(date '+%F %T')] 재시도로 고칠 수 없는 종료(코드 $code) — 중단 ===" >> "$LOG"
        exit $code
    fi

    ran=$(( $(date +%s) - started ))
    if [ $ran -lt $FASTFAIL_SEC ]; then
        fastfails=$((fastfails + 1))
    else
        fastfails=0
    fi

    if [ $fastfails -ge 3 ]; then
        echo "=== [$(date '+%F %T')] 비정상 종료(코드 $code, ${ran}초 만에). 즉시 실패 ${fastfails}회 연속 —" \
             "GPU 여유를 기다리며 ${FASTFAIL_BACKOFF}초 대기 ===" >> "$LOG"
        nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> "$LOG" 2>&1
        sleep $FASTFAIL_BACKOFF
    else
        echo "=== [$(date '+%F %T')] 비정상 종료(코드 $code, ${ran}초 만에), ${RETRY_WAIT}초 후 재시도 ===" >> "$LOG"
        sleep $RETRY_WAIT
    fi
done

echo "=== [$(date '+%F %T')] 재시도 한도 초과, 중단 ===" >> "$LOG"
exit 1
