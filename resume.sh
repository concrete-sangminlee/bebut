#!/bin/bash
# 중단된 사전학습을 재개한다. checkpoints/<config>/latest.pt에서 이어지며,
# annealing 시작 지점을 지난 상태라면 재개 즉시 고품질 데이터로 전환된다.
#
# 사용: ./resume.sh [config] [shard-dir]
set -u
cd "$(dirname "$0")"   # 저장소 위치에 의존하지 않는다

CONFIG="${1:-base_1b}"
SHARD_DIR="${2:-data/shards_26b}"
CKPT="checkpoints/$CONFIG/latest.pt"
PY="${PY:-.venv/bin/python}"

if pgrep -f "[t]rain.py --config $CONFIG" > /dev/null; then
  echo "이미 학습이 돌고 있습니다. 중복 실행하지 않습니다."
  exit 1
fi
# 감시 스크립트가 재시도 대기 중(sleep)이면 train.py는 없지만 곧 다시 띄운다 — 예전엔 이 경우를
# 못 보고 감시를 하나 더 띄워, 같은 latest.pt로 train.py 두 개가 돌았다
LOCK="checkpoints/$CONFIG/.run_training.lock"  # run_training.sh가 도는 동안 잡고 있는 잠금
if { [ -e "$LOCK" ] && ! flock -n "$LOCK" true; } || pgrep -f "[r]un_training.sh $CONFIG" > /dev/null; then
  echo "학습 감시(run_training.sh $CONFIG)가 이미 떠 있습니다 (재시도 대기 중일 수 있음). 중복 실행하지 않습니다."
  exit 1
fi
if [ ! -f "$CKPT" ]; then
  echo "체크포인트가 없습니다: $CKPT"
  exit 1
fi

read -r step max <<EOPY
$("$PY" - "$CONFIG" "$CKPT" <<'PY'
import importlib, sys, torch
config, path = sys.argv[1], sys.argv[2]
# mmap: step 하나 읽자고 옵티마이저 상태까지(1.2B면 14GB) 메모리에 올리지 않는다. weights_only: pickle 코드 실행 없음
step = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["step"]
print(step, importlib.import_module(f"configs.{config}").train["max_steps"])
PY
)
EOPY

if [ -z "${step:-}" ]; then
  echo "체크포인트에서 step을 읽지 못했습니다: $CKPT"
  exit 1
fi
if [ "$step" -ge "$((max - 1))" ]; then
  # 실수로 완료된 학습을 다시 띄우면 로그만 지저분해진다
  echo "이미 완료된 학습입니다 (step $step / max_steps $max). 재개할 것이 없습니다."
  exit 0
fi

echo "체크포인트 step $step 에서 재개합니다 (다음 step: $((step + 1)), 목표 $max)"
nohup ./run_training.sh "$CONFIG" "$SHARD_DIR" > supervisor.log 2>&1 &
sleep 5
# watch_milestones.sh가 잠금으로 중복을 막는다 (이미 떠 있으면 바로 끝난다)
nohup ./watch_milestones.sh "$CONFIG" > watch_milestones.log 2>&1 &
sleep 3
echo "학습 감시 $(pgrep -fc '[r]un_training.sh')개 / 마일스톤 감시 $(pgrep -fc '[w]atch_milestones')개 기동"
echo "첫 진행 로그는 torch.compile 워밍업 때문에 20분쯤 뒤에 나옵니다."
