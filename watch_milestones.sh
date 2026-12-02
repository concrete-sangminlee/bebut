#!/bin/bash
# 새 스냅샷(step_*.pt)이 생기면 평가한다. eval_milestones.py가 이미 평가한 step은 건너뛰고
# (읽지 못하는 스냅샷도 건너뛰고 다음에 다시 본다) 할 일이 없으면 바로 끝나므로 매시간 그냥
# 부른다 — 예전엔 스냅샷 수와 milestones.csv 행 수를 비교해서, 중복 행이 한 번 생기면 새
# 스냅샷을 영영 감지하지 못했다. CPU 전용이라 GPU 학습과 무관.
#
# 과제당 500문항: 150문항(95% 구간 ±8%p)으로는 단계 사이의 변화를 읽을 수 없었다 (RESULTS §1).
# 500문항이면 ±4.4%p. 1.2B · CPU 16스레드에서 스냅샷 하나에 1시간 남짓 걸린다. 문항별 정오는
# milestones.json에 남는다 — 두 step은 compare_evals.py로 같은 문항끼리 짝 비교한다.
#
# 사용: ./watch_milestones.sh [config]
cd "$(dirname "$0")"   # 저장소 위치에 의존하지 않는다
CONFIG="${1:-base_1b}"
PY="${PY:-.venv/bin/python}"
mkdir -p "checkpoints/$CONFIG"
# 같은 config의 감시는 하나만. 예전엔 resume.sh가 명령줄("watch_milestones.sh base_1b")로 찾아서, 문서대로
# 인자 없이 띄운 감시를 못 보고 하나 더 띄웠다 — 둘이 같은 스냅샷을 16스레드씩 평가해 milestones.csv에
# 같은 행을 두 번 썼다
exec 9>"checkpoints/$CONFIG/.watch_milestones.lock"
if ! flock -n 9; then
  echo "watch_milestones.sh $CONFIG 가 이미 실행 중입니다." >&2
  exit 0
fi
while true; do
  if ls "checkpoints/$CONFIG"/step_*.pt > /dev/null 2>&1; then
    echo "[$(date +%F\ %T)] 스냅샷 확인"
    EVAL_THREADS=16 "$PY" eval_milestones.py --config "$CONFIG" --limit 500 --shots 2 \
      >> milestones.log 2>&1
  fi
  sleep 3600
done
