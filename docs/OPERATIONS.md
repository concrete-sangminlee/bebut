# 운영 가이드 — 장기 학습을 무인으로 버티기

1.2B 사전학습은 GPU 한 장으로 약 6주가 걸렸고, 그 사이 정전·GPU 경합·네트워크 단절을
겪었습니다. 이 문서는 그걸 버티기 위해 만든 장치들과 실제 운영 절차입니다.

## 실행과 재개

```bash
./run_training.sh base_1b data/shards_26b    # 사전학습 (감시 포함)
./watch_milestones.sh &                       # 스냅샷 생길 때마다 자동 평가 (CPU)
./resume.sh                                   # 중단된 학습 재개 (latest.pt에서)
```

`run_training.sh`는 학습이 비정상 종료하면 **마지막 체크포인트에서 자동 재개**합니다
(최대 200회). 10분 안에 죽는 일이 3번 연속되면 30분 대기하며 `nvidia-smi` 결과를
로그에 남깁니다 — GPU가 점유된 상태에서 무의미한 재시도를 반복하지 않기 위해서입니다.
단, **종료 코드 3**(비정상 step 연속, 아래)이면 재시도하지 않고 멈춥니다. 재시도로 고쳐지지 않는
실수도 바로 멈춥니다: 시작 전에 `configs.<config>`를 읽고 shard 폴더가 있는지 확인하며(코드 2), 인자
오류(2)나 실행 파일 문제(126·127)로 끝나면 재시도하지 않습니다 — 예전엔 config 이름 오타나 `.venv`가
없어도 200번(약 4일) 조용히 재시도했습니다. 파이썬 경로는 `PY=...`로 바꿀 수 있습니다(기본 `.venv/bin/python`).

`run_training.sh`와 `watch_milestones.sh`는 config마다 하나만 돕니다(`checkpoints/<config>/.*.lock`을
`flock`으로 잡는다). 예전엔 `resume.sh`가 명령줄 문자열로 감시를 찾아, 문서대로 인자 없이 띄운
`./watch_milestones.sh &`를 못 보고 하나 더 띄웠습니다 — 둘이 같은 스냅샷을 평가해 `milestones.csv`에
같은 행이 두 번 들어갔습니다. 이제 두 번째 실행은 "이미 실행 중"을 찍고 바로 끝납니다.

체크포인트는 `weights_only=True`(텐서·기본 자료형만)로 읽습니다. 받은 `.pt`에 다른 객체가 있으면
읽지 않습니다 — 열면 그 안의 코드가 실행될 수 있어서입니다. 직접 만든 파일이 확실할 때만
`BEBUT_UNSAFE_LOAD=1`로 엽니다.

`train.py`는 `--resume` 없이 이미 `latest.pt`가 있는 폴더에서 시작하지 않습니다. 예전엔 `--resume`을
빠뜨리면 시작하자마자 `metrics.csv`를 비우고 첫 저장 때 `latest.pt`를 덮어써, 몇 주짜리 학습의 재개
지점과 loss 기록이 사라졌습니다.

## 체크포인트 설계

학습 재개가 매끄러우려면 세 가지가 모두 저장돼야 합니다.

```
model        가중치
optimizer    AdamW momentum·variance   ← 없으면 재개 시 loss가 튄다
train_loader (seed, mode, pos, step)   ← 데이터 순서 재현
bad_steps    비정상 step 연속 횟수     ← 재시작해도 이어서 센다
trajectory   학습률·weight decay 등    ← 재개할 때 지금 설정과 비교
data         토큰 수·shard 수          ← 재개할 때 지금 데이터와 비교
```

데이터 순서는 이 상태만으로 정해집니다. epoch 모드(새 학습 기본값)는 `pos`(지금까지 읽은 윈도우 수)로,
예전 random 모드는 `step`(마이크로배치 수)으로 위치를 찾습니다. 문제 있는 데이터 구간을 건너뛰려면 epoch
모드에선 `pos`를, random 모드에선 `step`을 늘립니다 — epoch 모드에서 `step`만 바꾸면 아무 일도
일어나지 않습니다.

**재개할 때 설정과 데이터를 확인합니다.** 저장할 때와 학습률·warmup·weight decay·grad clip·시드·샘플링
방식·문맥 길이·step당 토큰 수가 다르거나, 데이터(토큰 수·shard 수)가 다르면 시작하지 않습니다. epoch
모드의 위치는 데이터 순열 안의 자리라 데이터가 바뀌면 엉뚱한 곳을 가리키고, 옵티마이저 상태에는 저장 때의
weight decay가 들어 있어 설정을 바꿔도 예전 값이 쓰였습니다. 의도한 변경이면 `--allow-config-change`
(이때 weight decay는 설정 값으로 바꿉니다). `batch_size`와 `grad_accum`은 곱이 같으면 바꿔도 됩니다.
`max_steps`는 늘려 이을 수 있지만, 그러면 annealing 시작점이 decay 시작(max_steps의 80%)과 어긋나므로
경고합니다 — `anneal_from_step`도 같이 맞추세요. annealing 데이터는 학습을 시작할 때 미리 열어 보므로,
경로 오타나 덜 만든 데이터가 몇 주 뒤 전환 step에서야 드러나지 않습니다.

`metrics.csv`의 `val_loss`는 학습 내내 웹 데이터의 val로 잽니다. annealing 뒤에는 고품질 데이터의 val을
`val_loss_anneal` 열에 따로 남깁니다 — 예전엔 전환 순간 같은 열이 다른 val로 바뀌어 곡선이 데이터가 바뀐
자리에서 꺾였고, decay 구간의 웹 분포 성능 변화가 보이지 않았습니다.

**annealing 구간의 재개**는 따로 주의가 필요했습니다. 체크포인트의 로더 상태는 저장 당시
쓰던 로더(annealing 이후면 고품질 데이터 로더)의 것인데, 예전 코드는 재개 직후 annealing
로더를 새로 만들면서 위치를 step 번호로 덮어써 데이터 스트림을 되감았습니다. 지금은 마지막
step이 `anneal_from_step` 이상이면 annealing 로더를 만들고 저장된 위치를 그대로 복원합니다.
`tests/test_train_e2e.py`가 "중단 없이 학습"과 "annealing 앞뒤에서 두 번 끊고 재개"의 최종
가중치가 비트 단위로 같은지 검사합니다.

**데이터 샘플링 방식**은 새 학습부터 `epoch`(겹치지 않는 윈도우를 에폭마다 섞어 모든 토큰을
한 번씩)이 기본입니다. 예전 체크포인트는 상태에 `mode`가 없어서 자동으로 `random`(복원추출)
그대로 재개됩니다. 설정에서 `sampling="random"`으로 예전 방식을 고를 수도 있습니다.

**비정상 step**: loss나 gradient norm이 NaN/inf면 그 step의 업데이트만 건너뛰고 경고를
남깁니다. 5번 연속이면 종료 코드 3으로 끝나고, 감시 스크립트는 재시도하지 않습니다. 연속 횟수는
체크포인트에 저장돼 재시작해도 이어서 셉니다 — 예전엔 재시작마다 0부터 세어, 같은 자리에서 계속 터지는
고장이면 저장 주기에 따라 같은 자리에서 끝없이 재시도하거나(GPU 시간만 소모), 가중치가 멈춘 채 데이터만
넘기다 "학습 완료"로 끝났습니다. 이때는 학습률과 그 구간의 데이터를 확인한 뒤, 필요하면 위처럼 `pos`를
늘려 문제 구간을 건너뛰고 다시 띄웁니다.
`metrics.csv`에는 step마다 `grad_norm`, 10 step마다 `tokens_per_sec`이 기록됩니다
(예전 형식의 파일에 이어 쓸 때는 예전 열만 씁니다).

**저장은 원자적으로** 합니다. 14GB 파일을 직접 덮어쓰면 저장 중 전원이 끊겼을 때
체크포인트가 깨져 학습 전체를 잃습니다. 임시 파일에 쓰고, 디스크에 내린(`fsync`) 뒤 `os.replace`로
이름만 바꿉니다 — rename만으로는 프로세스가 죽는 경우만 막고, 전원이 끊기면 이름 바꾸기가 데이터보다
먼저 디스크에 남을 수 있습니다(예전엔 `fsync`가 없었다). 스냅샷(`step_*.pt`)은 `latest.pt`의 **복사본**입니다.
예전엔 하드링크라, 마지막 step이나 `--stop-after` 뒤에 `cp step_016000.pt latest.pt`처럼 `latest.pt`를
제자리에 덮어써 되돌리면 같은 파일인 최종·annealing 직전 스냅샷까지 바뀌었습니다.

실제로 이 설계 덕분에 2주간 중단했다가 재개했을 때 loss가 중단 시점과 같은 수준에서
그대로 이어졌습니다.

## 손실 없이 멈추기

가장 간단한 방법은 `--stop-after`입니다. 그 step을 마치면 체크포인트를 저장하고 정상
종료(코드 0)하므로 `run_training.sh`도 재시작하지 않습니다.

```bash
python train.py --config base_1b --shard-dir data/shards_26b \
    --resume checkpoints/base_1b/latest.pt --stop-after 19199
```

annealing 전환 직전 step(`anneal_from_step - 1`)은 `milestone_every`가 설정돼 있으면
자동으로 `step_XXXXXX.pt` 스냅샷이 남습니다. 예전에는 이걸 위해 아래처럼 학습을 멈추고
손으로 복사했습니다.

이미 돌고 있는 학습을 멈춰야 할 때는 **체크포인트 저장 직후**를 노려 멈추면 진행분을 잃지 않습니다.

```bash
# 로그에 해당 step 저장이 찍히면 그때 종료
until grep -q "체크포인트 저장.*(step 19200)" train_base_1b.log; do sleep 120; done
pkill -f run_training.sh    # 감시부터 (안 그러면 자동 재시작됨)
sleep 3; pkill -f train.py
```

`pause_at_19200.sh`가 이 패턴의 실제 예입니다. **감시 스크립트를 먼저 종료**하는 것이
중요합니다.

## SFT · DPO를 끊었다 잇기

SFT(1.2B, 약 5.5시간)와 DPO도 사전학습처럼 중간에서 이어집니다. `save_every` step마다, 에폭이
끝날 때마다 출력 디렉터리에 `resume.pt`(가중치 + 옵티마이저 + 다음에 돌 위치)를 남깁니다.

```bash
python sft.py --config sft_1b --resume checkpoints/sft_1b/resume.pt      # 죽은 자리에서 잇기
python sft.py --base checkpoints/base_1b/latest.pt --config sft_1b --stop-after 3000   # 여기까지만 돌고 GPU 양보
python dpo.py --config dpo_1b --data prefs.jsonl --resume checkpoints/dpo_1b/resume.pt
```

- 이어 붙인 학습의 가중치는 **중단 없이 돈 것과 비트 단위로 같습니다** (에폭 중간·에폭 경계
  모두 `tests/test_sft.py`, `tests/test_dpo.py`가 검사). 배치 순서는 `(seed, epoch)`로만
  정해지므로 위치만 저장하면 됩니다.
- `--resume`에는 `--base`가 필요 없고, **데이터 인자(`--data`, `--extra-data`, `--limit`)와 설정은
  처음과 똑같이** 줘야 합니다. `resume.pt`에 학습 설정과 토큰화된 데이터의 지문(sha256)이 들어
  있어, 다르면 섞인 채 학습하는 대신 시작하지 않습니다 (`save_every`·`log_every`만 바꿀 수 있습니다).
- DPO의 `resume.pt`에는 참조 로그확률도 들어 있어 다시 계산하지 않습니다.
- 출력 폴더에 `resume.pt`가 남아 있으면 `--base`로 새로 시작하지 않고 멈춥니다. 그대로 두면 새 실행이
  첫 저장 전에 죽었을 때 `--resume`이 이전 실행(다른 베이스 모델일 수 있음)을 조용히 이어 가기
  때문입니다. 새로 시작하려면 그 파일을 지우세요. 재개할 때는 어느 모델에서 출발한 학습인지 로그에 찍습니다.
- 비트 단위 일치는 CPU에서 검증한 것입니다. GPU에서는 같은 기계 · 같은 설정이면 대체로 재현되지만,
  cuDNN/행렬 연산의 비결정성까지 보장하지는 않습니다.
- `latest.pt`·`epoch{n}.pt`는 예전처럼 가중치만 담습니다(추론·평가용). 학습이 끝나면 `resume.pt`는
  지웁니다 — 옵티마이저 상태까지 들어 있어 1.2B에서 14GB입니다.

## GPU를 공유할 때

이 GPU는 다른 연구(vLLM 추론 서버 14GB, RAG 파이프라인 15.7GB)와 공유됩니다.
그 워크로드는 예고 없이 뜹니다.

- 학습 VRAM은 **여유를 14GB 이상 남기고** 잡습니다. 배치 4(34.7GB)는 여유가 12GB뿐이라
  다른 작업이 뜰 때마다 OOM 크래시 루프에 빠졌습니다.
- 재개 전 `nvidia-smi --query-compute-apps=pid,used_memory --format=csv`로 확인합니다.
- **남의 프로세스를 죽이지 마세요.** 좀비로 보이는 15GB 프로세스가 실제로는 다른
  연구의 실행 중인 작업이었던 적이 있습니다. 죽이기 전에 `ps -o cmd= -p <pid>`로 확인합니다.

## 학습 중 안전하게 관찰하기

학습이 GPU를 쓰는 동안 평가나 샘플 생성은 **CPU로** 돌립니다.

```bash
CUDA_VISIBLE_DEVICES="" python gen_samples.py                    # 샘플 생성
CUDA_VISIBLE_DEVICES="" python eval_milestones.py --config base_1b --limit 500 --shots 2
```

1.2B 모델 기준 CPU forward는 컨텍스트 1,024토큰에 약 2초입니다. KOBEST 전체 문항은
CPU로 몇 시간 걸리므로 학습 중에는 `--limit`으로 줄이고, 최종 평가만 GPU로 돌립니다.

## 모델 서빙

```bash
python serve.py --ckpt checkpoints/sft_1b/latest.pt --port 8000          # 웹 UI + OpenAI 호환 API
python serve.py --ckpt ... --device cpu                                   # 학습 중엔 CPU로 (느리지만 GPU 무간섭)
```

동시 요청은 한 배치로 생성합니다(continuous batching): 새 요청은 따로 프리필한 뒤, 진행 중인 요청 전부를
한 forward로 한 토큰씩 디코드하고(`model.decode_batch`), 끝난 요청은 바로 빠지고 새 요청은 다음 step에 들어옵니다.
예전엔 락으로 줄을 세워 긴 답 하나가 끝날 때까지 다른 요청은 첫 토큰도 받지 못했습니다. 디코드는 가중치를 읽는
시간이 대부분이라 행이 늘어도 step 시간이 조금만 늘어, 처리량이 동시 요청 수에 따라 늡니다. 한 배치의 최대
크기는 `--cache-slots`(아래)이고, 넘는 요청은 대기열에서 기다립니다.

아래 두 표는 `bench_serve.py`로 잽니다 — 4코어 CPU(Xeon, 공유 가상 머신) · `mid_125m`(126M) · fp32, 무작위 가중치,
두 번 잰 범위입니다. GPU · 1.2B 수치는 `remeasure.sh` 5단계가 만듭니다(아직 없음).

```bash
python bench_serve.py --config mid_125m --device cpu --dtype fp32 --threads 4 --long-prompt 970
```

| 동시 요청 (답 64토큰씩, 프리필 포함) | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| 합계 tok/s | 36~38 | 59~60 | 78~82 | 108~110 |

예전 서버는 몇 개가 오든 한 개일 때의 처리량(36~38)이었습니다.

프리필은 요청마다 따로 하되 한 step에 `--prefill-chunk` 토큰(기본 512)까지만 넣고 디코드 step과 번갈아 합니다
(chunked prefill). 예전엔 긴 프롬프트 전체를 다 넣을 때까지 다른 스트림이 모두 멈췄습니다. 작게 잡을수록 다른
스트림이 덜 끊기고, 대신 그 긴 프롬프트의 첫 토큰이 늦어집니다 — 같은 조건에서 970토큰 프롬프트가 들어올 때
(흐르던 스트림의 평소 토큰 간격 26~36ms):

| `--prefill-chunk` | 0 (안 나눔 = 예전) | 512 (기본) | 256 | 128 |
|---|---|---|---|---|
| 흐르던 스트림의 최대 공백 | 685~717ms | 412~426ms | 300~398ms | 223~234ms |
| 긴 요청의 첫 토큰 | 0.68~0.70초 | 0.77~0.82초 | 0.94~1.03초 | 1.40~1.42초 |

GPU는 프리필이 훨씬 빨라 기본값으로 충분할 것으로 보지만 재 보지 않았습니다. 배치 안에서는 행끼리
행렬곱 크기가 달라 logits가 1e-7 수준으로 달라질 수 있어, greedy는 사실상 같고 seed 샘플링은 드물게 다른 토큰을
고를 수 있습니다(프리픽스 캐시와 같은 수준).

요청 사이에는 KV 캐시를 재사용합니다 — 같은 대화를
이어가는 요청은 기록 전체를 다시 보내지만, 지난 요청과 같은 앞부분은 계산하지 않습니다.
캐시는 대화별로 따로 둡니다(`--cache-slots`, 기본 4 — 1.2B bf16에서 슬롯당 100MB, 처음 쓸 때 잡힘). 생성 중인 요청은 슬롯 하나를 혼자 쓰므로 슬롯 수가 곧 동시 생성 수입니다. 예전엔
하나뿐이라, Open WebUI처럼 턴마다 제목·태그 생성 요청을 따로 보내는 클라이언트에서는 매 턴 기록 전체를
다시 계산했습니다. 캐시를 거친 logits는 전부 다시 계산한 것과 fp32에서도 1e-7 정도 다르므로 greedy 출력은 사실상 같고, seed 샘플링은 드물게(수백 토큰에 한 번꼴) 다른 토큰을 고를 수 있습니다. bf16에선 더 자주 다릅니다. 비트 단위로 같아야 하면(평가 등) `--no-prefix-cache`로 끕니다. 스트리밍 중 클라이언트가 끊으면 그 요청은 배치에서 빠집니다.

```bash
python serve.py --ckpt ... --host 0.0.0.0 --api-key 비밀키              # 외부에 열 때 (BEBUT_API_KEY 환경변수도 된다)
python serve.py --ckpt ... --cors-origin http://localhost:3000           # 다른 출처의 웹 UI를 붙일 때
```

- **인증**: `--api-key`를 주면 `/v1/*`는 `Authorization: Bearer <키>`가 있어야 합니다(openai SDK의
  `api_key`가 그대로 들어갑니다). 웹 UI는 401을 받으면 키를 한 번 묻습니다. 기본값은 `127.0.0.1`에 키 없음입니다.
- **CORS**: 기본은 다른 출처의 브라우저 페이지에 열지 않습니다. 예전엔 `Access-Control-Allow-Origin: *`라
  사용자가 연 아무 웹페이지나 로컬 서버로 생성하고 답을 읽을 수 있었습니다.
- **logprobs · echo**: chat은 `logprobs` · `top_logprobs`, completions는 `logprobs` · `echo`(+ `max_tokens: 0`)와
  토큰 id 목록 프롬프트를 받습니다 — lm-eval-harness의 `local-completions`가 쓰는 형식이라, 내보낸 HF·GGUF
  모델과 같은 하네스로 이 서버를 채점할 수 있습니다. 값은 모델의 원래 분포(온도·필터 적용 전)입니다.
- **계산기**: `--calc`면 대화 응답의 `<<식=`에 계산 결과를 넣고 응답에서는 주석을 숨깁니다(계산기 주석으로 학습한
  모델용, README "다음 단계"). `/health`에 `"calculator": true`로 보입니다. 계산기가 넣은 글자는 모델의 토큰이
  아니라 chat `logprobs`와 함께 쓸 수 없고(400), `/v1/completions`(이어쓰기)에는 쓰지 않습니다. 클라이언트가 다음
  턴에 돌려보내는 답은 주석이 지워진 글이라, 프리픽스 캐시는 첫 주석 자리부터 다시 계산합니다(결과는 같고 속도만 다름).
- **여러 답 (`n`)**: `n`(1~16)개 답을 답마다 따로 요청으로 만들어 한 배치로 생성합니다. `seed`를 주면 i번째 답은
  `seed`+i라 0번 답은 `n`=1 요청과 같습니다. 답마다 캐시 슬롯 하나를 쓰므로 슬롯보다 많으면 나머지는 기다리고,
  다른 대화의 캐시가 밀려날 수 있습니다. 스트리밍이면 청크마다 `index`가 붙고 `finish_reason`도 답마다 옵니다.
- **여러 프롬프트**: `/v1/completions`의 `prompt`에 문자열(또는 토큰 id 목록)을 여러 개(최대 16, `n`을 곱해서도
  16까지) 주면 한 배치로 생성합니다. k번째 프롬프트의 j번째 답이 `index` k·`n`+j입니다(OpenAI와 같음).
- **스트리밍 logprobs**: 청크마다 그 조각까지 생성한 토큰의 `logprobs`를 싣습니다(이어 붙이면 `stream: false`와
  같습니다). `echo`는 여전히 `stream: false`에서만 됩니다.
- 지원하지 않는 요청(`n` > 16, `stop` 5개 이상, 스트리밍 중 `echo`)은 400으로 알립니다. 예전엔 조용히
  무시해 결과가 그럴듯해 보였습니다. 기본 dtype은 CUDA와 bf16을 하드웨어로 지원하는 CPU(AVX512-BF16·AMX)에선
bf16(가중치 2.4GB), 그 밖의 CPU에선 fp32입니다. 속도 실측과 권장 구성은 [INFERENCE.md](INFERENCE.md)에 있습니다.

## DPO 돌리기

```bash
python dpo.py --base checkpoints/sft_1b/latest.pt --config dpo_1b --data prefs.jsonl
```

- **첫 로그의 `시작 val: loss`가 0.6931(ln 2)인지 먼저 보세요.** 시작 시 정책 = 참조 모델이라
  수학적으로 정확히 ln 2여야 합니다. 다르면 데이터 인코딩이나 모델 로드가 틀린 것입니다.
- 보상 정확도가 빠르게 1.0에 붙고 마진이 계속 커지면 과적합 신호입니다. 1.2B 기준
  `max_lr=5e-7`, `β=0.1`에서 시작하고, 응답 길이가 눈에 띄게 늘면 β를 올리거나 학습률을 낮춥니다.
- 메모리: 정책 학습 약 19GB + 활성값으로 SFT와 비슷한 26GB 안팎입니다. 참조 모델은 메모리에
  두지 않고, 학습 전에 시작 모델로 모든 쌍의 참조 로그확률을 한 번 계산해 둡니다(로그에
  `참조 로그확률 계산 N쌍`). 참조 모델을 bf16으로 따로 두면 정책과 정밀도가 달라 시작부터
  쌍마다 log-prob가 어긋나므로 이 방식을 씁니다.
- 결과 확인은 `sft_eval.py --models SFT=checkpoints/sft_1b/latest.pt DPO=checkpoints/dpo_1b/latest.pt --out logs/sft_eval_dpo.json`으로 SFT와 같은 조건에서 (같은 문항끼리 짝 비교가 함께 출력된다).

## 진행 상황 확인

```bash
grep -E "step +[0-9]+ \|" train_base_1b.log | tail -1   # 진행률
grep -c "비정상 종료" train_base_1b.log                  # 크래시 횟수
cat checkpoints/base_1b/milestones.csv                   # 벤치마크 이력
python compare_evals.py checkpoints/base_1b/milestones.json --a "step 4000" --b "step 16000"   # 두 step의 차이가 잡음보다 큰가
```

**감시는 성공 신호와 실패 신호를 둘 다 잡아야 합니다.** "step 20에 도달하면 알림"으로만
걸었다가, 크래시 루프에 빠져 step 20에 영영 도달하지 못하는 동안 아무 알림도 오지 않은
적이 있습니다. 조용한 것이 정상이라는 보장은 없습니다.

## 실패 사례 기록

| 증상 | 원인 | 대응 |
|---|---|---|
| step 0에서 5회 연속 크래시 | 다른 작업이 GPU 15.7GB 점유 | 배치 4 → 2로 축소 |
| 로그가 몇 시간째 조용 | 출력 버퍼링 (리다이렉트 시) | `PYTHONUNBUFFERED=1`, 진행률·ETA 출력 추가 |
| 데이터 준비 ETA 43시간 | MinHash가 메인 프로세스 단일 스레드 | 해싱·필터를 워커로 이동 → 1.6시간 |
| 위키 3회 반복이 1회분만 남음 | 중복 제거가 의도적 반복을 무효화 | 소스별로 dedup on/off |
| 최종 스냅샷 누락 | 마지막 step(23,999)이 4,000의 배수가 아님 | 마지막 step도 스냅샷 저장 |
| annealing 재개 시 이미 본 배치 재학습 | 재개 직후 로더 위치를 step 번호로 덮어씀 | 저장된 로더 상태 복원 + e2e 비트 일치 테스트 |
| val loss가 ±0.1 출렁임 | 평가마다 다른 val 배치 | 매번 같은 val 배치 |
| 같은 설정인데 실행마다 다른 모델 | 초기화 시드 없음 | `seed` 설정 |
| KOBEST BoolQ가 한쪽으로만 답함 | 채점기가 선택지 첫 토큰을 빠뜨림 | 바이트 오프셋으로 경계 계산 (RESULTS.md §0) |
| SFT가 중간에 죽으면 처음부터 다시 | `latest.pt`에 가중치만 있고 옵티마이저·위치가 없음 | `resume.pt` + `--resume` (비트 단위 재개 테스트) |
| NaN이 계속되면 같은 자리에서 재시도하거나 멈춘 가중치로 '완료' | 연속 횟수가 재시작마다 0 | 연속 횟수를 체크포인트에 저장, 종료 코드 3이면 감시 스크립트가 멈춤 |
| `--resume`을 빠뜨리면 학습 기록이 사라짐 | 새 시작이 metrics.csv를 비우고 latest.pt를 덮어씀 | 기존 체크포인트가 있으면 시작하지 않음 |
| 되돌리기(`cp`)가 최종 스냅샷까지 바꿈 | 스냅샷이 latest.pt의 하드링크 | 스냅샷을 복사본으로 |
| 150문항 점수 차이를 추세로 읽음 | 표본 오차(±8%p)보다 작은 차이 | 마일스톤 `--limit 500` + 문항별 정오(`milestones.json`) + `compare_evals.py`의 짝 검정 |
