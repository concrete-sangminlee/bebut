# 변경 기록

굵직한 변화만 적습니다. 자세한 경위·측정·테스트는 각 PR 본문과 [docs/RESULTS.md](docs/RESULTS.md)에 있습니다.
날짜는 main에 들어간 날입니다.

## 다음 버전 (main에 들어감, 아직 버전 번호 없음)

- **여러 답 `n` · 스트리밍 logprobs** — 예전엔 둘 다 400이었다. `n`(1~16)개 답을 한 배치로 생성하고(`seed`+i),
  스트리밍 청크마다 그 조각의 토큰 logprobs를 싣는다.
- **여러 프롬프트** — `/v1/completions`에 프롬프트 목록(최대 16)을 주면 한 배치로 생성한다(예전엔 400).
- **`experiments.sh`** — 남은 학습 실험(산술 SFT · 계산기 SFT → 평가 · 짝 비교, 선택: 오염 재검사)을 한 번에.
  끊긴 SFT는 이어 가고, 생성한 학습 데이터가 평가셋과 겹치면 멈춘다(`make_math_sft --check-heldout`).
  반복 억제(1.0 · 1.1) 비교, 선호 쌍을 주면(`DPO_DATA`) DPO 학습 → 기준 SFT와 비교까지.
  `sft_eval.py` 결과에 `repetition_penalty`를 남긴다.
- **`report.py`** — 측정 결과 JSON을 RESULTS에 옮길 표(점수 · 95% 구간 · 짝 비교)로. 숫자를 손으로 옮겨 적지 않게.

## 0.3.0 — 2026-12 (도구 사용 · 동시 서빙)

- **계산기 도구** ([#15](https://github.com/concrete-sangminlee/bebut/pull/15), [#17](https://github.com/concrete-sangminlee/bebut/pull/17)) —
  모델은 `<<식=`까지만 쓰고 결과는 런타임이 넣는다(GSM8K 주석 방식). 분수로 정확히 계산하는 AST 계산기,
  화면에선 주석을 숨김, 결과를 넣은 뒤 답 전체를 다시 토큰화해 학습 때와 같은 토큰열로 이어 간다.
  큰 수 평가셋(200문항), 계산기 주석 학습 데이터 생성(`make_math_sft --calc`). 효과는 GPU 서버에서 측정 예정.
- **오염 검사 방식 변경** ([#16](https://github.com/concrete-sangminlee/bebut/pull/16)) — 단어 8-gram에서
  띄어쓰기를 뺀 24글자 조각으로. 띄어쓰기만 다른 복사본을 놓치던 문제와 짧은 문항을 검사하지 못하던 문제를
  고쳤다. 발표된 오염 표는 예전 방식(하한)이라 재검사 예정.
- **동시 요청 배치 생성** ([#18](https://github.com/concrete-sangminlee/bebut/pull/18)) — 서버가 요청을 락으로
  줄 세우던 것을 continuous batching으로. CPU 4코어 · 126M fp32에서 동시 8개 합계 처리량 약 3배.
- **청크 프리필** ([#19](https://github.com/concrete-sangminlee/bebut/pull/19)) — 긴 프롬프트를 나눠 디코드
  사이에 넣어, 970토큰 프롬프트가 들어올 때 흐르던 스트림의 최대 공백 약 0.7초 → 0.4초(기본 512토큰).
- **서빙 측정** — `bench_serve.py`(동시 처리량 · 공백, CPU · GPU), `remeasure.sh` 5단계, `/health`에
  스케줄러 상태. 한 요청의 뽑기 오류가 같은 배치의 다른 요청을 실패시키지 않게.

## 0.2.0 — 2026-11 ~ 12 (추론 · 서빙 · 내보내기 · 평가 정정)

- **추론 엔진** — 미리 할당한 KV 캐시, GQA 디코드 SDPA, 스트리밍, 턴 사이 프리픽스 캐시 재사용
  (기록 1,060토큰에서 첫 토큰 1.39초 → 0.23초), 문맥 창이 찬 뒤에도 캐시를 살리는 자르기.
- **서빙** — 표준 라이브러리만 쓰는 OpenAI 호환 서버 + 웹 UI, logprobs · echo(lm-eval-harness 호환),
  대화별 캐시 슬롯, API 키 · CORS 기본 닫힘, 지원하지 않는 요청은 400 ([#3](https://github.com/concrete-sangminlee/bebut/pull/3), [#11](https://github.com/concrete-sangminlee/bebut/pull/11)).
- **내보내기** — HF(Qwen3 호환) · GGUF(F32 · F16 · Q8_0 · Q4_0, 직접 구현) · Ollama Modelfile · 모델 카드,
  transformers · llama.cpp로 logits와 토큰화를 CI에서 대조 ([#2](https://github.com/concrete-sangminlee/bebut/pull/2), [#13](https://github.com/concrete-sangminlee/bebut/pull/13)).
- **채점 버그 정정** — KOBEST 선택지 첫 토큰이 채점에서 빠지던 문제(BoolQ는 측정된 적이 없었다). 발표 수치에
  † 표시, 재측정은 `remeasure.sh` ([RESULTS §0](docs/RESULTS.md#0-채점-버그-정정-2026-11)).
- **평가 확장** — KoBEST 5과제 + macro-F1, KMMLU(45과목) · HAE-RAE, 원문 기준 bits-per-byte, 학습 데이터 전체
  오염 검사, Wilson 구간 · McNemar 짝 비교 · Holm 보정 ([#3](https://github.com/concrete-sangminlee/bebut/pull/3)–[#6](https://github.com/concrete-sangminlee/bebut/pull/6), [#10](https://github.com/concrete-sangminlee/bebut/pull/10)).
- **DPO · 산술 보완 SFT 데이터** ([#2](https://github.com/concrete-sangminlee/bebut/pull/2)), SFT · DPO 재개 ([#6](https://github.com/concrete-sangminlee/bebut/pull/6)).
- **견고성 감사** — 입력 경계 · 토크나이저, 사전학습 루프(NaN · 재개 · fsync), SFT · DPO 데이터, 데이터 준비 ·
  MinHash, 운영 스크립트 · 패키징 ([#5](https://github.com/concrete-sangminlee/bebut/pull/5), [#7](https://github.com/concrete-sangminlee/bebut/pull/7)–[#9](https://github.com/concrete-sangminlee/bebut/pull/9), [#12](https://github.com/concrete-sangminlee/bebut/pull/12), [#14](https://github.com/concrete-sangminlee/bebut/pull/14)).

## 0.1.0 — 2026-08 ~ 09 (사전학습 · SFT)

- byte-level BPE 64K 토크나이저, 데이터 파이프라인(품질 필터 · MinHash 중복제거 · 품질 분류기).
- 1.2B 사전학습 25.2B 토큰(RTX 6000 Ada 1장, 약 6주) — WSD 스케줄, annealing, 청크 cross-entropy,
  자동 재개 · 스냅샷 평가.
- SFT(KoAlpaca + KULLM v2, 2에폭)와 학습 데이터와 겹치지 않는 대화 평가.
