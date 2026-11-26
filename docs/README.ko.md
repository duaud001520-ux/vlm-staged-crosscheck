# 시각 언어 모델 기반 영상 판독의 단계형 선별 및 이종 모델 교차 대조 소프트웨어

Staged screening and heterogeneous model cross-checking for vision-language model image interpretation

## 개요

영상을 시각 언어 모델로 판독하여 정해진 항목의 구조화 보고서를 만들고, 그 판독의 신뢰성을 확인하는 소프트웨어입니다. 소형 모델이 모든 프레임을 먼저 판독하여 주의 항목이 있는 프레임만 대형 모델로 넘기고, 계열이 다른 두 대형 모델이 같은 프레임을 서로의 결과를 보지 않고 각각 판독합니다. 두 판독은 프로그램이 항목 단위로 대조하여 일치 항목과 불일치 항목으로 나누고, 불일치 항목은 사람 확인 필요 목록으로 출력합니다. 대응 권고는 모델이 아닌 규칙 코드가 계산하며 권고마다 근거 관측을 함께 출력합니다. 판독 형식은 JSON 스키마로 생성 단계에서 강제하고, 모든 모델은 로컬 서버에서 서빙하여 외부 API 없이 동작합니다. 무인기 산불 정찰 영상을 대상으로 구현되어 있습니다.

## 폴더 구조

```
vlm-staged-crosscheck/
  README.md                  짧은 소개 (영어)
  docs/README.ko.md          이 문서
  CONTRIBUTING.md            기여 방법
  requirements.txt           외부 패키지 목록
  run.sh                     실행 진입점 (서빙 확인 후 샘플 처리, --dry-run 지원)
  ground/                    판독, 선별, 교차 대조, 권고
    pipeline.py              2단계 처리기. 입력 축소 small(), 저수준 선별 screen(), 상위 전달 판단 escalation_reasons(),
                             고수준 독립 판독과 대조 analyze(), 전체 실행과 JSON Lines 저장 run()
    read_report.py           모델 한 개로 사진 한 장을 판독 read_report(). 모델 접속 정보 MODELS, 판독 지시문 PROMPT,
                             스키마 강제, 출력이 잘리면 폐기 후 다시 시도 (총 3회까지)
    cross_check.py           대조 항목 추출 facts(), 항목 단위 대조 cross_check(), 불일치 항목 처리 verified_obs()
    recommend.py             관측 조건별 권고 규칙 rules(), 자원별 우선순위 정리 recommend()
    demo_one.py              FLAME 시험 사진 한 장으로 정답과 두 모델 판독을 비교 (FLAME 데이터셋 필요)
    read_fire.py             초기 실험: 형식 강제 없는 판독 (사진 경로 /data/work/fire.jpg 고정)
    read_fire_strict.py      초기 실험: JSON 스키마 형식 강제 판독과 허용 유형 검사 (사진 경로 고정)
  schemas/
    commander_report.schema.json   판독 보고서 스키마 (항목, 허용 값, 문자열 길이 상한, 목록 개수 상한)
  scripts/
    serve_qwen32b.sh         주 분석 모델 서빙 (GPU 0번, 포트 8000)
    serve_gemma.sh           검증 모델 서빙 (GPU 2, 3번, 포트 8001)
    serve_qwen7b.sh          선별 모델 서빙 (GPU 1번, 포트 8003, LoRA 어댑터 screen 등)
    serve_qwen2.sh           대량 라벨링용 주 분석 모델 두 번째 사본 서빙 (GPU 2번, 포트 8002)
    run_public2.sh           학습 데이터 재생성, 학습, 채점을 순서대로 실행
  training/                  선별 모델 학습과 평가
    flame_to_report.py       FLAME 정답 마스크를 보고서 형식 모범 답안으로 변환
    fasdd_to_report.py       FASDD 정답 상자를 보고서 형식 모범 답안으로 변환
    consensus_label.py       데이터셋 정답에 없는 항목을 두 모델의 합의로 채우는 라벨링
    prepare_sft.py           조건별 학습 자료 묶음 생성
    train_lora.py            Qwen2.5-VL-7B에 LoRA 어댑터 학습 (비전 인코더 고정)
    evaluate.py              시험셋 채점 (칸 단위 재현율과 정밀도, 오경보율 등)
  samples/                   실행 확인용 사진 3장과 참고 결과
    bothFireAndSmoke_UAV007062.jpg     불과 연기 있음
    bothFireAndSmoke_UAV007063.jpg     불과 연기 있음
    neitherFireNorSmoke_UAV011500.jpg  불과 연기 없음
    sample_result_reference.jsonl      위 세 장을 이 코드로 처리한 실제 결과 (2026-10-05 실행, 20장 시험 임무에서 발췌)
  out/                       run.sh 실행 결과가 저장되는 폴더
    sample_result.jsonl      bash run.sh 전체 실행 결과 (2026-10-25)
    run_log_full.txt         bash run.sh 전체 실행 출력
    run_log_dryrun.txt       새 환경에서 bash run.sh --dry-run 실행 출력
```

`training/`의 스크립트와 `ground/demo_one.py`는 FLAME, FASDD 데이터셋이 서버의 `/data/datasets/`에 있어야 실행됩니다. 데이터셋은 저장소에 포함하지 않았습니다.

## 실행 환경

- Python 3.12 (개발 환경 3.12.14)
- GPU: 48GB급 GPU 4장 (개발 환경 RTX A6000 4장)
  - 주 분석 Qwen/Qwen2.5-VL-32B-Instruct-AWQ: 1장
  - 검증 google/gemma-3-27b-it: 2장 (텐서 병렬)
  - 선별 Qwen/Qwen2.5-VL-7B-Instruct와 LoRA 어댑터: 1장
- 운영체제: Ubuntu 24.04, NVIDIA 드라이버 580
- 패키지: `requirements.txt` 참고. 판독 처리에는 openai, pillow, numpy, 모델 서빙에는 vllm, 학습에는 torch, transformers, peft, accelerate가 필요합니다
- 모델 파일은 Hugging Face에서 미리 내려받아 두어야 합니다 (`HF_HOME=/data/hf_cache`). google/gemma-3-27b-it는 Hugging Face에서 이용 약관 동의 후 받을 수 있습니다. 내려받은 뒤에는 인터넷 연결과 외부 API 키 없이 동작합니다
- 선별 모델의 LoRA 어댑터 가중치는 저장소에 포함하지 않았습니다. `training/train_lora.py`로 학습하여 `/data/work/lora/screen_7b/`에 두면 `scripts/serve_qwen7b.sh`가 불러옵니다
- 서빙 스크립트는 개발 서버의 경로(`/data/miniconda3/envs/serve`, `/data/hf_cache`, `/data/work/lora`)를 기준으로 작성되어 있습니다. 다른 환경에서는 해당 경로를 바꿉니다
- 서빙 스크립트 세 개는 CUDA 컴파일러(nvcc)가 없는 서버에서도 시작되도록 `--enforce-eager`와 `VLLM_USE_FLASHINFER_SAMPLER=0`을 쓰고, 모델별 컴파일 캐시 폴더를 따로 씁니다
- GPU 메모리 비율은 기본 0.8이며 `GPU_MEM` 환경변수로 바꿀 수 있습니다 (예: `GPU_MEM=0.9 bash scripts/serve_gemma.sh`). 기본값을 0.8로 둔 것은 다른 작업이 GPU를 조금 쓰고 있어도 시작되도록 하기 위함입니다
- `run.sh`는 지금 켜져 있는 환경의 `python`을 사용합니다. 다른 파이썬을 쓰려면 `PYTHON` 환경변수로 경로를 지정합니다

## 실행 방법

1. 모델 서빙 세 개를 띄웁니다 (각각 별도 터미널 또는 tmux 창)

```
bash scripts/serve_qwen32b.sh
bash scripts/serve_gemma.sh
bash scripts/serve_qwen7b.sh
```

세 모델이 모두 준비되기까지 약 3분이 걸립니다 (실행 확인 기록 기준).

2. 샘플 사진 3장을 처리합니다. 세 서빙이 모두 응답하는지 확인한 뒤 `ground/pipeline.py`를 실행하고, 결과 파일 경로와 프레임 수를 출력합니다. 서빙이 없으면 띄우는 방법을 안내하고 종료합니다

```
bash run.sh
```

3. 모델 없이 동작 구조만 확인할 때는 저장된 결과를 요약합니다. `out/sample_result.jsonl`이 있으면 그 파일을, 없으면 `samples/sample_result_reference.jsonl`을 읽습니다

```
bash run.sh --dry-run
```

다른 사진을 처리할 때는 다음과 같이 직접 실행합니다.

```
python ground/pipeline.py <사진 폴더 또는 경로 목록 파일> [출력 파일]
```

## 입력 형식

- 사진 폴더: 폴더 안의 jpg, png 파일을 이름 순서대로 처리합니다
- 경로 목록 파일: 한 줄에 사진 경로 하나씩 적은 텍스트 파일
- 모델에는 긴 변을 1280픽셀 이하로 줄인 사본을 보냅니다 (`/tmp/cossmos_frames/`)

## 출력 형식

프레임마다 한 줄씩 JSON Lines로 저장합니다.

| 키 | 내용 |
|---|---|
| frame | 입력 순서 번호 |
| image | 입력 사진 경로 |
| screen | 선별 모델의 판독 보고서(report)와 처리 시간(seconds) |
| escalated | 고수준으로 넘겼는지 여부 |
| reasons | 넘긴 사유 (불꽃 위치, 연기 위치, 가려진 화점 의심) |
| report | 넘긴 프레임만 값이 있음. 아래 표 참고. 넘기지 않은 프레임은 null |

`report`의 내용

| 키 | 내용 |
|---|---|
| readings | 주 분석(main)과 검증(verifier) 모델의 판독 보고서 원문 |
| agreed | 두 판독이 같은 값을 낸 항목 |
| disputed | 두 판독이 다른 값을 낸 항목과 각 모델의 값 |
| needs_human_check | 사람 확인이 필요한 항목 목록 (disputed의 항목 이름) |
| recommendation | 권고 자원, 우선순위(1이 가장 급함), 근거 목록 |
| seconds | 고수준 처리 시간 |

판독 보고서는 `schemas/commander_report.schema.json`을 따르며 촬영 시점(view), 불 구역 목록(fire_zones), 연기(smoke), 심각도(severity), 확산(spread), 노출 대상 목록(exposures), 미확인 사항(unknowns)으로 이루어집니다.

실제 출력 한 줄 예시 (`samples/sample_result_reference.jsonl` 첫 줄, 선별 단계에서 이상 없음으로 끝난 프레임)

```json
{"frame": 0, "image": "/data/datasets/fasdd/images/neitherFireNorSmoke_UAV011500.jpg", "screen": {"report": {"view": "unknown", "fire_zones": [], "smoke": {"present": false, "positions": [], "evidence": "연기가 보이지 않음.", "hidden_fire_suspected": false}, "severity": {"level": 0, "reason": "불꽃이 보이지 않음."}, "spread": {"direction": "unknown", "speed": "unknown", "evidence": "불꽃이 없어 확산 판단 대상이 아님."}, "exposures": [], "unknowns": []}, "seconds": 8.4}, "escalated": false, "reasons": [], "report": null}
```

상위로 넘긴 프레임의 `report` 발췌 (`samples/sample_result_reference.jsonl` 셋째 줄, 일부 생략)

```json
{"agreed": {"crown_fire": false, "fire_present": true, "hidden_fire_suspected": false, "smoke_present": true, "spotting": false, "view": "aerial_top"},
 "disputed": {"exposure_road": {"main": "없음", "verifier": ["far"]}, "severity": {"main": 1, "verifier": 2},
              "spread_direction": {"main": "unknown", "verifier": "right"}, "spread_speed": {"main": "unknown", "verifier": "slow"}},
 "needs_human_check": ["exposure_road", "severity", "spread_direction", "spread_speed"],
 "recommendation": [{"resource": "ground_crew", "priority": 2, "basis": ["화재 구역 1곳"]},
                    {"resource": "more_recon", "priority": 3, "basis": ["확산 방향 불명 또는 미확인 사항 있음"]}]}
```

참고 결과 파일의 image 경로와 frame 번호는 원래 실행했던 20장 시험 임무 기준입니다. `bash run.sh`로 다시 실행하면 `samples/` 경로와 0부터 시작하는 번호로 `out/sample_result.jsonl`이 새로 만들어집니다. 모델 판독은 실행할 때마다 일부 문장과 값이 달라질 수 있습니다.

## 샘플 사진 출처

`samples/`의 사진 3장은 FASDD 데이터셋의 무인기 묶음(FASDD_UAV) 시험 구간에서 고른 원본이며 수정하지 않았습니다.

- Ming Wang, Peng Yue, Liangcun Jiang, Dayu Yu, Tianyu Tuo. An open flame and smoke detection dataset for deep learning in remote sensing based fire detection. Science Data Bank, 2024. DOI 10.57760/sciencedb.j00104.00103
- 라이선스: CC BY-SA 4.0. 출처를 표기하고 같은 조건으로 배포하는 경우 재배포할 수 있습니다

## 저장소에 포함하지 않은 것

- 모델 가중치 (Hugging Face 모델 파일, 학습한 LoRA 어댑터)
- 데이터셋 (FLAME, FASDD)
- 실험 결과 파일과 로그 (판독 결과 json, jsonl, 채점 요약)
- 원 프로젝트의 다른 구성 요소 (시뮬레이션, 데이터 도구)

## 기여 방법

오탈자 수정부터 다른 환경에서의 실행 확인 기록까지 모두 환영합니다. 방법과 처음 해 보기 좋은 일은 `CONTRIBUTING.md`에 정리했습니다. 모델 없이 동작 구조만 보려면 `bash run.sh --dry-run`으로 충분합니다.

## 작성자와 라이선스

- 작성자: 김민서
- 버전: 2026-10-25 기준 코드
- 라이선스: MIT (LICENSE 파일 참고). 샘플 사진은 samples/README.md의 조건을 따름

## 실행 확인 기록 (2026-10-25, 개발 서버)

- 날짜: 2026-10-25 16:06 (한국 시간)
- 방법: 배포용 zip 파일을 새 폴더(`/tmp/sw_check/`)에 풀고, 새로 만든 conda 환경에 `requirements.txt`만으로 패키지를 설치한 뒤 실행함
- 장소: 개발 서버 (RTX A6000 4장, Ubuntu 24.04)

| 순서 | 실행한 명령 | 소요 시간 | 결과 |
|---|---|---|---|
| 1 | `cd /tmp/sw_check && python3 -m zipfile -e <배포용 zip> .` | 0초 | 성공 |
| 2 | `/data/miniconda3/bin/conda create -y -q -p /tmp/sw_check/env -c conda-forge --override-channels python=3.12` | 10초 | 성공 |
| 3 | `cd /tmp/sw_check/sw_registration && /tmp/sw_check/env/bin/pip install -q -r requirements.txt` | 126초 | 성공 |
| 4 | `cd /tmp/sw_check/sw_registration && PATH=/tmp/sw_check/env/bin:$PATH bash run.sh --dry-run` | 0초 | 성공, 출력은 `out/run_log_dryrun.txt` |
| 5 | `/tmp/sw_check/env/bin/python -c 'import openai, PIL, numpy, vllm, torch, transformers, peft, accelerate'` | 8초 | 성공 (vllm 0.29.0, torch 2.13.0, transformers 5.17.0, peft 0.21.2) |

### 전체 실행 (세 모델 서빙 후 `bash run.sh`)

- 날짜: 2026-10-25 23:28 서빙 시작, 23:30 실행 (한국 시간)
- 장소: 개발 서버. 확인 시점에 다른 사용자의 학습 작업이 GPU 4장에서 장당 약 4.7GB를 쓰고 있어, 그 작업을 멈추지 않고 함께 실행함
- 서빙은 이 저장소의 `scripts/serve_*.sh` 세 개만으로 띄움 (기본값 그대로)
- 앞선 시도(같은 날 23:14)에서는 고치기 전 서빙 설정으로 주 분석과 검증 모델이 시작 중 멈춤. 이 서버에는 CUDA 컴파일러(nvcc)가 없어, 기존 컴파일 캐시가 맞지 않을 때 새로 컴파일하지 못했기 때문임. `--enforce-eager`, `VLLM_USE_FLASHINFER_SAMPLER=0`, 모델별 컴파일 캐시 폴더, 메모리 비율 0.8을 서빙 스크립트에 넣은 뒤 아래와 같이 다시 확인함

| 순서 | 실행한 명령 | 소요 시간 | 결과 |
|---|---|---|---|
| 1 | `bash scripts/serve_qwen32b.sh`, `bash scripts/serve_gemma.sh`, `bash scripts/serve_qwen7b.sh` (각각 별도 tmux 창) | 세 모델 모두 준비까지 170초 | 성공 |
| 2 | `cd /data/work/sw_registration && PATH=/data/miniconda3/envs/serve/bin:$PATH bash run.sh` | 115초 | 성공, 출력은 `out/run_log_full.txt`, 결과는 `out/sample_result.jsonl` (3줄) |

- 결과: 불이 있는 사진 2장은 상위로 전달되어 두 모델 판독, 대조, 권고까지 처리되었고, 불이 없는 사진 1장은 선별 단계에서 이상 없음으로 끝남
- 모델 판독은 실행할 때마다 일부 값이 달라질 수 있어, `out/sample_result.jsonl`과 `samples/sample_result_reference.jsonl`의 세부 값은 서로 다름
- `out/sample_result.jsonl`이 있으면 `bash run.sh --dry-run`은 이 파일을 요약함
