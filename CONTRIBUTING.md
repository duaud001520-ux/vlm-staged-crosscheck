# 기여 방법

이 저장소는 작은 기여도 환영합니다. 이슈를 먼저 열어 의견을 나눠도 되고, 바로 Pull Request를 보내도 됩니다.

## 순서

1. 저장소를 Fork 합니다
2. 브랜치를 만듭니다 (예: `fix/readme-typo`)
3. 고친 뒤 `bash run.sh --dry-run`이 그대로 동작하는지 확인합니다 (모델과 GPU 없이 실행됩니다)
4. 무엇을 왜 바꿨는지 한두 문장으로 적어 Pull Request를 보냅니다

## 처음 해 보기 좋은 일

- 문서: 오탈자 수정, 설명이 부족한 부분 보완, README 영어 번역
- 실행 확인: 다른 GPU 구성이나 다른 버전에서 실행해 본 결과를 README의 실행 확인 기록에 추가
- 경로: `scripts/serve_*.sh`와 `training/`에 고정된 개발 서버 경로(`/data/...`)를 환경변수로 바꾸기
- 시험: 모델 없이 돌릴 수 있는 `ground/cross_check.py`, `ground/recommend.py`의 단위 시험 추가
- 다른 과제 예시: 산불이 아닌 과제의 스키마와 규칙 예시 추가 (바꿀 곳은 스키마, 판독 지시문, `facts()`, `verified_obs()`, `escalation_reasons()`, `rules()`)

## 지켜 주세요

- 모델 가중치, 데이터셋, 개인 정보, 접속 정보는 올리지 않습니다
- 판독 형식을 바꾸면 `schemas/commander_report.schema.json`과 README의 출력 형식 표를 함께 고칩니다
- 수치를 적을 때는 어떤 데이터와 명령으로 얻었는지 함께 적습니다
