#!/bin/bash
# 실행 진입점
# 사용: bash run.sh            세 모델 서빙을 확인한 뒤 samples/ 사진 3장을 2단계 처리
#       bash run.sh --dry-run  서빙 확인과 추론 없이 저장된 결과 파일만 요약
set -u
cd "$(dirname "$0")"
# 지금 켜져 있는 환경의 python을 사용 (PYTHON 환경변수로 따로 지정 가능)
PY=${PYTHON:-python}
command -v "$PY" >/dev/null 2>&1 || PY=python3
OUT=out/sample_result.jsonl
REF=samples/sample_result_reference.jsonl

summary() {  # 결과 JSON Lines 파일을 프레임별로 요약
  "$PY" - "$1" <<'EOF'
import json, sys
from pathlib import Path
rows = [json.loads(l) for l in open(sys.argv[1])]
for r in rows:
    name = Path(r["image"]).name
    if not r["escalated"]:
        print(f"- {name}: 이상 없음 (선별 단계에서 종료)")
        continue
    rep = r["report"]
    recs = ", ".join(f'{x["resource"]}({x["priority"]})' for x in rep["recommendation"])
    print(f"- {name}: 상위 전달 [{'; '.join(r['reasons'])}]")
    print(f"    일치 항목: {', '.join(rep['agreed'])}")
    print(f"    사람 확인 필요: {', '.join(rep['needs_human_check']) or '없음'}")
    print(f"    권고: {recs}")
print(f"프레임 수: {len(rows)}, 상위 전달: {sum(r['escalated'] for r in rows)}")
EOF
}

if [ "${1:-}" = "--dry-run" ]; then
  F=$OUT
  [ -f "$F" ] || F=$REF
  echo "[dry-run] 서빙 확인과 추론을 건너뛰고 저장된 결과를 요약합니다: $F"
  summary "$F"
  exit 0
fi

missing=0
check() {  # 포트, 모델 목록에서 찾을 문자열, 설명, 띄우는 방법
  if ! curl -s -m 3 "localhost:$1/v1/models" | grep -q "$2"; then
    echo "[서빙 없음] 포트 $1: $3"
    echo "    띄우는 방법: $4"
    missing=1
  fi
}
check 8000 "Qwen2.5-VL-32B-Instruct-AWQ" "주 분석 Qwen/Qwen2.5-VL-32B-Instruct-AWQ" "bash scripts/serve_qwen32b.sh"
check 8001 "gemma-3-27b-it" "검증 google/gemma-3-27b-it" "bash scripts/serve_gemma.sh"
check 8003 '"screen"' "선별 Qwen/Qwen2.5-VL-7B-Instruct + LoRA 어댑터 screen" \
  "bash scripts/serve_qwen7b.sh (LoRA 가중치 /data/work/lora/screen_7b 필요)"
if [ $missing -ne 0 ]; then
  echo "세 모델을 모두 띄운 뒤 다시 실행하거나, bash run.sh --dry-run 으로 저장된 결과를 확인하세요."
  exit 1
fi

mkdir -p out
"$PY" ground/pipeline.py samples/ "$OUT" || exit 1
echo
echo "결과 파일: $(pwd)/$OUT"
echo "프레임 수: $(wc -l < "$OUT")"
