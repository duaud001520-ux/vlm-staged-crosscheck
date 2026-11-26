#!/bin/bash
# Qwen2.5-VL-7B를 GPU 1번에 8003 포트로 서빙. screen은 두 단계 구조의 저수준 거름 모델, 나머지는 3조건 실험 학습본
# 새 컴파일에 nvcc가 필요해서 eager 모드, flashinfer 샘플러 끔 (서버에 CUDA 컴파일러 없음)
# GPU 메모리 비율은 GPU_MEM 환경변수로 바꿀 수 있음 (기본 0.8, 다른 작업과 GPU를 나눠 쓸 때도 시작되도록)
export HF_HOME=/data/hf_cache
export CUDA_VISIBLE_DEVICES=${GPU:-1}
export VLLM_CACHE_ROOT=/data/work/vllm_cache_qwen7b
export VLLM_USE_FLASHINFER_SAMPLER=0
LORAS=""
for c in screen public public2 sim both; do
  [ -f /data/work/lora/${c}_7b/adapter_config.json ] && LORAS="$LORAS $c=/data/work/lora/${c}_7b"
done
LORAS="$LORAS $EXTRA_LORAS"  # 중간 저장본 비교용 (예: EXTRA_LORAS="public2_best=/data/work/lora/public2_7b/checkpoint-200")
/data/miniconda3/envs/serve/bin/vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
  --port 8003 --enforce-eager --max-model-len 8192 --gpu-memory-utilization ${GPU_MEM:-0.8} \
  --limit-mm-per-prompt '{"image": 4, "video": 0}' \
  --enable-lora --max-lora-rank 16 ${LORAS:+--lora-modules $LORAS} 2>&1 | tee /data/work/vllm_qwen7b.log
