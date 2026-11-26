#!/bin/bash
# 검증자 모델(Gemma 3 27B)을 GPU 2,3번에 8001 포트로 서빙
# CUDA 컴파일러(nvcc)가 없는 서버에서도 시작되도록 eager 모드, flashinfer 샘플러 끔, 전용 컴파일 캐시 사용
# GPU 메모리 비율은 GPU_MEM 환경변수로 바꿀 수 있음 (기본 0.8, 다른 작업과 GPU를 나눠 쓸 때도 시작되도록)
export HF_HOME=/data/hf_cache
export CUDA_VISIBLE_DEVICES=2,3
export VLLM_CACHE_ROOT=/data/work/vllm_cache_gemma
export VLLM_USE_FLASHINFER_SAMPLER=0
/data/miniconda3/envs/serve/bin/vllm serve google/gemma-3-27b-it \
  --tensor-parallel-size 2 --port 8001 --enforce-eager \
  --max-model-len 8192 --gpu-memory-utilization ${GPU_MEM:-0.8} \
  --limit-mm-per-prompt '{"image": 4, "video": 0}' \
  --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}' 2>&1 | tee /data/work/vllm_gemma.log
