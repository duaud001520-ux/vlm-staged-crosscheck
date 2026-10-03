#!/bin/bash
# 주 분석 모델(Qwen) 두 번째 사본을 GPU 2번에 8002 포트로 서빙 (대량 라벨링 때 처리량 2배)
export HF_HOME=/data/hf_cache
export CUDA_VISIBLE_DEVICES=2
export VLLM_CACHE_ROOT=/data/work/vllm_cache_qwen2
export VLLM_USE_FLASHINFER_SAMPLER=0
/data/miniconda3/envs/serve/bin/vllm serve Qwen/Qwen2.5-VL-32B-Instruct-AWQ \
  --port 8002 --enforce-eager --max-model-len 8192 --gpu-memory-utilization 0.9 \
  --limit-mm-per-prompt '{"image": 4, "video": 0}' 2>&1 | tee /data/work/vllm_qwen2.log
