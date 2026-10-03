#!/bin/bash
# 검증자 모델(Gemma 3 27B)을 GPU 2,3번에 8001 포트로 서빙
export HF_HOME=/data/hf_cache
export CUDA_VISIBLE_DEVICES=2,3
/data/miniconda3/envs/serve/bin/vllm serve google/gemma-3-27b-it \
  --tensor-parallel-size 2 --port 8001 \
  --max-model-len 8192 --gpu-memory-utilization 0.9 \
  --limit-mm-per-prompt '{"image": 4, "video": 0}' \
  --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}' 2>&1 | tee /data/work/vllm_gemma.log
