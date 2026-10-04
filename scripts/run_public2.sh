#!/bin/bash
# 연기 약점 보완판(public2): 데이터 재생성 → 학습 → 최종본과 최저 검증손실 저장본 채점 → 젠마 복구
set -e
cd /data/work/COSSMOS
P=/data/miniconda3/envs/serve/bin/python
$P training/flame_to_report.py; $P training/fasdd_to_report.py; $P training/prepare_sft.py public2
tmux kill-window -t work:qwen7b 2>/dev/null || true
tmux send-keys -t work:gemma C-c; sleep 15
export HF_HOME=/data/hf_cache
CUDA_VISIBLE_DEVICES=1,2,3 /data/miniconda3/envs/train/bin/torchrun --nproc_per_node 3 training/train_lora.py public2 2>&1 | tee /data/work/train_public2.log | grep -E "eval_loss|train_runtime"
BEST=$($P -c "
import json,glob
s=json.load(open(sorted(glob.glob('/data/work/lora/public2_7b/checkpoint-*/trainer_state.json'),key=lambda p:int(p.split('-')[-1].split('/')[0]))[-1]))
print(s['best_model_checkpoint'] or min((h for h in s['log_history'] if 'eval_loss' in h),key=lambda h:h['eval_loss'])['step'])")
case "$BEST" in /*) ;; *) BEST=/data/work/lora/public2_7b/checkpoint-$BEST;; esac
echo "best checkpoint: $BEST"
EXTRA_LORAS="public2_best=$BEST" tmux new-window -d -t work -n qwen7b "EXTRA_LORAS=public2_best=$BEST scripts/serve_qwen7b.sh"
until curl -s -m 3 localhost:8003/v1/models | grep -q '"public2_best"'; do sleep 10; done
for ds in flame fasdd; do echo "== eval $ds"; $P training/evaluate.py $ds test qwen7b_public qwen7b_public2 qwen7b_public2_best; done
tmux send-keys -t work:gemma "/data/work/serve_gemma.sh" Enter
echo PUBLIC2_DONE
