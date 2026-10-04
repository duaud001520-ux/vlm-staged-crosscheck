"""Qwen2.5-VL을 지휘관 보고서 형식으로 LoRA 학습.
사용: CUDA_VISIBLE_DEVICES=1,2,3 torchrun --nproc_per_node 3 training/train_lora.py public [모델]
      모델 기본값 Qwen/Qwen2.5-VL-7B-Instruct
출력: /data/work/lora/<조건>_<모델 짧은 이름>/  (LoRA 가중치, vLLM --lora-modules로 서빙)

- 비전 인코더는 고정하고 언어모델 쪽 선형층에만 LoRA
- 손실은 모범 답안(assistant) 부분에만 걸고 사진과 지시문 부분은 제외
- 지시문은 ground/read_report.py의 PROMPT를 그대로 써서 서빙 때와 같은 조건으로 학습
"""
import json, os, sys
from pathlib import Path
import torch
from PIL import Image
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, Trainer, TrainingArguments

sys.path.insert(0, str(Path(__file__).parent.parent / "ground"))
from read_report import PROMPT

cond = sys.argv[1]
base = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen2.5-VL-7B-Instruct"
out_dir = Path("/data/work/lora") / f"{cond}_{base.split('-')[-2].lower()}"  # 예: public_7b
SFT = Path("/data/datasets/sft")
MAX_SIDE = 1280  # 평가와 서빙 때 보내는 사진 크기와 맞춤

processor = AutoProcessor.from_pretrained(base)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(base, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
for n, p in model.named_parameters():
    if ".visual." in f".{n}":  # 비전 인코더 고정
        p.requires_grad = False
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"))
model.enable_input_require_grads()


class ReportData(torch.utils.data.Dataset):
    def __init__(self, path, every=1):
        self.rows = [json.loads(l) for l in open(path)][::every]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(r["image"]).convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        user = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        full = user + [{"role": "assistant", "content": [{"type": "text", "text": r["target"]}]}]
        prompt_text = processor.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
        full_text = processor.apply_chat_template(full, tokenize=False)
        enc = processor(text=[full_text], images=[img], return_tensors="pt")
        n_prompt = processor(text=[prompt_text], images=[img], return_tensors="pt")["input_ids"].shape[1]
        labels = enc["input_ids"].clone()
        labels[:, :n_prompt] = -100
        return {k: v[0] if k in ("input_ids", "attention_mask") else v for k, v in enc.items()} | {"labels": labels[0]}


def collate(batch):
    assert len(batch) == 1, "사진마다 토큰 길이가 달라 배치 1로 학습"
    b = batch[0]
    return {"input_ids": b["input_ids"][None], "attention_mask": b["attention_mask"][None], "labels": b["labels"][None],
            "pixel_values": b["pixel_values"], "image_grid_thw": b["image_grid_thw"]}


args = TrainingArguments(
    output_dir=str(out_dir), num_train_epochs=1, max_steps=int(os.environ.get("MAX_STEPS", -1)),  # MAX_STEPS는 동작 시험용
    per_device_train_batch_size=1, gradient_accumulation_steps=8,
    learning_rate=1e-4, lr_scheduler_type="cosine", warmup_steps=0.03, bf16=True,
    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=20, eval_strategy="steps", eval_steps=200, save_strategy="steps", save_steps=200,  # 저장본을 모두 남겨 가장 좋은 지점을 고를 수 있게 함
    per_device_eval_batch_size=1, dataloader_num_workers=4, remove_unused_columns=False, report_to="none",
    ddp_find_unused_parameters=False)
trainer = Trainer(model=model, args=args, data_collator=collate,
                  train_dataset=ReportData(SFT / f"{cond}_train.jsonl"), eval_dataset=ReportData(SFT / f"{cond}_val.jsonl", every=3))
trainer.train()
trainer.save_model(str(out_dir))
processor.save_pretrained(str(out_dir))
