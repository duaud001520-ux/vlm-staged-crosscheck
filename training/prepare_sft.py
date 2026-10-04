"""3조건 실험용 학습 데이터 묶음 만들기.
사용: python training/prepare_sft.py public      공개 데이터만 (FLAME + FASDD)
      python training/prepare_sft.py sim         시뮬만 (시뮬 데이터 준비 후)
      python training/prepare_sft.py both        둘 다
출력: /data/datasets/sft/<조건>_{train,val}.jsonl  (한 줄에 {"image", "target"})
"""
import json, random, sys
from pathlib import Path

DATA = Path("/data/datasets")
SOURCES = {"public": ["flame", "fasdd"], "public2": ["flame", "fasdd"], "sim": ["sim"], "both": ["flame", "fasdd", "sim"]}
# FLAME은 1,190장으로 FASDD(1만 3천여 장)보다 훨씬 적어서 3번 반복해 비중을 맞춤
REPEAT = {"flame": 3, "fasdd": 1, "sim": 1}
# public2: 연기를 보고 불을 지어내는 약점 보완판. 불 없이 연기만 있는 사진을 2번 넣음
SMOKE_ONLY_REPEAT = {"public2": 2}


def smoke_only(row):
    rep = json.loads(row["target"])
    return not rep["fire_zones"] and rep["smoke"]["present"]
VAL_PER_SOURCE = 300  # 학습 중 손실 확인용. 점수는 training/evaluate.py로 따로 잼


def rows(source, split):
    for line in open(DATA / source / "reports" / f"{split}.jsonl"):
        r = json.loads(line)
        # 공백 없는 JSON으로 저장 (서빙 시 형식 강제와 같은 모양)
        yield {"image": r["image"], "target": json.dumps(r["report"], ensure_ascii=False, separators=(",", ":"))}


if __name__ == "__main__":
    cond = sys.argv[1]
    out = DATA / "sft"
    out.mkdir(exist_ok=True)
    random.seed(0)
    train, val = [], []
    for s in SOURCES[cond]:
        t = list(rows(s, "train"))
        t += [r for r in t if smoke_only(r)] * (SMOKE_ONLY_REPEAT.get(cond, 1) - 1)
        train += t * REPEAT[s]
        v = list(rows(s, "val"))
        val += v[:: max(1, len(v) // VAL_PER_SOURCE)][:VAL_PER_SOURCE]
    random.shuffle(train)
    for name, data in (("train", train), ("val", val)):
        with open(out / f"{cond}_{name}.jsonl", "w") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(cond, name, len(data))
