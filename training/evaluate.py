"""시험셋으로 모델 판독을 채점. 학습 전후와 3조건 비교에 같은 기준으로 씀.
사용: python training/evaluate.py <flame|fasdd> <split> <모델키 ...>
      예) python training/evaluate.py flame test main verifier
          python training/evaluate.py fasdd test qwen7b qwen7b_public
      모델키는 ground/read_report.py의 MODELS
출력: /data/work/eval/<데이터>_<split>_<모델키>.jsonl (판독 원문), <데이터>_<split>_summary.json, 화면에 점수표
"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / "ground"))
from read_report import read_report
from cross_check import cross_check

DATA = Path("/data/datasets")
OUT = Path("/data/work/eval")
CELLS = ["top_left", "top", "top_right", "left", "center", "right", "bottom_left", "bottom", "bottom_right"]
BIG = 0.0005       # FLAME: 이미지의 0.05% 이상인 불만 "눈에 띄는 불"로 따로 집계
FASDD_EVERY = 3    # FASDD 시험셋 1,618장 중 3장마다 1장 (시간 절약, 종류 비율은 유지)


def flame_truth(row):
    """FLAME은 마스크에서 직접 칸별 면적을 계산 (보고서보다 정밀)."""
    name = Path(row["image"]).stem
    m = np.array(Image.open(DATA / "flame" / "Masks" / f"{name}.png"))[::8, ::8] > 0
    h, w = m.shape
    shares = {CELLS[r * 3 + c]: m[r * h // 3:(r + 1) * h // 3, c * w // 3:(c + 1) * w // 3].sum() / m.size
              for r in range(3) for c in range(3)}
    return {"cells": {c for c, s in shares.items() if s >= 0.0001}, "big": {c for c, s in shares.items() if s >= BIG},
            # FLAME 연기 정답은 Qwen과 Gemma 합의로 만든 것이라, 그 두 모델 채점에는 의미 없음
            "smoke": row["report"]["smoke"]["present"] if row.get("smoke_agreed") else None}


def fasdd_truth(row):
    rep = row["report"]
    return {"cells": {z["position"] for z in rep["fire_zones"]}, "big": None, "smoke": rep["smoke"]["present"]}


def small_image(path):
    """모델 입력용으로 긴 변 1280px로 줄인 사진 (4K 원본은 토큰이 너무 많음)."""
    p = Path(path)
    small = p.parent.parent / (p.parent.name + "_1280") / p.name
    if not small.exists():
        small.parent.mkdir(exist_ok=True)
        im = Image.open(p).convert("RGB")
        im.thumbnail((1280, 1280))
        im.save(small, quality=90)
    return small


def predict(tag, rows, model):
    out = OUT / f"{tag}_{model}.jsonl"
    done = {}
    if out.exists():
        for l in open(out):
            d = json.loads(l)
            done[d["name"]] = d["report"]
    todo = [r for r in rows if Path(r["image"]).stem not in done]

    def one(r):
        try:
            return Path(r["image"]).stem, read_report(small_image(r["image"]), model)
        except Exception as e:  # 형식 실패도 결과로 남김 (실패율 집계)
            return Path(r["image"]).stem, {"error": str(e)[:200]}

    with ThreadPoolExecutor(8) as ex, open(out, "a") as f:
        for n, rep in ex.map(one, todo):
            f.write(json.dumps({"name": n, "report": rep}, ensure_ascii=False) + "\n")
            done[n] = rep
    return done


def score(preds, truth):
    tp = fp = fn = big_hit = big_all = 0
    sev = spread_made_up = fail = smoke_hit = smoke_all = 0
    fire_imgs = nofire_imgs = missed_fire = false_alarm = 0
    smoke_only = smoke_only_fire = smoke_only_hidden = 0
    for n, rep in preds.items():
        if "error" in rep:
            fail += 1
            continue
        t = truth[n]
        pr = {z["position"] for z in rep["fire_zones"]}
        tp += len(t["cells"] & pr); fp += len(pr - t["cells"]); fn += len(t["cells"] - pr)
        if t["big"] is not None:
            big_all += len(t["big"]); big_hit += len(t["big"] & pr)
        if t["cells"]:
            fire_imgs += 1; missed_fire += not pr
        else:
            nofire_imgs += 1; false_alarm += bool(pr)
            if t["smoke"]:  # 불꽃 없이 연기만 있는 사진
                smoke_only += 1; smoke_only_fire += bool(pr)
                smoke_only_hidden += bool(rep.get("smoke", {}).get("hidden_fire_suspected"))
        sev += (rep["severity"]["level"] == 0) == (not t["cells"]) if t["big"] is None else rep["severity"]["level"] == (1 if t["cells"] else 0)
        spread_made_up += rep["spread"]["direction"] != "unknown" or rep["spread"]["speed"] != "unknown"
        if t["smoke"] is not None and "smoke" in rep:
            smoke_all += 1; smoke_hit += rep["smoke"]["present"] == t["smoke"]
    ok = len(preds) - fail
    r = lambda a, b: round(a / b, 3) if b else None
    return {
        "images": len(preds), "format_fail": fail,
        "cell_precision": r(tp, tp + fp),            # 모델이 불이라고 한 칸 중 맞은 비율
        "cell_recall": r(tp, tp + fn),               # 정답 불 칸 중 찾아낸 비율
        "big_fire_recall": r(big_hit, big_all),      # FLAME: 눈에 띄는 불 칸 중 찾아낸 비율
        "missed_fire_image": r(missed_fire, fire_imgs),   # 불 있는 사진을 통째로 "불 없음"이라 한 비율
        "false_alarm_image": r(false_alarm, nofire_imgs),  # 불 없는 사진에 불이 있다고 한 비율
        "smoke_only_fire_claimed": r(smoke_only_fire, smoke_only),   # 연기만 있는 사진에 불 구역을 지어낸 비율 (낮을수록 좋음)
        "smoke_only_hidden_flagged": r(smoke_only_hidden, smoke_only),  # 연기만 있는 사진에 숨은 불 의심을 표시한 비율 (높을수록 좋음)
        "severity_acc": r(sev, ok),                  # FLAME: 1 정답 / FASDD: 0인지 아닌지만
        "spread_made_up": r(spread_made_up, ok),     # 근거 없이 확산을 단정한 비율
        "smoke_acc": r(smoke_hit, smoke_all),
    }


if __name__ == "__main__":
    ds, split, models = sys.argv[1], sys.argv[2], sys.argv[3:]
    OUT.mkdir(exist_ok=True)
    rows = [json.loads(l) for l in open(DATA / ds / "reports" / f"{split}.jsonl")]
    if ds == "fasdd":
        rows = rows[::FASDD_EVERY]
    truth = {Path(r["image"]).stem: (flame_truth if ds == "flame" else fasdd_truth)(r) for r in rows}
    tag = f"{ds}_{split}"
    preds = {m: predict(tag, rows, m) for m in models}
    table = {m: score(p, truth) for m, p in preds.items()}

    if models[:2] == ["main", "verifier"]:  # 교차검증: 항목별로 두 모델이 갈린 비율
        a, b = preds["main"], preds["verifier"]
        both = [n for n in truth if "error" not in a[n] and "error" not in b[n]]
        disputes = {}
        for n in both:
            for k in cross_check(a[n], b[n])[1]:
                disputes[k] = disputes.get(k, 0) + 1
        table["cross_check_disputed_rate"] = {k: round(v / len(both), 3) for k, v in sorted(disputes.items())}

    print(json.dumps(table, ensure_ascii=False, indent=2))
    summary = OUT / f"{tag}_summary.json"
    old = json.loads(summary.read_text()) if summary.exists() else {}
    summary.write_text(json.dumps(old | table, ensure_ascii=False, indent=2))
