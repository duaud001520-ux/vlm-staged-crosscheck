"""FLAME 시험셋으로 모델 판독을 채점. 학습 전후 비교에 같은 기준으로 씀.
사용: python training/evaluate.py [split] [모델키 ...]   예) python training/evaluate.py test main verifier
출력: /data/work/eval/<split>_<모델키>.jsonl (판독 원문), 화면에 점수표
"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / "ground"))
from read_report import read_report
from cross_check import cross_check

FLAME = Path("/data/datasets/flame")
SMALL = FLAME / "Images_1280"  # 모델 입력용으로 줄인 사진 (4K 원본은 토큰이 너무 많음)
OUT = Path("/data/work/eval")
CELLS = ["top_left", "top", "top_right", "left", "center", "right", "bottom_left", "bottom", "bottom_right"]
BIG = 0.0005  # 이미지의 0.05% 이상인 불만 "눈에 띄는 불"로 따로 집계


def cell_shares(name):
    """정답 마스크에서 칸별 불 면적 비율(이미지 전체 대비)."""
    m = np.array(Image.open(FLAME / "Masks" / f"{name}.png"))[::8, ::8] > 0
    h, w = m.shape
    return {CELLS[r * 3 + c]: m[r * h // 3:(r + 1) * h // 3, c * w // 3:(c + 1) * w // 3].sum() / m.size
            for r in range(3) for c in range(3)}


def small_image(name):
    p = SMALL / f"{name}.jpg"
    if not p.exists():
        im = Image.open(FLAME / "Images" / f"{name}.jpg").convert("RGB")
        im.thumbnail((1280, 1280))
        im.save(p, quality=90)
    return p


def predict(names, model):
    out = OUT / f"{split}_{model}.jsonl"
    done = {json.loads(l)["name"]: json.loads(l)["report"] for l in open(out)} if out.exists() else {}
    todo = [n for n in names if n not in done]

    def one(n):
        try:
            return n, read_report(small_image(n), model)
        except Exception as e:  # 형식 실패도 결과로 남김 (실패율 집계)
            return n, {"error": str(e)[:200]}

    with ThreadPoolExecutor(8) as ex, open(out, "a") as f:
        for n, rep in ex.map(one, todo):
            f.write(json.dumps({"name": n, "report": rep}, ensure_ascii=False) + "\n")
            done[n] = rep
    return done


def score(preds, truth, smoke_truth):
    tp = fp = fn = big_hit = big_all = 0
    sev = spread_made_up = fail = smoke_hit = smoke_all = 0
    for n, rep in preds.items():
        if "error" in rep:
            fail += 1
            continue
        if n in smoke_truth and "smoke" in rep:  # 연기 정답은 두 모델이 합의한 사진만 채점
            smoke_all += 1
            smoke_hit += rep["smoke"]["present"] == smoke_truth[n]
        gt = {c for c, s in truth[n].items() if s >= 0.0001}
        pr = {z["position"] for z in rep["fire_zones"]}
        tp += len(gt & pr); fp += len(pr - gt); fn += len(gt - pr)
        big = {c for c, s in truth[n].items() if s >= BIG}
        big_all += len(big); big_hit += len(big & pr)
        sev += rep["severity"]["level"] == (1 if gt else 0)
        spread_made_up += rep["spread"]["direction"] != "unknown" or rep["spread"]["speed"] != "unknown"
    ok = len(preds) - fail
    return {
        "images": len(preds), "format_fail": fail,
        "cell_precision": round(tp / max(tp + fp, 1), 3),   # 모델이 불이라고 한 칸 중 맞은 비율
        "cell_recall": round(tp / max(tp + fn, 1), 3),      # 정답 불 칸 중 찾아낸 비율
        "big_fire_recall": round(big_hit / max(big_all, 1), 3),  # 눈에 띄는 불 칸 중 찾아낸 비율
        "severity_acc": round(sev / max(ok, 1), 3),
        "spread_made_up": round(spread_made_up / max(ok, 1), 3),  # 근거 없이 확산을 단정한 비율
        "smoke_acc": round(smoke_hit / smoke_all, 3) if smoke_all else None,
    }


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    models = sys.argv[2:] or ["main", "verifier"]
    SMALL.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
    rows = [json.loads(l) for l in open(FLAME / "reports" / f"{split}.jsonl")]
    names = [Path(r["image"]).stem for r in rows]
    smoke_truth = {Path(r["image"]).stem: r["report"]["smoke"]["present"] for r in rows if r.get("smoke_agreed")}
    truth = {n: cell_shares(n) for n in names}
    preds = {m: predict(names, m) for m in models}
    table = {m: score(p, truth, smoke_truth) for m, p in preds.items()}

    if len(models) == 2:  # 교차검증: 두 모델이 갈린 비율, 갈렸을 때 둘 중 하나가 틀렸는지
        a, b = (preds[m] for m in models)
        both = [n for n in names if "error" not in a[n] and "error" not in b[n]]
        disputes = {}
        for n in both:
            for k in cross_check(a[n], b[n])[1]:
                disputes[k] = disputes.get(k, 0) + 1
        table["cross_check_disputed_rate"] = {k: round(v / len(both), 3) for k, v in sorted(disputes.items())}

    print(json.dumps(table, ensure_ascii=False, indent=2))
    (OUT / f"{split}_summary.json").write_text(json.dumps(table, ensure_ascii=False, indent=2))
