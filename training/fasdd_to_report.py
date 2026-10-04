"""FASDD_UAV 상자 정답과 두 모델 합의 라벨을 지휘관 보고서 형식 모범 답안으로 변환.
사용: python training/fasdd_to_report.py   (먼저 python training/consensus_label.py fasdd 실행)
출력: /data/datasets/fasdd/reports/{train,val,test}.jsonl

- 불 위치, 면적, 연기 칸: 불 상자와 연기 상자에서 계산 (상자라 실제보다 면적이 크게 잡힘)
- 불 종류, 세기, 촬영 시점: 두 모델이 합의한 값. 갈리면 불 종류 unknown, 세기 medium, 시점 unknown
- 칸 판정: 상자 중심이 있거나 상자가 칸의 1/4 이상 덮은 칸만 (상자가 실제보다 넓어 끝이 걸친 칸은 제외)
- 두 모델이 모두 사람이나 차량을 본 사진은 제외 (FASDD에 사람, 차량 정답이 없어 노출 대상을 쓸 수 없음)
- 불도 연기도 없는 사진은 불 있는 사진 수와 비슷하게 절반만 사용
- 연속 영상 프레임이라 FASDD 무작위 분할 대신 종류별 번호 순서로 80/10/10 구간 분할
"""
import json, re
from pathlib import Path
import numpy as np

ROOT = Path("/data/datasets/fasdd")
LABELS = ROOT / "annotations" / "YOLO_UAV" / "labels"
CELLS = [["top_left", "top", "top_right"], ["left", "center", "right"], ["bottom_left", "bottom", "bottom_right"]]
POS_KO = {"top_left": "왼쪽 위", "top": "위쪽 가운데", "top_right": "오른쪽 위", "left": "왼쪽 가운데", "center": "가운데",
          "right": "오른쪽 가운데", "bottom_left": "왼쪽 아래", "bottom": "아래쪽 가운데", "bottom_right": "오른쪽 아래"}
TYPE_KO = {"surface": "지면과 풀, 덤불", "crown": "나무 윗부분", "spotting": "본 화선과 떨어진 곳", "unknown": "식생"}
H, W = 90, 160  # 상자를 칸별 면적으로 바꿀 때 쓰는 격자



def area_bin(share):
    return "under_10" if share < .1 else "10_30" if share < .3 else "30_60" if share < .6 else "over_60"


def grids(name):
    """불(0)과 연기(1) 상자를 격자에 칠하고, 상자 중심이 들어간 칸도 따로 모음."""
    g = np.zeros((2, H, W), bool)
    centers = (set(), set())
    for line in open(LABELS / f"{name}.txt"):
        k, x, y, w, h = map(float, line.split())
        g[int(k), int((y - h / 2) * H):int(np.ceil((y + h / 2) * H)), int((x - w / 2) * W):int(np.ceil((x + w / 2) * W))] = True
        centers[int(k)].add(CELLS[min(int(y * 3), 2)][min(int(x * 3), 2)])
    return g, centers


def cells_of(g, centers):
    """칸별 면적(이미지 대비). 상자 중심이 있거나 상자가 칸의 1/4 이상 덮은 칸만 남김.
    상자는 실제 불이나 연기보다 넓어서, 끝이 살짝 걸친 칸까지 세면 구역이 부풀려짐."""
    out = {}
    for r in range(3):
        for c in range(3):
            cell = g[r * H // 3:(r + 1) * H // 3, c * W // 3:(c + 1) * W // 3]
            if CELLS[r][c] in centers or cell.mean() >= 0.25:
                out[CELLS[r][c]] = cell.sum() / g.size
    return out


def agreed(c, key, fallback):
    if c is None:
        return fallback
    a, b = c["main"].get(key), c["verifier"].get(key)
    return a if a == b else fallback


def build(name, c):
    (fire, smoke), (fire_c, smoke_c) = grids(name)
    ftype = agreed(c, "fire_type", "unknown")
    inten = agreed(c, "intensity", "medium")
    zones = []
    for pos, share in cells_of(fire, fire_c).items():
        zones.append({"zone_id": f"zone_{len(zones) + 1}", "position": pos, "fire_type": ftype, "intensity": inten,
                      "area_share": area_bin(share),
                      "evidence": f"{POS_KO[pos]} {TYPE_KO[ftype]}에서 불꽃이 보이며 이미지의 약 {share * 100:.1f}%를 차지함."})
    smoke_cells = list(cells_of(smoke, smoke_c))
    total = fire.mean()
    level = 0 if not zones else 3 if ftype == "crown" and total >= .1 else 2 if ftype == "crown" or total >= .1 else 1
    if zones:
        reason = f"불 구역 {len(zones)}곳, 불 면적 약 {total * 100:.1f}%" + (", 수관화 있음." if ftype == "crown" else ".")
    else:
        reason = "불꽃은 보이지 않고 연기만 관측됨." if smoke_cells else "불꽃이 보이지 않음."
    unknowns = []
    if zones:
        unknowns = ["확산 방향과 속도", "연기에 가려진 추가 화점 여부"]
    elif smoke_cells:
        unknowns = ["연기 발생원 위치", "연기에 가려진 화점 여부"]
    return {
        "view": agreed(c, "view", "unknown"),
        "fire_zones": zones,
        "smoke": {"present": bool(smoke_cells), "positions": smoke_cells,
                  "evidence": (", ".join(POS_KO[p] for p in smoke_cells) + "에 연기가 보임.") if smoke_cells else "연기가 보이지 않음.",
                  # 불꽃이 안 보이는데 연기가 있으면 가려진 화점 의심 (불 구역에는 넣지 않음)
                  "hidden_fire_suspected": bool(smoke_cells) and not zones},
        "severity": {"level": level, "reason": reason},
        "spread": {"direction": "unknown", "speed": "unknown",
                   "evidence": "단일 이미지에서 확산 방향을 판단할 근거가 없음." if zones else "불꽃이 없어 확산 판단 대상이 아님."},
        "exposures": [],
        "unknowns": unknowns,
    }


def main():
    cons = {}
    for l in open(ROOT / "consensus.jsonl"):
        c = json.loads(l)
        if "error" not in c["main"] and "error" not in c["verifier"]:
            cons[c["name"]] = c
    idx = lambda n: int(re.search(r"(\d+)$", n).group(1))
    groups = {}
    for p in sorted(LABELS.glob("*.txt")):
        groups.setdefault(p.stem.rsplit("_UAV", 1)[0], []).append(p.stem)
    splits = {"train": [], "val": [], "test": []}
    skipped = {"person_or_vehicle": 0, "no_consensus_label": 0}
    for kind, names in groups.items():
        names.sort(key=idx)
        if kind == "neitherFireNorSmoke":  # 불 있는 사진 수와 비슷하게 맞추려고 절반만 사용
            names = names[::2]
        n = len(names)
        for split, part in (("train", names[:int(n * .8)]), ("val", names[int(n * .8):int(n * .9)]), ("test", names[int(n * .9):])):
            for name in part:
                c = None
                if kind != "neitherFireNorSmoke":
                    c = cons.get(name)
                    if c is None:
                        skipped["no_consensus_label"] += 1
                        continue
                    if any(c["main"][k] and c["verifier"][k] for k in ("person_visible", "vehicle_visible")):
                        skipped["person_or_vehicle"] += 1
                        continue
                splits[split].append({"image": str(ROOT / "images" / f"{name}.jpg"), "report": build(name, c)})
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    for split, rows in splits.items():
        with open(out / f"{split}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        fire = sum(bool(r["report"]["fire_zones"]) for r in rows)
        smoke_only = sum(not r["report"]["fire_zones"] and r["report"]["smoke"]["present"] for r in rows)
        print(split, len(rows), "불 있음", fire, "연기만", smoke_only, "둘 다 없음", len(rows) - fire - smoke_only)
    print("제외", skipped)


if __name__ == "__main__":
    main()
