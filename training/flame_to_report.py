"""FLAME 마스크를 지휘관 보고서 형식 모범 답안으로 변환.
사용: python training/flame_to_report.py [/data/datasets/flame]
출력: <root>/reports/{train,val,test}.jsonl  (한 줄에 {"image": 경로, "report": 보고서})

FLAME 정답은 불꽃 픽셀 마스크뿐이라, 마스크로 알 수 있는 항목(불 위치, 면적)만 계산하고
나머지는 장면 공통값으로 채운다.
- 계획 소각한 지면의 나뭇더미 불이라 fire_type=surface, intensity=low, severity=1
- 확산과 노출 대상은 마스크에 정보가 없어 unknown, 빈 배열
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "/data/datasets/flame")
GRID = [["top_left", "top", "top_right"], ["left", "center", "right"], ["bottom_left", "bottom", "bottom_right"]]
POS_KO = {"top_left": "왼쪽 위", "top": "위쪽 가운데", "top_right": "오른쪽 위", "left": "왼쪽 가운데", "center": "가운데",
          "right": "오른쪽 가운데", "bottom_left": "왼쪽 아래", "bottom": "아래쪽 가운데", "bottom_right": "오른쪽 아래"}
MIN_SHARE = 0.0001  # 칸 면적의 0.01% 미만인 점 몇 개는 잡음으로 보고 무시


def area_bin(share):
    return "under_10" if share < .1 else "10_30" if share < .3 else "30_60" if share < .6 else "over_60"


def report_from_mask(mask):
    m = mask[::8, ::8] > 0  # 4K 마스크를 1/8로 줄여 계산 (칸별 비율에는 영향 거의 없음)
    h, w = m.shape
    zones = []
    for r in range(3):
        for c in range(3):
            cell = m[r * h // 3:(r + 1) * h // 3, c * w // 3:(c + 1) * w // 3]
            if cell.mean() < MIN_SHARE:
                continue
            pos = GRID[r][c]
            share = cell.sum() / m.size
            zones.append({
                "zone_id": f"zone_{len(zones) + 1}", "position": pos, "fire_type": "surface",
                "intensity": "low", "area_share": area_bin(share),
                "evidence": f"{POS_KO[pos]} 지면에서 작은 불꽃이 보이며 이미지의 {share * 100:.2f}%를 차지함."})
    fire = bool(zones)
    return {
        "view": "aerial_oblique",
        "fire_zones": zones,
        "severity": {"level": 1 if fire else 0,
                     "reason": f"지면의 작은 불 {len(zones)}개 구역, 수관화 없음." if fire else "불꽃이 보이지 않음."},
        "spread": {"direction": "unknown", "speed": "unknown", "evidence": "단일 이미지에서 확산 방향을 판단할 근거가 없음."},
        "exposures": [],
        "unknowns": ["확산 방향과 속도", "연기에 가려진 추가 화점 여부"] if fire else [],
    }


def main():
    names = sorted((p.stem for p in (ROOT / "Masks").glob("*.png")), key=lambda s: int(s.split("_")[1]))
    # 같은 비행 영상의 연속 프레임이라 무작위로 나누면 거의 같은 사진이 학습과 시험에 섞임 → 번호 순서대로 구간 분할
    n = len(names)
    splits = {"train": names[:int(n * .8)], "val": names[int(n * .8):int(n * .9)], "test": names[int(n * .9):]}
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    for split, items in splits.items():
        with open(out / f"{split}.jsonl", "w") as f:
            for name in items:
                rep = report_from_mask(np.array(Image.open(ROOT / "Masks" / f"{name}.png")))
                f.write(json.dumps({"image": str(ROOT / "Images" / f"{name}.jpg"), "report": rep}, ensure_ascii=False) + "\n")
        print(split, len(items))


if __name__ == "__main__":
    main()
