"""시험용 사진 한 장으로 정답과 두 모델 판독, 교차검증 결과를 비교해 보여줌.
사용: python ground/demo_one.py [사진 이름, 예: image_1900]
"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from read_report import read_report
from cross_check import cross_check, verified_obs
from recommend import recommend

FLAME = Path("/data/datasets/flame")
name = sys.argv[1] if len(sys.argv) > 1 else "image_1900"
img_path = FLAME / "Images" / f"{name}.jpg"

# 모델에는 1280px로 줄인 사진을 보냄 (4K 원본은 토큰이 너무 많음)
small = Image.open(img_path).convert("RGB")
small.thumbnail((1280, 1280))
tmp = Path(f"/tmp/{name}_1280.jpg")
small.save(tmp, quality=90)

truth = next(json.loads(l)["report"] for sp in ("train", "val", "test")
             for l in open(FLAME / "reports" / f"{sp}.jsonl") if f"/{name}.jpg" in l)
with ThreadPoolExecutor(2) as ex:
    main, verifier = ex.map(lambda m: read_report(tmp, m), ["main", "verifier"])
agreed, disputed = cross_check(main, verifier)

zones = lambda r: sorted(z["position"] for z in r["fire_zones"])
print(f"=== {name} ===")
print(f"{'':10}{'정답':40}{'Qwen':40}{'Gemma'}")
for label, f in [("불 위치", zones), ("심각도", lambda r: r["severity"]["level"]),
                 ("불 종류", lambda r: sorted({z['fire_type'] for z in r["fire_zones"]})),
                 ("위험대상", lambda r: [(e["target"], e["fire_distance"]) for e in r["exposures"]])]:
    print(f"{label:10}{str(f(truth)):40}{str(f(main)):40}{f(verifier)}")
print("\n교차검증 불일치:", json.dumps(disputed, ensure_ascii=False))
print("권고:", [(r["resource"], r["priority"]) for r in recommend(verified_obs(main, verifier, disputed))])

# 정답 불꽃(빨강)과 3x3 칸을 그린 그림 저장
mask = Image.open(FLAME / "Masks" / f"{name}.png").convert("L").resize(small.size)
vis = small.copy()
vis.paste(Image.new("RGB", small.size, (255, 0, 0)), mask=mask.point(lambda v: 255 if v else 0))
d = ImageDraw.Draw(vis)
for i in (1, 2):
    d.line([(small.width * i // 3, 0), (small.width * i // 3, small.height)], fill="yellow", width=2)
    d.line([(0, small.height * i // 3), (small.width, small.height * i // 3)], fill="yellow", width=2)
out = Path(f"/data/work/demo_{name}.jpg")
Image.fromarray(np.hstack([np.asarray(small), np.asarray(vis)])).save(out, quality=85)
print("그림:", out)
