"""두 단계 지상 서버.
저수준(Qwen 7B 학습본 screen)이 들어오는 모든 사진을 빠르게 거르고, 화재 의심 사진만
고수준(Qwen 32B 판독 + Gemma 교차검증 + 규칙 권고)이 분석해 지휘관 보고를 만든다.

사용: python ground/pipeline.py <사진 폴더 | 사진 경로 목록 .txt> [출력.jsonl]
출력: 사진마다 한 줄 {"frame", "image", "screen": {...}, "escalated", "reasons", "report": {...} 또는 null}

평소 정찰(사진이 하나씩 실시간으로 옴)과 통신 두절 후 복귀(기록을 한꺼번에 올림) 모두
사진을 순서대로 넣는다는 점은 같아서, 이 처리기 하나로 둘 다 다룬다.
"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image

from read_report import read_report
from cross_check import cross_check, verified_obs
from recommend import recommend

SMALL = Path("/tmp/cossmos_frames")  # 모델 입력용으로 긴 변 1280px로 줄인 사진


def small(path):
    p = Path(path)
    out = SMALL / f"{p.parent.name}_{p.stem}.jpg"
    if not out.exists():
        SMALL.mkdir(exist_ok=True)
        im = Image.open(p).convert("RGB")
        im.thumbnail((1280, 1280))
        im.save(out, quality=90)
    return out


def escalation_reasons(r):
    """저수준 판독에서 고수준으로 넘길 이유. 하나라도 있으면 넘김 (놓치지 않는 쪽으로 설정)."""
    reasons = []
    if r["fire_zones"]:
        reasons.append("불꽃 " + ", ".join(z["position"] for z in r["fire_zones"]))
    if r["smoke"]["present"]:
        reasons.append("연기 " + ", ".join(r["smoke"]["positions"]))
    if r["smoke"].get("hidden_fire_suspected"):
        reasons.append("가려진 화점 의심")
    # 열화상 열점은 시뮬 데이터가 들어오면 여기에 추가
    return reasons


def screen(image):
    t = time.time()
    r = read_report(small(image), "screen")
    return {"report": r, "seconds": round(time.time() - t, 1)}


def analyze(image):
    """고수준: 32B와 Gemma가 같은 사진을 판독하고, 일치한 관측만으로 권고를 계산."""
    t = time.time()
    img = small(image)
    with ThreadPoolExecutor(2) as ex:
        main, verifier = ex.map(lambda m: read_report(img, m), ["main", "verifier"])
    agreed, disputed = cross_check(main, verifier)
    return {"agreed": agreed, "disputed": disputed, "needs_human_check": list(disputed),
            "recommendation": recommend(verified_obs(main, verifier, disputed)),
            "readings": {"main": main, "verifier": verifier}, "seconds": round(time.time() - t, 1)}


def run(images, out_path=None):
    with ThreadPoolExecutor(8) as ex:
        screened = list(ex.map(screen, images))
    rows = []
    for i, (img, s) in enumerate(zip(images, screened)):
        reasons = escalation_reasons(s["report"])
        rows.append({"frame": i, "image": str(img), "screen": s, "escalated": bool(reasons), "reasons": reasons, "report": None})
    escalated = [r for r in rows if r["escalated"]]
    with ThreadPoolExecutor(4) as ex:
        for r, rep in zip(escalated, ex.map(lambda r: analyze(r["image"]), escalated)):
            r["report"] = rep
    if out_path:
        with open(out_path, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


if __name__ == "__main__":
    src = Path(sys.argv[1])
    images = sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".png")) if src.is_dir() \
        else [Path(l.strip()) for l in open(src) if l.strip()]
    rows = run(images, sys.argv[2] if len(sys.argv) > 2 else None)
    for r in rows:
        line = f"[{r['frame']:3d}] {Path(r['image']).name:40s} 저수준 {r['screen']['seconds']:4.1f}s "
        if not r["escalated"]:
            print(line + "이상 없음")
            continue
        rep = r["report"]
        recs = ", ".join(f"{x['resource']}({x['priority']})" for x in rep["recommendation"])
        print(line + f"의심 [{'; '.join(r['reasons'])}] → 고수준 {rep['seconds']}s | 확인 필요 {rep['needs_human_check']} | 권고 {recs}")
    n = sum(r["escalated"] for r in rows)
    print(f"\n전체 {len(rows)}장 중 고수준으로 넘긴 사진 {n}장")
