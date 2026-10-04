"""주 분석 모델과 검증자 모델의 판독을 항목별로 비교.
두 모델이 일치한 관측만 권고 규칙에 넘기고, 갈린 항목은 사람 확인 대상으로 표시.
사용: python ground/cross_check.py 이미지경로 [출력.json]
"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from read_report import read_report
from recommend import recommend


def facts(r):
    """비교할 핵심 관측을 항목별 값으로 뽑음. 자유 문장(evidence 등)은 비교하지 않음."""
    zones = r["fire_zones"]
    return {
        "view": r["view"],
        "fire_present": bool(zones),
        "smoke_present": r["smoke"]["present"],
        "hidden_fire_suspected": r["smoke"].get("hidden_fire_suspected", False),
        "crown_fire": any(z["fire_type"] == "crown" for z in zones),
        "spotting": any(z["fire_type"] == "spotting" for z in zones),
        "severity": r["severity"]["level"],
        "spread_direction": r["spread"]["direction"],
        "spread_speed": r["spread"]["speed"],
        # 노출 대상은 종류별로 불과의 거리 목록 비교 (개수는 모델마다 흔들려서 제외)
        **{f"exposure_{t}": sorted({e["fire_distance"] for e in r["exposures"] if e["target"] == t})
           for t in {e["target"] for e in r["exposures"]}},
    }


def cross_check(main, verifier):
    a, b = facts(main), facts(verifier)
    agreed, disputed = {}, {}
    for k in sorted(a.keys() | b.keys()):
        va, vb = a.get(k, "없음"), b.get(k, "없음")
        if va == vb:
            agreed[k] = va
        else:
            disputed[k] = {"main": va, "verifier": vb}
    return agreed, disputed


def verified_obs(main, verifier, disputed):
    """주 분석 판독에서 검증자와 갈린 항목을 걸러낸 관측 (권고 규칙 입력용)."""
    obs = json.loads(json.dumps(main))
    if "exposure_person" in disputed:
        # 어느 한쪽이라도 본 사람은 모두 남김
        obs["exposures"] += [e for e in verifier["exposures"] if e["target"] == "person"]
    if "crown_fire" in disputed:
        obs["fire_zones"] = [z for z in obs["fire_zones"] if z["fire_type"] != "crown"]
    if "spotting" in disputed:
        obs["fire_zones"] = [z for z in obs["fire_zones"] if z["fire_type"] != "spotting"]
    if "spread_direction" in disputed:
        obs["spread"]["direction"] = "unknown"
    # 사람은 놓치는 쪽이 더 위험하므로 갈려도 권고에 남김 (needs_human_check 에는 표시됨)
    obs["exposures"] = [e for e in obs["exposures"]
                        if e["target"] == "person" or f"exposure_{e['target']}" not in disputed]
    return obs


if __name__ == "__main__":
    img = sys.argv[1]
    with ThreadPoolExecutor(2) as ex:
        main, verifier = ex.map(lambda m: read_report(img, m), ["main", "verifier"])
    agreed, disputed = cross_check(main, verifier)
    result = {
        "agreed": agreed,
        "disputed": disputed,
        "recommendation": recommend(verified_obs(main, verifier, disputed)),
        # 갈린 항목도 사람이 볼 수 있게 남김. 권고 계산에서만 제외됨
        "needs_human_check": list(disputed),
        "readings": {"main": main, "verifier": verifier},
    }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(json.dumps({k: result[k] for k in ("agreed", "disputed", "recommendation")}, ensure_ascii=False, indent=2))
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(text)
