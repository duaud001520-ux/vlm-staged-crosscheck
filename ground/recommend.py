"""판독 결과(관측)에서 규칙으로 자원 권고를 계산. 모델은 관여하지 않음.
사용: python ground/recommend.py 판독결과.json
규칙은 초안이며 현장 대응 기준 조사 후 수정 필요.
"""
import json, sys

CLOSE = {"contact", "near"}


def rules(obs):
    """조건에 맞는 (자원, 우선순위, 근거) 를 차례로 냄."""
    zones = obs["fire_zones"]
    crown = [z["zone_id"] for z in zones if z["fire_type"] == "crown"]
    spot = [z["zone_id"] for z in zones if z["fire_type"] == "spotting"]

    if crown:
        yield "helicopter", 1, f"수관화 구역 {crown}"
    if zones:
        yield "ground_crew", 2, f"화재 구역 {len(zones)}곳"
    if spot:
        yield "ground_crew", 1, f"비화 구역 {spot}"
        yield "firebreak", 2, f"비화 구역 {spot}"

    for e in obs["exposures"]:
        t, d, where = e["target"], e["fire_distance"], f"{e['detail']} ({e['position']}, {e['fire_distance']})"
        if t == "person" and d in CLOSE:
            yield "rescue", 1, "불 근처 사람 " + where
            yield "evacuation", 1, "불 근처 사람 " + where
        elif t == "person":
            yield "evacuation", 2, "사람 " + where
        elif t in ("structure", "vehicle") and d in CLOSE:
            yield "fire_engine", 1, "불 근처 " + where
            yield "firebreak", 2, "불 근처 " + where
        elif t in ("road", "power_line") and d in CLOSE:
            yield "firebreak", 2, "불 근처 " + where

    if obs["spread"]["direction"] == "unknown" or obs["unknowns"]:
        yield "more_recon", 3, "확산 방향 불명 또는 미확인 사항 있음"
    smoke = obs.get("smoke", {})
    if smoke.get("hidden_fire_suspected") or (smoke.get("present") and not zones):
        yield "more_recon", 2, f"연기 {smoke.get('positions', [])} 아래 가려진 화점 의심, 열화상 등 추가 확인 필요"


def recommend(obs):
    """자원별로 가장 급한 우선순위를 남기고 근거를 모음."""
    out = {}
    for res, pri, why in rules(obs):
        r = out.setdefault(res, {"resource": res, "priority": pri, "basis": []})
        r["priority"] = min(r["priority"], pri)
        r["basis"].append(why)
    return sorted(out.values(), key=lambda r: r["priority"])


if __name__ == "__main__":
    obs = json.load(open(sys.argv[1]))
    print(json.dumps(recommend(obs), ensure_ascii=False, indent=2))
