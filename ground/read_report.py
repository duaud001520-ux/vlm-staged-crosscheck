"""정찰 이미지 1장을 지휘관 보고서 형식으로 판독 (관측만, 자원 권고는 recommend.py).
사용: python ground/read_report.py 이미지경로 [출력.json] [모델키]
"""
import base64, json, sys
from pathlib import Path
from openai import OpenAI

# 모델키: (vLLM 주소, 모델 이름). main 은 주 분석, verifier 는 이종 검증자
MODELS = {
    "main": ("http://localhost:8000/v1", "Qwen/Qwen2.5-VL-32B-Instruct-AWQ"),
    "verifier": ("http://localhost:8001/v1", "google/gemma-3-27b-it"),
    # 두 단계 구조의 저수준 거름 모델 (Qwen 7B, 조건 ① 2차 학습 400단계본)
    "screen": ("http://localhost:8003/v1", "screen"),
    # 3조건 실험용 Qwen 7B (scripts/serve_qwen7b.sh). LoRA 이름으로 부르면 학습한 모델
    "qwen7b": ("http://localhost:8003/v1", "Qwen/Qwen2.5-VL-7B-Instruct"),
    "qwen7b_public": ("http://localhost:8003/v1", "public"),
    "qwen7b_public2": ("http://localhost:8003/v1", "public2"),  # 연기 약점 보완판
    "qwen7b_public2_best": ("http://localhost:8003/v1", "public2_best"),  # 검증 손실이 가장 낮았던 중간 저장본
    "qwen7b_sim": ("http://localhost:8003/v1", "sim"),
    "qwen7b_both": ("http://localhost:8003/v1", "both"),
}
SCHEMA = json.loads((Path(__file__).parent.parent / "schemas/commander_report.schema.json").read_text())

PROMPT = """당신은 산불 현장 정찰 이미지를 판독해 지휘관에게 보고하는 분석관입니다.
이미지에 실제로 보이는 것만 보고하고, 보이지 않거나 판단할 수 없는 것은 unknown으로 쓰거나 unknowns에 적으세요.
대응 자원은 판단하지 말고 관측만 기록하세요.
모든 evidence, reason, detail은 이미지에서 확인되는 시각적 근거를 한국어 한 문장으로 쓰세요.

[작성 기준]
view: 촬영 시점. aerial_top 수직 항공, aerial_oblique 경사 항공, ground 지상.
position: 이미지를 3x3 칸으로 나눈 위치.
fire_zones: 불이 보이는 구역마다 하나씩.
  fire_type: surface 지표화(지면, 하층 식생), crown 수관화(나무 윗부분까지 불), spotting 비화(본 화선과 떨어진 작은 불).
  area_share: 그 구역이 이미지에서 차지하는 비율(%).
smoke: 연기가 보이면 present=true, 연기가 있는 칸을 positions에 모두 적으세요. 없으면 present=false, positions는 빈 배열.
  hidden_fire_suspected: 불꽃은 보이지 않지만 연기로 보아 가려진 화점이 의심되면 true.
  fire_zones에는 불꽃이 눈에 보이는 곳만 적고, 연기에 가려 보이지 않는 불은 fire_zones에 넣지 마세요.
severity.level: 0 불 없음, 1 소규모 지표화, 2 넓은 지표화 또는 일부 수관화, 3 대규모 수관화 또는 위험 대상과 접촉.
spread: 이미지 기준 확산 방향과 속도. 연기 흐름, 경사, 화염 기울기 같은 근거가 없으면 unknown.
exposures: 불 주변의 사람, 차량, 건물, 도로, 전선, 동물 등. 목록에 없는 대상은 other로 쓰고 detail에 무엇인지 적으세요. 없으면 빈 배열.
  fire_distance: contact 불과 맞닿음, near 가까움, far 떨어져 있음.
unknowns: 이 이미지 한 장으로는 알 수 없어 추가 확인이 필요한 사항."""


def read_report(image_path, model="main", tries=3):
    base_url, name = MODELS[model]
    client = OpenAI(base_url=base_url, api_key="none")
    b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
    for _ in range(tries):
        resp = client.chat.completions.create(
            model=name,
            messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
                {"type": "text", "text": PROMPT}]}],
            max_tokens=2048, temperature=0.1,
            response_format={"type": "json_schema",
                             "json_schema": {"name": "commander_report", "schema": SCHEMA}})
        # 길이 초과로 잘린 출력은 버리고 다시 시도
        if resp.choices[0].finish_reason == "stop":
            report = json.loads(resp.choices[0].message.content)
            # Gemma가 같은 연기 칸을 반복해서 적는 경우가 있어 중복 제거 (칸 순서는 유지)
            report["smoke"]["positions"] = list(dict.fromkeys(report["smoke"]["positions"]))
            return report
    raise RuntimeError("판독 출력이 계속 잘림: " + resp.choices[0].message.content[-300:])


if __name__ == "__main__":
    report = read_report(sys.argv[1], sys.argv[3] if len(sys.argv) > 3 else "main")
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if len(sys.argv) > 2 and sys.argv[2] != "-":
        Path(sys.argv[2]).write_text(text)
