import base64, json
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
MODEL = "Qwen/Qwen2.5-VL-32B-Instruct-AWQ"

with open("/data/work/fire.jpg", "rb") as f:
    b64 = base64.b64encode(f.read()).decode()

schema = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "entity_id": {"type": "string"},
                    "type": {"type": "string", "enum": ["fire", "smoke", "person", "vehicle", "structure"]},
                    "description": {"type": "string"},
                    "confidence": {"type": "number"},
                    "evidence": {"type": "string"}
                },
                "required": ["entity_id", "type", "description", "confidence", "evidence"],
                "additionalProperties": False
            }
        },
        "scene_summary": {"type": "string"}
    },
    "required": ["entities", "scene_summary"],
    "additionalProperties": False
}

prompt = """당신은 산불 재난 정찰 이미지 분석 시스템입니다. 이미지에 실제로 보이는 개체만 기록하세요.
type은 fire, smoke, person, vehicle, structure 중에서만 고르세요. 보이지 않는 것은 추측하지 마세요.
반드시 JSON 형식으로만 답하세요."""

resp = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
        {"type": "text", "text": prompt}]}],
    max_tokens=1024, temperature=0.1,
    response_format={
        "type": "json_schema",
        "json_schema": {"name": "reading", "schema": schema}
    })

out = resp.choices[0].message.content
print(out)
with open("/data/work/reading_strict.json", "w") as f:
    f.write(out)

data = json.loads(out)
allowed = {"fire", "smoke", "person", "vehicle", "structure"}
bad = [e["type"] for e in data["entities"] if e["type"] not in allowed]
print("\n=== 형식 검증 ===")
print("허용 외 유형:", bad if bad else "없음 (형식 100% 준수)")
