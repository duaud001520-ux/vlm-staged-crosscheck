import base64
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")

with open("/data/work/fire.jpg", "rb") as f:
    b64 = base64.b64encode(f.read()).decode()

prompt = """당신은 산불 재난 정찰 이미지 분석 시스템입니다. 이미지를 보고 아래 JSON 형식으로만 답하세요.
{
  "entities": [
    {
      "entity_id": "E-001",
      "type": "fire | smoke | person | vehicle | structure",
      "description": "관찰된 내용 한 문장",
      "confidence": 0.0에서 1.0 사이 숫자,
      "evidence": "판단 근거가 된 시각적 특징"
    }
  ],
  "scene_summary": "전체 상황 한두 문장"
}
실제로 보이는 개체만 기록하고, 보이지 않는 것은 추측하지 마세요."""

resp = client.chat.completions.create(
    model="Qwen/Qwen2.5-VL-32B-Instruct-AWQ",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
        {"type": "text", "text": prompt}]}],
    max_tokens=1024, temperature=0.1)

out = resp.choices[0].message.content
print(out)
with open("/data/work/first_reading.json", "w") as f:
    f.write(out)
print("\n저장됨: /data/work/first_reading.json")
