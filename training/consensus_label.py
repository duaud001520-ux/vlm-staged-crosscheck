"""데이터셋 정답에 없는 항목을 두 모델에게 물어 합의 라벨을 만듦.
사용: python training/consensus_label.py fasdd   불 종류, 세기, 촬영 시점, 사람/차량 유무 (불 또는 연기 있는 사진)
      python training/consensus_label.py flame   연기 유무와 연기 칸, 사람/차량 유무 (FLAME 전체)
출력: <데이터셋>/consensus.jsonl  (한 줄에 {"name", "main": 답, "verifier": 답})
중간에 끊겨도 다시 실행하면 이어서 함.
"""
import base64, io, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from openai import OpenAI
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / "ground"))
from read_report import MODELS

CELLS = ["top_left", "top", "top_right", "left", "center", "right", "bottom_left", "bottom", "bottom_right"]
SEEN = {"person_visible": {"type": "boolean"}, "vehicle_visible": {"type": "boolean"}}
TASKS = {
    "fasdd": {
        "root": Path("/data/datasets/fasdd"), "images": "images",
        "pick": lambda p: p.name.startswith(("bothFireAndSmoke", "fire_", "smoke_")),
        "schema": {
            "view": {"type": "string", "enum": ["aerial_top", "aerial_oblique", "ground", "unknown"]},
            "fire_type": {"type": "string", "enum": ["surface", "crown", "spotting", "unknown"]},
            "intensity": {"type": "string", "enum": ["low", "medium", "high"]}, **SEEN},
        "prompt": """산불 정찰 이미지입니다. 보이는 것만 근거로 답하세요.
view: aerial_top 수직 항공, aerial_oblique 경사 항공, ground 지상.
fire_type: 가장 큰 불 기준. surface 지표화(지면, 풀, 덤불), crown 수관화(나무 윗부분까지 불), spotting 비화(본 화선과 떨어진 작은 불). 불이 안 보이거나 판단이 어려우면 unknown.
intensity: 불꽃의 크기와 세기. low 약함, medium 중간, high 강함.
person_visible, vehicle_visible: 사람이나 차량이 보이면 true.""",
    },
    "flame": {
        "root": Path("/data/datasets/flame"), "images": "Images",
        "pick": lambda p: True,
        "schema": {
            "smoke_visible": {"type": "boolean"},
            "smoke_positions": {"type": "array", "items": {"type": "string", "enum": CELLS}, "maxItems": 9}, **SEEN},
        "prompt": """산불 정찰 이미지입니다. 보이는 것만 근거로 답하세요.
smoke_visible: 연기가 보이면 true.
smoke_positions: 이미지를 3x3 칸으로 나눴을 때 연기가 있는 칸을 모두 적으세요. 연기가 없으면 빈 배열.
person_visible, vehicle_visible: 사람이나 차량이 보이면 true.""",
    },
}
QWEN_REPLICA = "http://localhost:8002/v1"  # 대량 라벨링용 Qwen 두 번째 사본 (scripts/serve_qwen2.sh)


def ask(task, model, b64, replica=False):
    base_url, name = MODELS[model]
    if replica:
        base_url = QWEN_REPLICA
    schema = {"type": "object", "properties": task["schema"], "required": list(task["schema"]), "additionalProperties": False}
    resp = OpenAI(base_url=base_url, api_key="none").chat.completions.create(
        model=name, max_tokens=200, temperature=0.0,
        messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
            {"type": "text", "text": task["prompt"]}]}],
        response_format={"type": "json_schema", "json_schema": {"name": "label", "schema": schema}})
    return json.loads(resp.choices[0].message.content)


def one(task, name):
    im = Image.open(task["root"] / task["images"] / f"{name}.jpg").convert("RGB")
    im.thumbnail((1280, 1280))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode()
    # Qwen 요청은 사진마다 두 사본에 번갈아 보내고, 두 모델에는 동시에 물음
    replica = hash(name) % 2 == 1

    def safe(m):
        try:
            return ask(task, m, b64, replica and m == "main")
        except Exception as e:
            return {"error": str(e)[:200]}

    with ThreadPoolExecutor(2) as ex:
        main, verifier = ex.map(safe, ["main", "verifier"])
    return {"name": name, "main": main, "verifier": verifier}


if __name__ == "__main__":
    task = TASKS[sys.argv[1] if len(sys.argv) > 1 else "fasdd"]
    out = task["root"] / "consensus.jsonl"
    names = sorted(p.stem for p in (task["root"] / task["images"]).glob("*.jpg") if task["pick"](p))
    done = set()
    if out.exists():  # 중간에 끊겨 잘린 마지막 줄은 버리고 다시 씀
        lines = [l for l in open(out) if l.endswith("\n")]
        out.write_text("".join(lines))
        done = {json.loads(l)["name"] for l in lines}
    todo = [n for n in names if n not in done]
    print(f"대상 {len(names)}장, 남은 것 {len(todo)}장", flush=True)
    with ThreadPoolExecutor(48) as ex, open(out, "a") as f:
        for i, r in enumerate(ex.map(lambda n: one(task, n), todo), 1):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i % 200 == 0:
                f.flush()
                print(i, flush=True)
    print("done", flush=True)
