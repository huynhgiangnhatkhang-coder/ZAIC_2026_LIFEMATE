import json
TOOL = "ride_hailing.book"
n = 0
for line in open("data/train/train.jsonl", encoding="utf-8"):
    s = json.loads(line)
    if TOOL in json.dumps(s, ensure_ascii=False):
        print("TEXT :", s.get("audio_text"))
        print("GOLD :", json.dumps(s.get("tool_calls", s.get("label")), ensure_ascii=False)[:1200])
        print("-" * 60)
        n += 1
        if n == 5: break