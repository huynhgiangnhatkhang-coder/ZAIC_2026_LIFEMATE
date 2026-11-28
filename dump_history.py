"""Xuất history của vài mẫu nối tiếp để xem định dạng thật.
  python dump_history.py                 (mặc định train_0715 và train_0630)
  python dump_history.py train_0495
Ghi history_<id>.json (mở bằng editor, đọc tiếng Việt đúng) và in cấu trúc (chỉ tên khóa, không có tiếng Việt)."""
import json
import sys

ids = sys.argv[1:] or ["train_0715", "train_0630"]
for line in open("data/train/train.jsonl", encoding="utf-8"):
    if not line.strip():
        continue
    s = json.loads(line)
    if s["id"] not in ids:
        continue
    out = {"id": s["id"], "audio_text": s["audio_text"], "history": s["history"],
           "label_calls": s["label"]["tool_calls"]}
    open(f"history_{s['id']}.json", "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\n== {s['id']}: {len(s['history'])} muc trong history")
    for k, h in enumerate(s["history"]):
        if isinstance(h, dict):
            print(f"  [{k}] keys =", {key: type(v).__name__ for key, v in h.items()})
        else:
            print(f"  [{k}] type =", type(h).__name__)
    print(f"-> da ghi history_{s['id']}.json")