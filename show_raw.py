"""Kiểm tra các mẫu mà model KHÔNG gọi tool nào, và lỗi parse tool call.
  python show_raw.py                      (mặc định result/train_valgold)
  python show_raw.py --dir result/train_val
In: số bước bị parse hỏng (có <tool_call> nhưng không đọc được) và số mẫu không có call nào.
Ghi <dir>/raw_nocall.txt: câu gold + output thô của model cho từng mẫu đó (mở bằng editor)."""
import argparse
import json

from score_train import load_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="result/train_valgold")
    ap.add_argument("--train", default="data/train/train.jsonl")
    a = ap.parse_args()

    text = {s["id"]: s.get("audio_text", "") for s in load_jsonl(a.train)}
    logs = load_jsonl(f"{a.dir}/llm_logs.jsonl")
    parse_fail, nocall = [], []
    for d in logs:
        steps = d.get("steps", [])
        if not any(s.get("call") for s in steps):
            nocall.append(d)
        for s in steps:
            if s.get("call") is None and "<tool_call" in (s.get("raw") or ""):
                parse_fail.append(d["id"])

    print(f"{len(logs)} mẫu")
    print(f"Bước bị parse hỏng (có <tool_call> nhưng không đọc được): {len(parse_fail)}  {sorted(set(parse_fail))[:10]}")
    print(f"Mẫu không có call nào: {len(nocall)}")
    with open(f"{a.dir}/raw_nocall.txt", "w", encoding="utf-8") as f:
        for d in nocall:
            f.write(f"\n[{d['id']}] stop={d.get('stop')}\nGOLD TEXT: {text.get(d['id'], '')}\n")
            for s in d.get("steps", []):
                raw = (s.get("raw") or "")
                f.write(f"  RAW: {raw[:700]}\n")
    print(f"Đã ghi {a.dir}/raw_nocall.txt")


if __name__ == "__main__":
    main()