"""Dựng dữ liệu SFT đa bước từ train.jsonl.

Mỗi sample -> 1 hội thoại: system(tools+context) / (history) / user(transcript)
  -> assistant(call_1) -> tool(result_1) -> ... -> assistant("Đã xong.")
Nếu có --asr-jsonl (kết quả chạy ASR trên train), thêm bản dùng transcript do ASR sinh ra
để LLM học chịu lỗi nghe.

Chạy:  python build_sft_data.py
       python build_sft_data.py --asr-jsonl result/asr_logs_train.jsonl
"""
import argparse
import json
import unicodedata

from src.prompt_builder import (PromptBuilder, call_message, tool_message,
                                history_to_messages, normalize_transcript)

FINAL_TEXT = "Đã xong."


def nfc(s):
    return unicodedata.normalize("NFC", s or "").strip()


def build_messages(pb, sample, transcript):
    ctx = sample.get("context", {}) or {}
    tools = pb.tools_for(ctx.get("installed_apps", {}))
    msgs = [{"role": "system", "content": pb.system_prompt(ctx, tools)}]
    msgs += history_to_messages(sample.get("history", []))
    msgs.append({"role": "user", "content": normalize_transcript(transcript)})
    return msgs


def add_gold(msgs, label):
    calls, results = label.get("tool_calls", []), label.get("tool_results", [])
    if len(calls) != len(results):
        return False
    for c, r in zip(calls, results):
        msgs.append(call_message({"name": c["name"], "arguments": c.get("arguments", {})}))
        msgs.append(tool_message(r))
    msgs.append({"role": "assistant", "content": FINAL_TEXT})
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train/train.jsonl")
    ap.add_argument("--catalog", default="data/train/train_tools_catalog.json")
    ap.add_argument("--asr-jsonl", default=None)
    ap.add_argument("--out", default="data/sft_train.jsonl")
    ap.add_argument("--oversample-ask", type=int, default=2,
                    help="số bản của mỗi mẫu có sys.ask_missing_info (1 = không nhân bản)")
    a = ap.parse_args()

    pb = PromptBuilder(a.catalog)
    asr = {}
    if a.asr_jsonl:
        for line in open(a.asr_jsonl, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                asr[d["id"]] = nfc(d.get("transcript"))

    n_ok = n_noisy = n_skip = 0
    with open(a.out, "w", encoding="utf-8") as out:
        for line in open(a.train, encoding="utf-8"):
            if not line.strip():
                continue
            s = json.loads(line)
            gold_text = nfc(s.get("audio_text"))
            label = s.get("label") or {}
            if not gold_text or not label:
                n_skip += 1
                continue

            variants = [("", gold_text)]
            if asr.get(s["id"]) and asr[s["id"]] != gold_text:
                variants.append(("#asr", asr[s["id"]]))

            for suffix, text in variants:
                msgs = build_messages(pb, s, text)
                if not add_gold(msgs, label):
                    n_skip += 1
                    break
                has_ask = any(c["name"] == "sys.ask_missing_info" for c in label.get("tool_calls", []))
                copies = a.oversample_ask if has_ask else 1
                for k in range(max(1, copies)):
                    out.write(json.dumps({"id": s["id"] + suffix + ("#dup" if k else ""), "messages": msgs},
                                         ensure_ascii=False) + "\n")
                    n_ok += 1
                n_noisy += bool(suffix)

    print(f"Đã ghi {n_ok} hội thoại ({n_noisy} bản transcript ASR), bỏ qua {n_skip} -> {a.out}")


if __name__ == "__main__":
    main()