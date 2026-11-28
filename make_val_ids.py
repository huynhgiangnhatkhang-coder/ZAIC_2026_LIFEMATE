"""Tìm các sample KHÔNG nằm trong tập train của cả ASR lẫn LLM, ghi vào data/val_ids.txt.
Dùng cùng logic tách như fine_tune_asr.py và train_llm_sft.py (shuffle id đã sắp xếp với seed 42, lấy 10% đầu).
Chạy:  python make_val_ids.py
"""
import json
import os
import random

SEED, VAL_RATIO = 42, 0.1
TRAIN, SFT, BASE = "data/train/train.jsonl", "data/sft_train.jsonl", "data/train"


def split_val(ids):
    ids = sorted(ids)
    random.Random(SEED).shuffle(ids)
    return set(ids[: max(1, int(len(ids) * VAL_RATIO))])


# ASR: sample có ít nhất một audio (lượt hiện tại hoặc history) tồn tại và có nhãn
asr_ids = set()
for line in open(TRAIN, encoding="utf-8"):
    if not line.strip():
        continue
    s = json.loads(line)
    cands = [(s.get("audio"), s.get("audio_text"))]
    for t in s.get("history") or []:
        if isinstance(t, dict):
            cands.append((t.get("audio"), t.get("audio_text") or t.get("text")))
    if any(a and txt and os.path.exists(os.path.join(BASE, a)) for a, txt in cands):
        asr_ids.add(s["id"])

# LLM: id trong file SFT (bỏ hậu tố #asr)
llm_ids = {json.loads(l)["id"].split("#")[0] for l in open(SFT, encoding="utf-8") if l.strip()}

asr_val, llm_val = split_val(asr_ids), split_val(llm_ids)
both = sorted(asr_val & llm_val)
print(f"ASR val={len(asr_val)}  LLM val={len(llm_val)}  giao nhau (sạch cho cả hai)={len(both)}")
open("data/val_ids.txt", "w", encoding="utf-8").write("\n".join(both) + "\n")
print("Đã ghi data/val_ids.txt")
if len(both) < 0.8 * min(len(asr_val), len(llm_val)):
    print("CẢNH BÁO: hai tập val lệch nhau nhiều (tập id của hai bước khác nhau). "
          "Chỉ giao nhau là an toàn; nếu quá ít, cần train lại với cùng danh sách val.")