"""Đo chất lượng ASR trên train: WER so với audio_text (đã chuẩn hóa NFC, bỏ dấu câu, chữ thường).
Chạy:  python eval_asr.py            (mặc định 100 mẫu)
       python eval_asr.py 300 ./models/PhoWhisper-medium-merged
Kết quả chi tiết ghi vào result/asr_eval.tsv -> mở bằng editor (terminal làm hỏng dấu tiếng Việt)."""
import json
import os
import random
import re
import sys
import unicodedata

from src.asr_module import ASRModule

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
MODEL = sys.argv[2] if len(sys.argv) > 2 else "./models/PhoWhisper-medium"
TRAIN = "data/train/train.jsonl"


def norm(s):
    s = unicodedata.normalize("NFC", s or "").lower()
    return re.sub(r"[^\w\s]", " ", s).split()


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def digits_of(s):
    return "".join(re.findall(r"\d", s))


def main():
    rows = [json.loads(l) for l in open(TRAIN, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r.get("audio_text")]
    if os.path.exists("data/val_ids.txt"):   # chỉ đo trên mẫu chưa dùng để train
        val = {l.strip() for l in open("data/val_ids.txt", encoding="utf-8") if l.strip()}
        rows = [r for r in rows if r["id"] in val]
        print(f"Dùng {len(rows)} mẫu val (không nằm trong tập train)")
    random.Random(0).shuffle(rows)
    rows = rows[:N]

    asr = ASRModule(MODEL)
    errs = words = 0
    out = []
    for i, r in enumerate(rows, 1):
        ref, hyp = norm(r["audio_text"]), norm(asr.transcribe("data/train/" + r["audio"]))
        e = edit_distance(ref, hyp)
        errs += e; words += len(ref)
        out.append((e / max(1, len(ref)), r["id"], " ".join(ref), " ".join(hyp)))
        if i % 20 == 0:
            print(f"{i}/{len(rows)}  WER tạm tính = {errs / words:.3f}")

    out.sort(reverse=True)
    tag = os.path.basename(MODEL.rstrip("/"))
    with open(f"result/asr_eval_{tag}.tsv", "w", encoding="utf-8") as f:
        f.write("wer\tid\tref\thyp\n")
        for w, i, ref, hyp in out:
            f.write(f"{w:.2f}\t{i}\t{ref}\t{hyp}\n")
    print(f"\nWER = {errs / words:.3f} trên {len(rows)} mẫu. Chi tiết (tệ nhất trước): result/asr_eval_{tag}.tsv")


if __name__ == "__main__":
    main()