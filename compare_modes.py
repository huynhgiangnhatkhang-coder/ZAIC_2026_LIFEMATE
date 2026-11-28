"""So sánh chế độ gold (valgold) với chế độ ASR (val): mẫu nào ĐÚNG khi dùng transcript gold nhưng SAI khi dùng ASR?
Tách thành 2 nhóm để biết nguyên nhân:
  A. transcript lượt hiện tại của ASR GIỐNG gold (sau khi chuẩn hóa) -> lỗi do ASR của các lượt trước trong history,
     hoặc do model không ổn định
  B. transcript lượt hiện tại KHÁC gold -> lỗi nghe của lượt hiện tại

  python compare_modes.py                  (mặc định result/train_valgold và result/train_val)
Kết quả: result/train_val/flips.txt (mở bằng editor)."""
import argparse
import json
import os

from score_train import load_jsonl, to_call, load_fuzzy, soft_equal, toks


def ok(pr, gl, fuzzy, thr):
    return len(pr) == len(gl) and all(soft_equal(p, g, fuzzy, thr) for p, g in zip(pr, gl))


def fmt(L):
    return " ; ".join(f"{n}{json.dumps(a, ensure_ascii=False)}" for n, a in L) or "(không có call)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold-dir", default="result/train_valgold")
    ap.add_argument("--asr-dir", default="result/train_val")
    ap.add_argument("--train", default="data/train/train.jsonl")
    ap.add_argument("--catalog", default="data/train/train_tools_catalog.json")
    ap.add_argument("--thr", type=float, default=0.7)
    a = ap.parse_args()

    fuzzy = load_fuzzy(a.catalog)
    train = {s["id"]: s for s in load_jsonl(a.train)}
    pg = {r["id"]: r for r in load_jsonl(f"{a.gold_dir}/submission.jsonl")}
    pa = {r["id"]: r for r in load_jsonl(f"{a.asr_dir}/submission.jsonl")}
    asr_text = {d["id"]: d.get("transcript", "") for d in load_jsonl(f"{a.asr_dir}/asr_logs.jsonl")}

    flips_same, flips_diff, back = [], [], 0
    both = [i for i in pg if i in pa and i in train]
    for i in both:
        gl = [to_call(c) for c in train[i]["label"]["tool_calls"]]
        g_ok = ok([to_call(c) for c in pg[i]["tool_calls"]], gl, fuzzy, a.thr)
        a_ok = ok([to_call(c) for c in pa[i]["tool_calls"]], gl, fuzzy, a.thr)
        if a_ok and not g_ok:
            back += 1
        if g_ok and not a_ok:
            same = toks(train[i]["audio_text"]) == toks(asr_text.get(i, ""))
            (flips_same if same else flips_diff).append(i)

    n = len(both)
    print(f"{n} mẫu chung")
    print(f"ĐÚNG ở gold nhưng SAI ở ASR: {len(flips_same) + len(flips_diff)}")
    print(f"   A. transcript hiện tại GIỐNG gold (lỗi do history/ngẫu nhiên): {len(flips_same)}")
    print(f"   B. transcript hiện tại KHÁC gold (lỗi nghe):                  {len(flips_diff)}")
    print(f"Ngược lại (SAI ở gold nhưng ĐÚNG ở ASR): {back}")

    out = f"{a.asr_dir}/flips.txt"
    with open(out, "w", encoding="utf-8") as f:
        for title, ids in (("A. transcript hiện tại GIỐNG gold", flips_same),
                           ("B. transcript hiện tại KHÁC gold", flips_diff)):
            f.write(f"\n{'=' * 70}\n{title}  ({len(ids)} mẫu)\n{'=' * 70}\n")
            for i in ids:
                s = train[i]
                f.write(f"\n[{i}]\nGOLD TEXT: {s['audio_text']}\nASR TEXT : {asr_text.get(i, '')}\n")
                f.write(f"GOLD CALLS: {fmt([to_call(c) for c in s['label']['tool_calls']])}\n")
                f.write(f"PRED (ASR): {fmt([to_call(c) for c in pa[i]['tool_calls']])}\n")
    print(f"Chi tiết: {out}")


if __name__ == "__main__":
    main()