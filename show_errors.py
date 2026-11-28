"""Xuất ví dụ lỗi theo nhóm ra <dir>/examples.txt để đọc bằng editor.

  python show_errors.py --dir result/train_valgold          (mặc định 8 ví dụ mỗi nhóm; đổi bằng --n)

Các nhóm:
  1. gold gọi sys.ask_missing_info nhưng pred không hỏi (model tự bịa tham số hoặc làm tiếp)
  2. pred gọi sys.ask_missing_info nhưng gold không hỏi
  3. sai tham số ID/lựa chọn (…_id, assignee, items): kèm kết quả tool của gold để biết đáp án nằm ở đâu
  4. sai tham số khác
"""
import argparse
import json
import os

from score_train import load_jsonl, to_call, load_fuzzy, soft_equal, param_diffs

ID_HINT = ("_id", "assignee", "items", "beneficiary")


def js(o, n=None):
    s = json.dumps(o, ensure_ascii=False)
    return s if n is None or len(s) <= n else s[:n] + " …"


def fmt(L):
    return " ; ".join(f"{n}{js(a)}" for n, a in L) or "(không có call)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="result")
    ap.add_argument("--train", default="data/train/train.jsonl")
    ap.add_argument("--catalog", default="data/train/train_tools_catalog.json")
    ap.add_argument("--thr", type=float, default=0.7)
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()

    fuzzy = load_fuzzy(a.catalog)
    train = {s["id"]: s for s in load_jsonl(a.train)}
    pred = {r["id"]: r for r in load_jsonl(f"{a.dir}/submission.jsonl") if r["id"] in train}
    asr_path = f"{a.dir}/asr_logs.jsonl"
    asr = {d["id"]: d.get("transcript", "") for d in load_jsonl(asr_path)} if os.path.exists(asr_path) else {}

    groups = {"1. GOLD HỎI THIẾU THÔNG TIN, PRED KHÔNG HỎI": [],
              "2. PRED HỎI THIẾU THÔNG TIN, GOLD KHÔNG HỎI": [],
              "3. SAI THAM SỐ ID / LỰA CHỌN": [],
              "4. SAI THAM SỐ KHÁC": []}

    for i, r in pred.items():
        lab = train[i].get("label") or {}
        gl = [to_call(c) for c in lab.get("tool_calls", [])]
        pr = [to_call(c) for c in r.get("tool_calls", [])]
        g_ask = any(n == "sys.ask_missing_info" for n, _ in gl)
        p_ask = any(n == "sys.ask_missing_info" for n, _ in pr)
        if len(pr) == len(gl) and all(soft_equal(p, g, fuzzy, a.thr) for p, g in zip(pr, gl)):
            continue
        if g_ask and not p_ask:
            groups["1. GOLD HỎI THIẾU THÔNG TIN, PRED KHÔNG HỎI"].append(i); continue
        if p_ask and not g_ask:
            groups["2. PRED HỎI THIẾU THÔNG TIN, GOLD KHÔNG HỎI"].append(i); continue
        used, id_bad, other_bad = set(), False, False
        for g in gl:
            for j, p in enumerate(pr):
                if j not in used and p[0] == g[0]:
                    used.add(j)
                    for k, _ in param_diffs(g[0], p[1], g[1], fuzzy, a.thr):
                        if any(h in k for h in ID_HINT):
                            id_bad = True
                        else:
                            other_bad = True
                    break
        if id_bad:
            groups["3. SAI THAM SỐ ID / LỰA CHỌN"].append(i)
        elif other_bad:
            groups["4. SAI THAM SỐ KHÁC"].append(i)

    os.makedirs(a.dir, exist_ok=True)
    out_path = f"{a.dir}/examples.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        for title, ids in groups.items():
            f.write(f"\n{'=' * 70}\n{title}  (tổng {len(ids)} mẫu, hiện {min(a.n, len(ids))})\n{'=' * 70}\n")
            for i in ids[: a.n]:
                s = train[i]
                lab = s.get("label") or {}
                f.write(f"\n[{i}]\nGOLD TEXT: {s.get('audio_text')}\n")
                if asr.get(i):
                    f.write(f"ASR TEXT : {asr[i]}\n")
                f.write(f"GOLD CALLS: {fmt([to_call(c) for c in lab.get('tool_calls', [])])}\n")
                f.write(f"PRED CALLS: {fmt([to_call(c) for c in pred[i].get('tool_calls', [])])}\n")
                if title.startswith("3."):
                    for k, res in enumerate(lab.get("tool_results", [])[:3]):
                        f.write(f"  gold kết quả #{k + 1}: {js(res, 500)}\n")
    for title, ids in groups.items():
        print(f"{len(ids):4d}  {title}")
    print(f"\nĐã ghi {out_path}")


if __name__ == "__main__":
    main()