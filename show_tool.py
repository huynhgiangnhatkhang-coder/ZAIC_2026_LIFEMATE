"""Xem các mẫu val mà gold dùng một tool cụ thể: model làm gì khác đi?
  python show_tool.py loyalty.redeem maps.get_route reminders.create
  python show_tool.py --dir result/train_valgold --n 6 loyalty.redeem
Kết quả: <dir>/tool_examples.txt (kèm mô tả tool trong catalog và kết quả tool của gold)."""
import argparse
import json
import os

from score_train import load_jsonl, to_call, load_fuzzy, soft_equal


def js(o, n=None):
    s = json.dumps(o, ensure_ascii=False)
    return s if n is None or len(s) <= n else s[:n] + " …"


def fmt(L):
    return " ; ".join(f"{n}{js(a)}" for n, a in L) or "(không có call)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tools", nargs="+")
    ap.add_argument("--dir", default="result/train_valgold")
    ap.add_argument("--train", default="data/train/train.jsonl")
    ap.add_argument("--catalog", default="data/train/train_tools_catalog.json")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--thr", type=float, default=0.7)
    a = ap.parse_args()

    fuzzy = load_fuzzy(a.catalog)
    cat = {}
    if os.path.exists(a.catalog):
        for app in json.load(open(a.catalog, encoding="utf-8")).get("apps", []):
            for t in app.get("tools", []):
                cat[t["name"]] = t
    train = {s["id"]: s for s in load_jsonl(a.train)}
    pred = {r["id"]: r for r in load_jsonl(f"{a.dir}/submission.jsonl") if r["id"] in train}

    with open(f"{a.dir}/tool_examples.txt", "w", encoding="utf-8") as f:
        for tool in a.tools:
            t = cat.get(tool)
            f.write(f"\n{'=' * 70}\n{tool}\n{'=' * 70}\n")
            if t:
                f.write(f"MÔ TẢ: {t.get('description')}\n")
                for k, v in (t.get("parameters", {}).get("properties", {}) or {}).items():
                    f.write(f"   {k}: {v.get('description', '')}\n")
            shown = 0
            for i, r in pred.items():
                lab = train[i]["label"]
                gl = [to_call(c) for c in lab["tool_calls"]]
                if tool not in [n for n, _ in gl]:
                    continue
                pr = [to_call(c) for c in r.get("tool_calls", [])]
                good = len(pr) == len(gl) and all(soft_equal(p, g, fuzzy, a.thr) for p, g in zip(pr, gl))
                if good:
                    continue
                f.write(f"\n[{i}] (SAI)\nTEXT: {train[i]['audio_text']}\nGOLD: {fmt(gl)}\nPRED: {fmt(pr)}\n")
                for k, res in enumerate(lab.get("tool_results", [])[:2]):
                    f.write(f"  gold kết quả #{k + 1}: {js(res, 400)}\n")
                shown += 1
                if shown >= a.n:
                    break
            if shown == 0:
                f.write("(không có mẫu sai trong tập này)\n")
    print(f"Đã ghi {a.dir}/tool_examples.txt")


if __name__ == "__main__":
    main()