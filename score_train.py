"""Chấm kết quả chạy trên train so với gold (label.tool_calls) và phân loại lỗi.

  python main.py train valgold          # hoặc: train val
  python score_train.py --dir result/train_valgold
  python score_train.py --dir result/train_val --oracle   # thêm so state_hash (replay gold qua ToolEnv)

Hai kiểu so khớp:
  strict : tên + tham số giống hệt gold
  soft   : tham số x-match "fuzzy" (văn bản tự do: nội dung ghi chú, email, tin nhắn...) được tính khớp
           nếu token-F1 >= --thr (mặc định 0.7), đúng như đề nói các tham số này được chấm theo token-F1.
           Tham số khác vẫn phải giống hệt.
Công thức chấm chính thức chưa rõ, các chỉ số này chỉ để định vị lỗi.
Chi tiết ghi ở <dir>/score_detail.tsv -> mở bằng editor (terminal làm hỏng dấu tiếng Việt).
"""
import argparse
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def toks(s):
    s = unicodedata.normalize("NFC", str(s)).lower()
    return re.sub(r"[^\w\s]", " ", s).split()


def tok_f1(a, b):
    ta, tb = Counter(toks(a)), Counter(toks(b))
    tp = sum((ta & tb).values())
    if not ta and not tb:
        return 1.0
    if tp == 0:
        return 0.0
    p, r = tp / sum(ta.values()), tp / sum(tb.values())
    return 2 * p * r / (p + r)


def clean(a):
    return {k: v for k, v in (a or {}).items() if v is not None}


def to_call(c):
    if isinstance(c.get("function"), dict):
        c = c["function"]
    name = c.get("name") or c.get("tool") or ""
    args = c.get("arguments", c.get("args", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {}
    return name, clean(args)


def load_fuzzy(catalog_path):
    fz = defaultdict(set)
    if not os.path.exists(catalog_path):
        return fz
    raw = json.load(open(catalog_path, encoding="utf-8"))
    for app in raw.get("apps", []):
        for t in app.get("tools", []):
            for k, v in (t.get("parameters", {}).get("properties", {}) or {}).items():
                if v.get("x-match") == "fuzzy":
                    fz[t["name"]].add(k)
    return fz


def param_diffs(tool, pa, ga, fuzzy, thr):
    """Trả về list (key, loại) các tham số lệch giữa pred và gold."""
    out = []
    for k in set(pa) | set(ga):
        if k not in pa:
            out.append((k, "thiếu"))
        elif k not in ga:
            out.append((k, "dư"))
        elif pa[k] != ga[k]:
            if k in fuzzy.get(tool, ()) and isinstance(pa[k], str) and isinstance(ga[k], str) \
                    and tok_f1(pa[k], ga[k]) >= thr:
                continue
            out.append((k, "khác"))
    return out


def soft_equal(c1, c2, fuzzy, thr):
    return c1[0] == c2[0] and not param_diffs(c1[0], c1[1], c2[1], fuzzy, thr)


def strict_key(c):
    return (c[0], json.dumps(c[1], sort_keys=True, ensure_ascii=False))


def f1_from(tp, n_pred, n_gold):
    if n_pred == 0 and n_gold == 0:
        return 1.0
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def greedy_soft_tp(pred, gold, fuzzy, thr):
    used, tp = set(), 0
    for g in gold:
        for j, p in enumerate(pred):
            if j not in used and soft_equal(p, g, fuzzy, thr):
                used.add(j); tp += 1
                break
    return tp


def oracle_hashes(ids, gold_calls, cache_path):
    cache = {}
    if os.path.exists(cache_path):
        cache = {d["id"]: d["state_hash"] for d in load_jsonl(cache_path)}
    todo = [i for i in ids if i not in cache]
    if todo:
        from src.executor import EnvironmentExecutor
        with open(cache_path, "a", encoding="utf-8") as f:
            for n, i in enumerate(todo, 1):
                ex = EnvironmentExecutor("train", i, root_dir="data")
                for name, args in gold_calls[i]:
                    ex.execute_tool({"name": name, "arguments": args})
                h = ex.get_final_submission_data()[1]
                cache[i] = h
                f.write(json.dumps({"id": i, "state_hash": h}) + "\n")
                if n % 50 == 0:
                    print(f"oracle {n}/{len(todo)}")
    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="result")
    ap.add_argument("--train", default="data/train/train.jsonl")
    ap.add_argument("--catalog", default="data/train/train_tools_catalog.json")
    ap.add_argument("--thr", type=float, default=0.7)
    ap.add_argument("--oracle", action="store_true")
    a = ap.parse_args()
    pred_path, logs_path, asr_path = (f"{a.dir}/{x}.jsonl" for x in ("submission", "llm_logs", "asr_logs"))

    fuzzy = load_fuzzy(a.catalog)
    gold, gold_text = {}, {}
    for s in load_jsonl(a.train):
        lab = s.get("label") or {}
        gold[s["id"]] = [to_call(c) for c in lab.get("tool_calls", [])]
        gold_text[s["id"]] = s.get("audio_text", "")
    pred_rows = {r["id"]: r for r in load_jsonl(pred_path) if r["id"] in gold}
    stops = {d["id"]: d.get("stop", "?") for d in load_jsonl(logs_path)} if os.path.exists(logs_path) else {}
    asr_text = {d["id"]: d.get("transcript", "") for d in load_jsonl(asr_path)} if os.path.exists(asr_path) else {}

    ids = list(pred_rows)
    if not ids:
        print("Không có mẫu nào khớp id."); return
    gold_hash = oracle_hashes(ids, gold, "result/gold_hashes.jsonl") if a.oracle else {}

    T = defaultdict(float)
    cats = Counter()
    by_stop = defaultdict(lambda: [0, 0])
    tool_stat = defaultdict(lambda: [0, 0])
    missing_tools, extra_tools = Counter(), Counter()
    pdiff = Counter()          # (tool, param, loại)
    ptotal = Counter()         # (tool, param) số lần xuất hiện ở call gold đã ghép
    rows = []

    for i in ids:
        pr = [to_call(c) for c in pred_rows[i].get("tool_calls", [])]
        gl = gold[i]
        strict_seq = [strict_key(c) for c in pr] == [strict_key(c) for c in gl]
        soft_seq = len(pr) == len(gl) and all(soft_equal(p, g, fuzzy, a.thr) for p, g in zip(pr, gl))
        tp_strict = sum((Counter(map(strict_key, pr)) & Counter(map(strict_key, gl))).values())
        tp_soft = greedy_soft_tp(pr, gl, fuzzy, a.thr)
        tp_name = sum((Counter(n for n, _ in pr) & Counter(n for n, _ in gl)).values())
        T["strict_seq"] += strict_seq; T["soft_seq"] += soft_seq
        T["strict_f1"] += f1_from(tp_strict, len(pr), len(gl))
        T["soft_f1"] += f1_from(tp_soft, len(pr), len(gl))
        T["name_f1"] += f1_from(tp_name, len(pr), len(gl))
        if i in gold_hash:
            T["state"] += pred_rows[i].get("state_hash") == gold_hash[i]
        by_stop[stops.get(i, "?")][0] += 1
        by_stop[stops.get(i, "?")][1] += soft_seq

        # thống kê tool gold khớp (soft)
        used = set()
        for g in gl:
            tool_stat[g[0]][0] += 1
            for j, p in enumerate(pr):
                if j not in used and soft_equal(p, g, fuzzy, a.thr):
                    used.add(j); tool_stat[g[0]][1] += 1
                    break

        # lệch tham số: ghép gold với pred cùng tên (chưa dùng)
        used, diff_txt = set(), []
        for g in gl:
            for j, p in enumerate(pr):
                if j not in used and p[0] == g[0]:
                    used.add(j)
                    for k in g[1]:
                        ptotal[(g[0], k)] += 1
                    for k, kind in param_diffs(g[0], p[1], g[1], fuzzy, a.thr):
                        pdiff[(g[0], k, kind)] += 1
                        diff_txt.append(f"{g[0]}.{k}:{kind}")
                    break

        pn, gn = Counter(n for n, _ in pr), Counter(n for n, _ in gl)
        missing_tools.update(gn - pn); extra_tools.update(pn - gn)

        if soft_seq:
            c = "ĐÚNG (soft)"
        elif not pr and gl:
            c = "không gọi tool nào"
        elif sorted(pn.elements()) == sorted(gn.elements()):
            c = "đúng tool, sai tham số" if tp_soft < len(gl) else "đúng tool và tham số, sai thứ tự"
        elif gn - pn and not (pn - gn):
            c = "thiếu bước (bỏ sót tool)"
        elif pn - gn and not (gn - pn):
            c = "gọi dư tool"
        else:
            c = "sai tool (vừa thiếu vừa dư)"
        if c != "ĐÚNG (soft)":
            cats[c] += 1
        rows.append((c, i, gold_text[i], asr_text.get(i, ""), gl, pr, "; ".join(diff_txt)))

    n = len(ids)
    print(f"\n=== {n} mẫu (soft: fuzzy token-F1 >= {a.thr}) ===")
    print(f"strict_seq = {T['strict_seq'] / n:.3f}   soft_seq = {T['soft_seq'] / n:.3f}")
    print(f"strict_f1  = {T['strict_f1'] / n:.3f}   soft_f1  = {T['soft_f1'] / n:.3f}   name_f1 = {T['name_f1'] / n:.3f}")
    if gold_hash:
        print(f"state      = {T['state'] / n:.3f}")
    print("\n--- Nhóm lỗi (mẫu không soft_seq) ---")
    for c, k in cats.most_common():
        print(f"{k:5d}  {c}")
    print("\n--- Theo lý do dừng (n, soft_seq) ---")
    for s, (k, ok) in sorted(by_stop.items(), key=lambda x: -x[1][0]):
        print(f"{s:18s} n={k:4d}  soft_seq={ok / k:.2f}")
    print("\n--- Tool bị BỎ SÓT nhiều nhất (gold có, pred không) ---")
    for t, k in missing_tools.most_common(8):
        print(f"{t:35s} {k}")
    print("\n--- Tool bị GỌI DƯ nhiều nhất (pred có, gold không) ---")
    for t, k in extra_tools.most_common(8):
        print(f"{t:35s} {k}")
    print("\n--- Tham số hay sai nhất (tool.param, loại: số lần / số lần xuất hiện) ---")
    for (t, k, kind), c in pdiff.most_common(15):
        print(f"{t + '.' + k:42s} {kind:6s} {c:3d} / {ptotal[(t, k)]}")
    print("\n--- Tool gold hay sai nhất (soft; gold calls >= 3) ---")
    worst = sorted(((t, v) for t, v in tool_stat.items() if v[0] >= 3), key=lambda x: (x[1][1] / x[1][0], -x[1][0]))
    for t, (g, m) in worst[:10]:
        print(f"{t:35s} {g:4d}  {m / g:.2f}")

    os.makedirs(a.dir, exist_ok=True)
    with open(f"{a.dir}/score_detail.tsv", "w", encoding="utf-8") as f:
        f.write("loai_loi\tid\tgold_text\tasr_text\tlech_tham_so\tgold_calls\tpred_calls\n")
        fmt = lambda L: " ; ".join(f"{n}{json.dumps(ar, ensure_ascii=False)}" for n, ar in L)
        for c, i, gt, at, gl, pr, d in sorted(rows, key=lambda r: r[0].startswith("ĐÚNG")):
            f.write(f"{c}\t{i}\t{gt}\t{at}\t{d}\t{fmt(gl)}\t{fmt(pr)}\n")
    print(f"\nChi tiết từng mẫu: {a.dir}/score_detail.tsv")


if __name__ == "__main__":
    main()