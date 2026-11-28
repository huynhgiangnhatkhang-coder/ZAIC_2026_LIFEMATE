import json
import os
import random
import sys
import time
import traceback

import numpy as np
import torch

from src.asr_module import ASRModule
from src.prompt_builder import (PromptBuilder, call_message, tool_message,
                                history_to_messages, normalize_transcript)
from src.llm_agent import LLMAgent
from src.executor import EnvironmentExecutor

# ----------------------------------------------------------------------
# CẤU HÌNH
# ----------------------------------------------------------------------
# python main.py                  -> public_test, ghi vào result/ (bản nộp)
# python main.py train val        -> train, chỉ các id trong data/val_ids.txt, dùng ASR
# python main.py train valgold    -> như trên nhưng dùng transcript gold (trần của LLM)
# python main.py train gold       -> toàn bộ train với transcript gold
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "public_test"
MODE = sys.argv[2] if len(sys.argv) > 2 else ""
DATA_ROOT = "data"
BASE_DIR = f"{DATA_ROOT}/{SPLIT}"
RESULT_DIR = f"result/{SPLIT}_{MODE}" if MODE else "result"

# Chế độ Docker: ZAIC_DATA_DIR=/data là thư mục split được mount (audio/, <split>.jsonl, zaic_tools/, ...).
# ToolEnv cần root chứa thư mục tên <split>, nên tạo symlink /tmp/zaic_root/<split> -> thư mục mount.
DOCKER_DATA = os.environ.get("ZAIC_DATA_DIR")


def _jsonl_files(d):
    return [f for f in sorted(os.listdir(d)) if f.endswith(".jsonl") and "sample_submission" not in f]


def setup_docker_paths(data_dir, root="/tmp/zaic_root"):
    base, files = data_dir, _jsonl_files(data_dir)
    if not files:  # trường hợp mount cả thư mục cha: /data/<split>/<split>.jsonl
        subs = [x for x in sorted(os.listdir(data_dir))
                if os.path.isdir(os.path.join(data_dir, x)) and _jsonl_files(os.path.join(data_dir, x))]
        base = os.path.join(data_dir, subs[0])
        files = _jsonl_files(base)
    split = files[0][: -len(".jsonl")]
    os.makedirs(root, exist_ok=True)
    link = os.path.join(root, split)
    if not os.path.lexists(link):
        os.symlink(os.path.abspath(base), link)
    return split, root, base


if DOCKER_DATA:
    SPLIT, DATA_ROOT, BASE_DIR = setup_docker_paths(DOCKER_DATA)
    MODE, RESULT_DIR = "", "result"

VAL_IDS = None
if MODE in ("val", "valgold") and os.path.exists("data/val_ids.txt"):
    VAL_IDS = {l.strip() for l in open("data/val_ids.txt", encoding="utf-8") if l.strip()}

ASR_MODEL_PATH = os.environ.get("ASR_MODEL_PATH", "./models/PhoWhisper-medium-lora-merged")
LLM_MODEL_PATH = os.environ.get("LLM_MODEL_PATH", "./models/Qwen2.5-3B-Instruct")
LLM_ADAPTER = os.environ.get("LLM_ADAPTER", "./models/qwen-sft-lora")   # "" nếu đã dùng bản LLM merge
USE_GOLD_TEXT = MODE in ("gold", "valgold")
LIMIT = int(os.environ.get("ZAIC_LIMIT", "0"))   # >0: chỉ chạy N mẫu đầu (để test nhanh)

MAX_STEPS = 8
MAX_VALIDATE_RETRIES = 2
TIME_BUDGET = 24.0


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def run_sample(sample, asr, pb, llm, executor, start_time):
    log = {"id": sample["id"], "steps": []}

    # 1) Transcript lượt hiện tại (gold chỉ dùng được ở train để đo trần của LLM)
    if USE_GOLD_TEXT and sample.get("audio_text"):
        transcript = sample["audio_text"]
    else:
        transcript = asr.transcribe(os.path.join(BASE_DIR, sample["audio"]))

    # 2) Tool được phép + messages
    context = sample.get("context", {}) or {}
    tools = pb.tools_for(context.get("installed_apps", {}))
    log["n_tools"] = len(tools)

    messages = [{"role": "system", "content": pb.system_prompt(context, tools)}]
    messages += history_to_messages(sample.get("history", []), asr.transcribe, BASE_DIR,
                                    prefer_audio=not USE_GOLD_TEXT)
    messages.append({"role": "user", "content": normalize_transcript(transcript)})

    # 3) Agent loop
    executed, retries, force = set(), 0, False
    for step in range(MAX_STEPS):
        if time.time() - start_time > TIME_BUDGET:
            log["stop"] = "timeout"; break

        call, raw = llm.step(messages, force_call=force)
        entry = {"step": step, "raw": raw, "call": call}
        log["steps"].append(entry)

        if call is None:
            log["stop"] = "parse_failed" if force else "model_done"; break

        sig = json.dumps(call, sort_keys=True, ensure_ascii=False)
        if sig in executed:
            log["stop"] = "duplicate_call"; break

        v = executor.validate(call)
        entry["validate"] = v
        if not v.get("ok", False):
            retries += 1
            if retries > MAX_VALIDATE_RETRIES:
                log["stop"] = "validate_failed"; break
            messages.append(call_message(call))
            messages.append(tool_message(v))
            force = True               # sau lỗi validate: bắt buộc sinh lại một tool call
            continue

        executed.add(sig)
        result = executor.execute_tool(call)
        entry["result"] = result
        messages.append(call_message(call))
        messages.append(tool_message(result))
        force = False

        if call["name"] == "sys.ask_missing_info":
            log["stop"] = "ask_missing_info"; break
    else:
        log["stop"] = "max_steps"

    return transcript, log


def main():
    set_seed(42)
    os.makedirs(RESULT_DIR, exist_ok=True)
    print("Kết quả ghi vào:", RESULT_DIR, "| id val:", None if VAL_IDS is None else len(VAL_IDS))

    print("Đang tải các mô hình...")
    asr = ASRModule(ASR_MODEL_PATH)
    pb = PromptBuilder(f"{BASE_DIR}/{SPLIT}_tools_catalog.json")
    adapter = LLM_ADAPTER if os.path.isdir(LLM_ADAPTER) else None
    print("LLM adapter:", adapter)
    llm = LLMAgent(LLM_MODEL_PATH, adapter_path=adapter)
    print("Tải mô hình xong. Bắt đầu xử lý...")

    sub_f = open(f"{RESULT_DIR}/submission.jsonl", "w", encoding="utf-8")
    asr_f = open(os.devnull if DOCKER_DATA else f"{RESULT_DIR}/asr_logs.jsonl", "w", encoding="utf-8")
    llm_f = open(os.devnull if DOCKER_DATA else f"{RESULT_DIR}/llm_logs.jsonl", "w", encoding="utf-8")

    n, total = 0, 0.0
    with open(f"{BASE_DIR}/{SPLIT}.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            if LIMIT and n >= LIMIT:
                break
            start = time.time()
            sample = json.loads(line)
            if VAL_IDS is not None and sample["id"] not in VAL_IDS:
                continue
            executor = EnvironmentExecutor(SPLIT, sample["id"], root_dir=DATA_ROOT)

            transcript, log = "", {"id": sample["id"], "steps": []}
            try:
                transcript, log = run_sample(sample, asr, pb, llm, executor, start)
            except Exception as e:
                print(f"\n[LỖI] {sample['id']}: {e}")
                traceback.print_exc()
                log["error"] = str(e)

            tool_calls, state_hash = executor.get_final_submission_data()
            sub_f.write(json.dumps({"id": sample["id"], "tool_calls": tool_calls,
                                    "state_hash": state_hash}, ensure_ascii=False) + "\n")
            asr_f.write(json.dumps({"id": sample["id"], "audio": sample.get("audio"),
                                    "transcript": transcript}, ensure_ascii=False) + "\n")
            llm_f.write(json.dumps(log, ensure_ascii=False, default=str) + "\n")
            for fh in (sub_f, asr_f, llm_f):
                fh.flush()

            n += 1; el = time.time() - start; total += el
            print(f"[{n}] {sample['id']} | {el:.1f}s | tools={log.get('n_tools')} "
                  f"| calls={len(tool_calls)} | stop={log.get('stop')} | {transcript}")

    for fh in (sub_f, asr_f, llm_f):
        fh.close()
    if n:
        print(f"\nXong {n} sample, trung bình {total / n:.1f}s/sample.")


if __name__ == "__main__":
    main()