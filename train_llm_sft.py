"""QLoRA SFT cho Qwen2.5-3B-Instruct trên dữ liệu đa bước (data/sft_train.jsonl).

Tiết kiệm VRAM (chạy được trên GPU ~8 GB): 4-bit, gradient checkpointing, batch 1 + tích lũy,
và chỉ tính lm_head tại các vị trí assistant (tránh tạo logits cho cả chuỗi dài).

Chạy:  python train_llm_sft.py
"""
import json
import math
import random
import re

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from tqdm import tqdm
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          get_cosine_schedule_with_warmup)

MODEL_PATH = "./models/Qwen2.5-3B-Instruct"
DATA = "data/sft_train.jsonl"
OUT_DIR = "./models/qwen-sft-lora"
MAX_LEN = 8192
EPOCHS = 3
LR = 2e-4
GRAD_ACCUM = 16
VAL_RATIO = 0.1
SEED = 42

ASSISTANT_RE = re.compile(r"<\|im_start\|>assistant\n(.*?<\|im_end\|>)", re.S)


def encode(tok, messages):
    """Render bằng chat template; chỉ tính loss trên nội dung assistant (kể cả <|im_end|>)."""
    text = tok.apply_chat_template(messages, tokenize=False)
    spans = [m.span(1) for m in ASSISTANT_RE.finditer(text)]
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    labels = [-100] * len(ids)
    j = 0
    for i, (s, e) in enumerate(offs):
        while j < len(spans) and s >= spans[j][1]:
            j += 1
        if j < len(spans) and s >= spans[j][0] and e <= spans[j][1]:
            labels[i] = ids[i]
    return ids, labels


def load_examples(tok):
    rows = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]
    base_ids = sorted({r["id"].split("#")[0] for r in rows})
    random.Random(SEED).shuffle(base_ids)
    val_ids = set(base_ids[: max(1, int(len(base_ids) * VAL_RATIO))])  # tách theo sample gốc

    train, val, too_long = [], [], 0
    for r in tqdm(rows, desc="Tokenize"):
        ids, labels = encode(tok, r["messages"])
        if len(ids) > MAX_LEN:
            too_long += 1
            continue
        item = (torch.tensor(ids), torch.tensor(labels))
        (val if r["id"].split("#")[0] in val_ids else train).append(item)
    print(f"train={len(train)} val={len(val)} bỏ vì quá dài={too_long}")
    return train, val


def loss_fn(inner, ids, labels):
    ids = ids.unsqueeze(0).cuda()
    hidden = inner.model(input_ids=ids).last_hidden_state[0]      # [T, H]
    tgt = labels[1:].cuda()
    pos = (tgt != -100).nonzero(as_tuple=True)[0]                 # vị trí cần dự đoán
    logits = inner.lm_head(hidden[pos]).float()
    return F.cross_entropy(logits, tgt[pos])


@torch.no_grad()
def evaluate(inner, val):
    inner.eval()
    tot = sum(loss_fn(inner, i, l).item() for i, l in val)
    inner.train()
    return tot / max(1, len(val))


def main():
    random.seed(SEED); torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    train, val = load_examples(tok)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, device_map={"": 0}, dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    inner = model.base_model.model        # Qwen2ForCausalLM (đã gắn LoRA)
    inner.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    total_steps = math.ceil(len(train) * EPOCHS / GRAD_ACCUM)
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * total_steps), total_steps)

    best = float("inf")
    for ep in range(EPOCHS):
        random.shuffle(train)
        run, n = 0.0, 0
        bar = tqdm(train, desc=f"Epoch {ep + 1}/{EPOCHS}")
        for k, (ids, labels) in enumerate(bar, 1):
            loss = loss_fn(inner, ids, labels)
            (loss / GRAD_ACCUM).backward()
            run += loss.item(); n += 1
            if k % GRAD_ACCUM == 0 or k == len(train):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                bar.set_postfix(loss=f"{run / n:.4f}")
                run, n = 0.0, 0
        v = evaluate(inner, val)
        print(f"Epoch {ep + 1}: val_loss={v:.4f}")
        if v < best:                      # chỉ lưu khi val tốt hơn
            best = v
            model.save_pretrained(OUT_DIR)
            tok.save_pretrained(OUT_DIR)
            print(f"Đã lưu adapter -> {OUT_DIR}")


if __name__ == "__main__":
    main()