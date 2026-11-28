"""LoRA fine-tune PhoWhisper-medium trên train (bản sửa).

Khác bản cũ:
  - bỏ 8-bit (bf16 + LoRA đủ cho GPU ~8 GB, ổn định hơn)
  - nhãn dựng thủ công: <|startoftranscript|><|vi|><|transcribe|><|notimestamps|> ... <|endoftext|>,
    decoder_input = ids[:-1], target = ids[1:]  (không còn lỗi cắt BOS sai)
  - tách validation theo sample (10%), chọn model theo WER trên val, không theo loss
  - đo WER của model gốc trước (epoch 0) để biết LoRA có thật sự tốt hơn không
  - dùng thêm audio các lượt trước trong history nếu có nhãn
  - cuối cùng merge adapter và lưu model đầy đủ -> asr_module.py nạp trực tiếp được

Chạy:  python fine_tune_asr.py
Sau đó đặt ASR_MODEL_PATH = "./models/PhoWhisper-medium-lora-merged" trong main.py
và chạy lại:  python eval_asr.py 100 ./models/PhoWhisper-medium-lora-merged
(lưu ý: eval_asr lấy mẫu ngẫu nhiên từ train, có thể trùng mẫu train của LoRA -> số liệu đáng tin hơn là WER val in ra ở đây)
"""
import json
import os
import random
import re
import unicodedata

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from tqdm import tqdm
from transformers import (WhisperForConditionalGeneration, WhisperProcessor,
                          get_cosine_schedule_with_warmup)

BASE_MODEL = "./models/PhoWhisper-medium"
TRAIN_JSONL = "data/train/train.jsonl"
BASE_DIR = "data/train"
ADAPTER_DIR = "./models/phowhisper-lora-adapter"
MERGED_DIR = "./models/PhoWhisper-medium-lora-merged"

EPOCHS = 3
LR = 1e-4
BATCH = 4
ACCUM = 4
VAL_RATIO = 0.1
SEED = 42
MAX_LABEL_LEN = 128


def nfc(s):
    return unicodedata.normalize("NFC", s or "").strip()


def norm_words(s):
    s = nfc(s).lower()
    return re.sub(r"[^\w\s]", " ", s).split()


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def load_items():
    """(đường dẫn audio, transcript, id sample gốc). Gồm cả audio các lượt trước nếu có nhãn."""
    items, seen = [], set()
    for line in open(TRAIN_JSONL, encoding="utf-8"):
        if not line.strip():
            continue
        s = json.loads(line)
        cands = [(s.get("audio"), s.get("audio_text"))]
        for t in s.get("history") or []:
            if isinstance(t, dict):
                cands.append((t.get("audio"), t.get("audio_text") or t.get("text")))
        for a, txt in cands:
            if not a or not txt:
                continue
            p = os.path.join(BASE_DIR, a)
            if p in seen or not os.path.exists(p):
                continue
            seen.add(p)
            items.append((p, nfc(txt), s["id"]))
    return items


class ASRDataset(torch.utils.data.Dataset):
    def __init__(self, items, proc, prefix_ids, eos_id, train):
        self.items, self.proc, self.prefix, self.eos, self.train = items, proc, prefix_ids, eos_id, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, text, _ = self.items[i]
        wav, _ = librosa.load(path, sr=16000)
        if self.train:  # tăng cường nhẹ: đổi âm lượng + nhiễu nhỏ
            wav = wav * random.uniform(0.7, 1.3)
            wav = wav + np.random.randn(len(wav)).astype(np.float32) * random.uniform(0, 0.003)
        feats = self.proc.feature_extractor(wav, sampling_rate=16000,
                                            return_tensors="np").input_features[0]
        body = self.proc.tokenizer(text, add_special_tokens=False).input_ids
        ids = (self.prefix + body)[: MAX_LABEL_LEN - 1] + [self.eos]
        return torch.tensor(feats), ids, text


def collate(batch):
    feats = torch.stack([b[0] for b in batch])
    L = max(len(b[1]) for b in batch)
    pad = batch[0][1][-1]  # eos làm pad cho decoder input
    dec = torch.full((len(batch), L - 1), pad, dtype=torch.long)
    lab = torch.full((len(batch), L - 1), -100, dtype=torch.long)
    for i, (_, ids, _) in enumerate(batch):
        dec[i, : len(ids) - 1] = torch.tensor(ids[:-1])
        lab[i, : len(ids) - 1] = torch.tensor(ids[1:])
        lab[i, :3] = -100  # <|vi|>, <|transcribe|>, <|notimestamps|> cố định, không cần học
    return feats, dec, lab, [b[2] for b in batch]


@torch.no_grad()
def eval_wer(model, proc, loader):
    model.eval()
    errs = words = 0
    for feats, _, _, texts in tqdm(loader, desc="Val WER", leave=False):
        gen = model.generate(input_features=feats.cuda().to(model.dtype), language="vi",
                             task="transcribe", max_new_tokens=128, num_beams=1, use_cache=True)
        for hyp, ref in zip(proc.batch_decode(gen, skip_special_tokens=True), texts):
            r = norm_words(ref)
            errs += edit_distance(r, norm_words(hyp)); words += len(r)
    model.train()
    return errs / max(1, words)


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    proc = WhisperProcessor.from_pretrained(BASE_MODEL)
    tok = proc.tokenizer
    prefix = tok.convert_tokens_to_ids(
        ["<|startoftranscript|>", "<|vi|>", "<|transcribe|>", "<|notimestamps|>"])
    eos = tok.eos_token_id

    items = load_items()
    base_ids = sorted({i[2] for i in items})
    random.Random(SEED).shuffle(base_ids)
    val_ids = set(base_ids[: max(1, int(len(base_ids) * VAL_RATIO))])
    train_items = [i for i in items if i[2] not in val_ids]
    val_items = [i for i in items if i[2] in val_ids]
    print(f"audio train={len(train_items)} val={len(val_items)}")

    tr_loader = torch.utils.data.DataLoader(
        ASRDataset(train_items, proc, prefix, eos, True), batch_size=BATCH, shuffle=True,
        collate_fn=collate, num_workers=2)
    va_loader = torch.utils.data.DataLoader(
        ASRDataset(val_items, proc, prefix, eos, False), batch_size=8,
        collate_fn=collate, num_workers=2)

    model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL, dtype=torch.bfloat16).cuda()
    model.config.use_cache = False
    model.generation_config.forced_decoder_ids = None
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]))
    model.print_trainable_parameters()

    best = eval_wer(model, proc, va_loader)  # epoch 0: WER của model gốc (LoRA khởi tạo = 0)
    print(f"Val WER model gốc (epoch 0) = {best:.4f}")
    saved = False

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    total = EPOCHS * (len(tr_loader) // ACCUM + 1)
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * total), total)

    model.train()
    for ep in range(EPOCHS):
        run, n = 0.0, 0
        bar = tqdm(tr_loader, desc=f"Epoch {ep + 1}/{EPOCHS}")
        for k, (feats, dec, lab, _) in enumerate(bar, 1):
            logits = model(input_features=feats.cuda().to(torch.bfloat16),
                           decoder_input_ids=dec.cuda()).logits.float()
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), lab.cuda().reshape(-1),
                                   ignore_index=-100)
            (loss / ACCUM).backward()
            run += loss.item(); n += 1
            if k % ACCUM == 0 or k == len(tr_loader):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                bar.set_postfix(loss=f"{run / n:.3f}"); run, n = 0.0, 0
        wer = eval_wer(model, proc, va_loader)
        print(f"Epoch {ep + 1}: val WER = {wer:.4f} (tốt nhất trước đó {best:.4f})")
        if wer < best:
            best, saved = wer, True
            model.save_pretrained(ADAPTER_DIR)
            print(f"Đã lưu adapter -> {ADAPTER_DIR}")

    if not saved:
        print("LoRA không cải thiện WER val so với model gốc -> không lưu. Giữ PhoWhisper gốc.")
        return

    del model, opt
    torch.cuda.empty_cache()
    base = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL, dtype=torch.float16)
    merged = PeftModel.from_pretrained(base, ADAPTER_DIR).merge_and_unload()
    merged.save_pretrained(MERGED_DIR)
    proc.save_pretrained(MERGED_DIR)
    print(f"Đã merge và lưu model đầy đủ -> {MERGED_DIR} (val WER tốt nhất {best:.4f})")


if __name__ == "__main__":
    main()