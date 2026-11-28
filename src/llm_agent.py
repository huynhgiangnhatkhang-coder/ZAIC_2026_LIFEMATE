import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


class LLMAgent:
    def __init__(self, model_path, adapter_path=None, max_new_tokens=256, load_4bit=None):
        # Mặc định: tự bật 4-bit nếu GPU < 12 GB (máy dev), tắt trên A30
        if load_4bit is None:
            if torch.cuda.is_available():
                load_4bit = torch.cuda.get_device_properties(0).total_memory / 1e9 < 12
            else:
                load_4bit = False

        self.tok = AutoTokenizer.from_pretrained(model_path)
        kwargs = {"device_map": "cuda" if torch.cuda.is_available() else "cpu"}
        if load_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        else:
            kwargs["dtype"] = torch.bfloat16

        self.model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
        if adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
            if not load_4bit:
                self.model = self.model.merge_and_unload()
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    # ------------------------------------------------------------------
    @staticmethod
    def _parse(resp):
        m = _TOOL_CALL_RE.search(resp)
        blob = m.group(1) if m else None
        if blob is None:  # dự phòng: JSON thô không có thẻ
            s, e = resp.find("{"), resp.rfind("}")
            if s != -1 and e > s and '"name"' in resp[s:e + 1]:
                blob = resp[s:e + 1]
        if blob is None:
            return None
        try:
            call = json.loads(blob)
            if isinstance(call.get("function"), dict):
                call = call["function"]
            args = call.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict):
                args = {}
            # gold không bao giờ truyền null -> bỏ hết giá trị None
            args = {k: v for k, v in args.items() if v is not None}
            return {"name": call["name"], "arguments": args}
        except Exception:
            return None

    @torch.no_grad()
    def step(self, messages, tools=None, force_call=False):
        """Sinh 1 bước. Trả về (call | None, raw_text).
        force_call=True: điền sẵn đầu <tool_call> để model buộc phải sinh tool call (dùng khi sửa lỗi)."""
        kw = {"tools": tools} if tools else {}
        text = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, **kw)
        prefix = '<tool_call>\n{"name": "' if force_call else ""
        inp = self.tok([text + prefix], return_tensors="pt").to(self.model.device)
        out = self.model.generate(**inp, max_new_tokens=self.max_new_tokens,
                                  do_sample=False, pad_token_id=self.tok.eos_token_id)
        resp = prefix + self.tok.decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=True)
        return self._parse(resp), resp