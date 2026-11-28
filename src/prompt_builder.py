import json
import re
import unicodedata

# ----------------------------------------------------------------------
# Chuẩn hóa transcript bằng quy tắc (áp dụng CHUNG cho train và inference):
#  - chuỗi số đọc từng chữ số (số điện thoại, số vé số...) -> chữ số: "ba một năm hai tám bảy" -> 315287
#  - email đọc thành tiếng: "team chấm qa a còng example chấm test" -> team.qa@example.test
# LLM nhỏ hay bỏ rơi hoặc đảo chữ số và ký tự email, nên làm bằng quy tắc sẽ chắc hơn.
# ----------------------------------------------------------------------
_DIGITS = {"không": "0", "một": "1", "hai": "2", "ba": "3", "bốn": "4",
           "năm": "5", "sáu": "6", "bảy": "7", "tám": "8", "chín": "9"}
_DW = "|".join(sorted(_DIGITS, key=len, reverse=True))
# chuỗi >= 4 từ chữ số liên tiếp (cho phép dấu cách hoặc dấu phẩy giữa các nhóm)
_RUN_RE = re.compile(rf"(?<!\w)(?:{_DW})(?!\w)(?:[ ,]+(?:{_DW})(?!\w)){{3,}}", re.I)
_SEP = r"(?:chấm|gạch dưới|gạch ngang)"
_PART = rf"\w+(?:\s+{_SEP}\s+\w+)*"
_EMAIL_RE = re.compile(rf"(?<!\w)({_PART})\s+(?:a còng|a móc)\s+({_PART})(?!\w)", re.I)


def _email_part(part):
    part = re.sub(r"\s+chấm\s+", ".", part, flags=re.I)
    part = re.sub(r"\s+gạch dưới\s+", "_", part, flags=re.I)
    return re.sub(r"\s+gạch ngang\s+", "-", part, flags=re.I)


def normalize_transcript(text):
    text = unicodedata.normalize("NFC", text or "")
    text = _EMAIL_RE.sub(lambda m: f"{_email_part(m.group(1))}@{_email_part(m.group(2))}".lower(), text)
    text = _RUN_RE.sub(lambda m: "".join(_DIGITS[w.lower()] for w in re.findall(rf"(?:{_DW})", m.group(0), re.I)), text)
    return text



# ----------------------------------------------------------------------
# Hàm dùng chung cho inference (main.py) và dựng dữ liệu SFT.
# Giữ CHUNG một định dạng để train và chạy thật không bị lệch nhau.
# ----------------------------------------------------------------------
def call_message(call):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"type": "function",
                            "function": {"name": call["name"],
                                         "arguments": call.get("arguments", {})}}]}


def tool_message(payload):
    return {"role": "tool", "content": json.dumps(payload, ensure_ascii=False)}


def history_to_messages(history, transcribe=None, base_dir=None, prefer_audio=False):
    """Chuyển history thành messages, GIỮ cả tool call và kết quả của các lượt trước.
    Định dạng history (đã xác nhận từ train):
      {"role": "user", "audio": "...wav", "audio_text": "..."}
      {"role": "assistant", "text": "...", "tool_calls": [{"name","arguments"}], "tool_results": [...]}
    prefer_audio=True: lượt user có audio thì chạy ASR (giống lúc test), bỏ qua audio_text."""
    import os
    msgs = []
    for turn in history or []:
        if isinstance(turn, str):
            msgs.append({"role": "user", "content": normalize_transcript(turn)})
            continue
        if not isinstance(turn, dict):
            continue

        if turn.get("role") == "assistant":
            calls = turn.get("tool_calls") or []
            results = turn.get("tool_results") or []
            for k, c in enumerate(calls):
                if not isinstance(c, dict) or not c.get("name"):
                    continue
                msgs.append(call_message({"name": c["name"], "arguments": c.get("arguments") or {}}))
                msgs.append(tool_message(results[k] if k < len(results) else {"ok": True}))
            text = turn.get("text") or turn.get("content") or ""
            if text:
                msgs.append({"role": "assistant", "content": str(text)})
            continue

        text = ""
        if (prefer_audio or not (turn.get("audio_text") or turn.get("text") or turn.get("content"))) \
                and turn.get("audio") and transcribe and base_dir:
            path = os.path.join(base_dir, turn["audio"])
            if os.path.exists(path):
                text = transcribe(path)
        if not text:
            text = turn.get("audio_text") or turn.get("text") or turn.get("content") or ""
        if text:
            msgs.append({"role": "user", "content": normalize_transcript(str(text))})
    return msgs


class PromptBuilder:
    """Đọc catalog, lọc tool theo installed_apps, dựng system prompt dạng gọn."""

    def __init__(self, catalog_path):
        with open(catalog_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        tools = []
        if isinstance(raw, dict) and "apps" in raw:
            for app in raw["apps"]:
                app_id = app.get("id") or app.get("name") or ""
                for t in app.get("tools", []):
                    t = dict(t)
                    if "." not in t.get("name", "") and app_id:
                        t["name"] = f"{app_id}.{t['name']}"
                    t.setdefault("app", app_id)
                    tools.append(t)
        elif isinstance(raw, dict) and "tools" in raw:
            tools = list(raw["tools"])
        elif isinstance(raw, list):
            tools = list(raw)
        self.all_tools = tools

    # ------------------------------------------------------------------
    def tools_for(self, installed):
        """Trả về list tool (dict gốc của catalog) mà sample được phép gọi.
        installed_apps của đề: {app: {"tools": [tên tool, ...]}}. Chỉ lấy đúng tool được liệt kê."""
        allowed = set()
        if isinstance(installed, dict):
            for app, info in installed.items():
                listed = info.get("tools") if isinstance(info, dict) else None
                if listed:
                    allowed |= set(listed)
                else:  # không liệt kê -> lấy cả app
                    allowed |= {t["name"] for t in self.all_tools if t.get("app") == app}
        else:
            for a in installed or []:
                if isinstance(a, str):
                    allowed |= {t["name"] for t in self.all_tools if t.get("app") == a}
                elif isinstance(a, dict):
                    app = a.get("id") or a.get("name") or a.get("app")
                    listed = a.get("tools")
                    if listed:
                        allowed |= set(listed)
                    else:
                        allowed |= {t["name"] for t in self.all_tools if t.get("app") == app}
        allowed.add("sys.ask_missing_info")
        return [t for t in self.all_tools if t["name"] in allowed]

    # ------------------------------------------------------------------
    @staticmethod
    def render_tool(t):
        p = t.get("parameters", {}) or {}
        req = set(p.get("required", []))
        parts = []
        for k, v in (p.get("properties", {}) or {}).items():
            if v.get("enum"):
                ty = "|".join(map(str, v["enum"]))
            elif v.get("type") == "array":
                ty = "list[%s]" % (v.get("items", {}) or {}).get("type", "string")
            else:
                ty = v.get("type", "string")
            s = f"{k}{'*' if k in req else ''}:{ty}"
            if "x-ref" in v:
                s += f" ref={v['x-ref']}"
            if v.get("x-match"):
                s += " fuzzy"
            if v.get("description"):
                s += f" ({v['description']})"
            parts.append(s)
        line = f"{t['name']}[{t.get('kind', '')}]({', '.join(parts)})"
        if "x-one-of" in p:
            groups = " hoặc ".join("[" + ",".join(g) + "]" for g in p["x-one-of"])
            line += f" PHẢI điền ít nhất một nhóm: {groups}"
        line += f" - {t.get('description', '')}"
        if t.get("returns"):
            line += f" -> {t['returns']}"
        return line

    def system_prompt(self, context, tools):
        ctx = {k: v for k, v in (context or {}).items() if k != "installed_apps"}
        tools_txt = "\n".join(self.render_tool(t) for t in tools)
        return (
            "Bạn là trợ lý giọng nói điều khiển ứng dụng bằng cách gọi tool, mỗi lượt một tool. "
            "Câu lệnh là transcript giọng nói nên có thể sai nhẹ. "
            "Tra cứu bằng tool read trước khi gọi tool write; ID (ref=...) phải lấy từ kết quả tool, không bịa. "
            "Chỉ truyền tham số cần thiết, không truyền null. "
            "Nếu người dùng CHƯA nói một tham số bắt buộc (ngày, giờ, số tiền, loại...) và không suy ra được "
            "từ ngữ cảnh, lịch sử hay kết quả tra cứu thì gọi sys.ask_missing_info, TUYỆT ĐỐI không tự bịa giá trị. "
            "Cũng hỏi khi tra cứu ra nhiều kết quả mà không phân biệt được người dùng muốn cái nào. "
            "Mã sân bay dùng IATA 3 chữ (HAN, SGN, DAD...). "
            "Xong việc thì trả lời ngắn, không gọi tool nữa.\n\n"
            f"[TOOLS] (* = bắt buộc)\n{tools_txt}\n\n"
            f"[CONTEXT]\n{json.dumps(ctx, ensure_ascii=False)}"
        )