import os
import sys


class EnvironmentExecutor:
    """Bọc ToolEnv của ban tổ chức. Chỉ dùng validate/call/get_tool_calls/get_state_hash."""

    def __init__(self, split, sample_id, root_dir):
        split_path = os.path.join(root_dir, split)
        if split_path not in sys.path:
            sys.path.insert(0, split_path)

        from zaic_tools import ToolEnv  # import sau khi đã thêm path

        # đúng 1 ToolEnv cho mỗi sample
        self.env = ToolEnv(split, sample_id, root=root_dir)

    def validate(self, tool_call):
        """Kiểm tra tham số theo schema, không thực thi."""
        try:
            return self.env.validate(tool_call["name"], tool_call["arguments"])
        except Exception as e:
            return {"ok": False, "error": f"validate exception: {e}"}

    def execute_tool(self, tool_call):
        """Thực thi call thật (call được log, kể cả khi lỗi)."""
        try:
            return self.env.call(tool_call["name"], tool_call["arguments"])
        except Exception as e:
            return {"ok": False, "error": f"call exception: {e}"}

    def get_final_submission_data(self):
        return self.env.get_tool_calls(), self.env.get_state_hash()