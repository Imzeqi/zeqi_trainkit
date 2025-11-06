"""
手动停止工具（ManualStopper）
--------------------------
通过约定的文件标志 stop.flag 控制训练过程的停止：
- 在训练循环中定期调用 check() 以检测停止请求；
- 可调用 reset() 删除标志，便于后续训练继续。
"""
from __future__ import annotations
import os


class ManualStopper:
    """
    文件标志触发的手动早停工具。

    - 在每个训练 step/epoch 结束时调用 check()；若检测到 stop.flag，则返回 True。
    - 可通过 reset() 删除标志文件以便下次训练。
    """

    def __init__(self, base_dir: str | None) -> None:
        """初始化手动停止器。
        - base_dir: 作为标志文件 stop.flag 的所在目录；默认当前目录。
        """
        self.base_dir = os.path.abspath(base_dir or ".")
        self.flag_path = os.path.join(self.base_dir, "stop.flag")

    def check(self) -> bool:
        """检查是否存在停止标志文件。
        返回: True 表示检测到 stop.flag，应停止训练；False 表示继续。
        """
        try:
            return os.path.exists(self.flag_path)
        except Exception:
            return False

    def reset(self) -> None:
        """删除停止标志文件（若存在），用于恢复后续训练。"""
        try:
            if os.path.exists(self.flag_path):
                os.remove(self.flag_path)
        except Exception:
            pass