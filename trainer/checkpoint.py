"""
Checkpoint 管理模块
--------------------
提供统一的训练状态保存与恢复能力，包括：
- 保存：模型权重、优化器、调度器、AMP scaler、训练状态、配置与额外信息；
- 加载：从指定路径或 best 文件恢复；
- 导出：将完整 checkpoint 裁剪为仅包含模型权重的文件（*_weights.pt）。

设计目标是让训练过程具备可恢复性与可追溯性，同时暴露简洁的一致接口。
"""
from __future__ import annotations
import os
import datetime as _dt
from typing import Any

try:
    import torch
except Exception:
    torch = None  # type: ignore

from .types import TrainState, TrainConfig
from .utils import ensure_dir, normpath


class CheckpointManager:
    def __init__(self, dir_path: str | None, prefix: str = "ckpt") -> None:
        """初始化 checkpoint 管理器。
        - dir_path: 保存目录；None 时默认使用 ./checkpoints
        - prefix: 文件名前缀（如 ckpt_step_10.pt/ckpt_epoch_1.pt）
        """
        self.dir_path = normpath(dir_path or "./checkpoints")
        self.prefix = prefix
        ensure_dir(self.dir_path)

    def _ts(self) -> str:
        """返回当前时间戳字符串（YYYY-MM-DDTHH-MM-SS）。"""
        return _dt.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")

    def _make_path(self, tag: str) -> str:
        """根据 tag 生成 checkpoint 完整文件路径。"""
        name = f"{self.prefix}_{tag}.pt"
        return os.path.join(self.dir_path, name)

    def save(self,
             tag: str,
             *,
             model: Any,
             optimizer: Any | None = None,
             scheduler: Any | None = None,
             scaler: Any | None = None,
             train_state: TrainState | None = None,
             config: TrainConfig | None = None,
             is_best: bool = False,
             extra: dict[str, Any] | None = None) -> str:
        """保存一次训练快照，返回写出的文件路径。
        必含字段：model.state_dict()。其余 optimizer/scheduler/scaler/train_state/config/extra 均为可选。
        若 is_best=True，则同时写出一个以 prefix_best.pt 命名的文件供快速恢复。
        """
        if torch is None:
            raise RuntimeError("未检测到 torch，请安装并在可用环境中调用 CheckpointManager.save")
        path = self._make_path(tag)
        ensure_dir(self.dir_path)
        payload: dict[str, Any] = {
            "format_version": 1,
            "timestamp": self._ts(),
            "model": getattr(model, 'state_dict', lambda: {})(),
            "optimizer": getattr(optimizer, 'state_dict', lambda: None)() if optimizer is not None else None,
            "scheduler": getattr(scheduler, 'state_dict', lambda: None)() if scheduler is not None else None,
            "scaler": getattr(scaler, 'state_dict', lambda: None)() if scaler is not None else None,
            "train_state": train_state.to_dict() if train_state is not None else None,
            "config": config.to_yaml_dict() if config is not None else None,
            "extra": extra or {},
        }
        torch.save(payload, path)
        # best 命名策略（简化）：额外软链接/硬复制可按需实现，这里直接另存一个 best 文件
        if is_best:
            best_path = os.path.join(self.dir_path, f"{self.prefix}_best.pt")
            try:
                torch.save(payload, best_path)
            except Exception:
                pass
        return path

    def load(self, path: str) -> dict[str, Any]:
        """从指定路径加载 checkpoint，返回原始字典对象。"""
        if torch is None:
            raise RuntimeError("未检测到 torch，请安装并在可用环境中调用 CheckpointManager.load")
        obj = torch.load(path, map_location="cpu")
        if not isinstance(obj, dict):
            raise ValueError("checkpoint 格式不正确：期望为 dict")
        return obj

    def load_best(self) -> dict[str, Any] | None:
        """尝试加载 prefix_best.pt，若不存在则返回 None。"""
        path = os.path.join(self.dir_path, f"{self.prefix}_best.pt")
        if os.path.exists(path):
            return self.load(path)
        return None

    @staticmethod
    def export_weights(src_path: str, dst_path: str | None = None) -> str:
        """将包含完整训练状态的 checkpoint 裁剪为仅模型权重文件。
        - src_path: 原始 checkpoint 路径（包含 model/optimizer/scheduler/scaler/train_state 等）
        - dst_path: 目标保存路径（若为 None，则在同目录下生成 *_weights.pt 文件）
        返回实际写出的文件路径。
        """
        try:
            import torch
        except Exception as e:
            raise RuntimeError("未检测到 torch，请安装后再调用 export_weights") from e
        obj = torch.load(src_path, map_location="cpu")
        if not isinstance(obj, dict):
            raise ValueError("checkpoint 格式不正确：期望为 dict")
        model_sd = obj.get("model")
        if model_sd is None:
            raise ValueError("checkpoint 中未找到 'model' 权重")
        # 目标路径
        if dst_path is None:
            base, ext = os.path.splitext(src_path)
            dst_path = base + "_weights.pt"
        # 写出
        torch.save(model_sd, dst_path)
        return dst_path