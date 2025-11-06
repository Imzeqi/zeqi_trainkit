"""
回调接口（Callback）模块
-------------------------
定义训练流程的事件回调基类，Trainer 在关键时机触发对应的方法。
通过继承 Callback 并覆写所需方法，用户可以插入自定义逻辑（指标汇报、可视化、告警等），
而不修改 Trainer 主流程的代码。
"""
from typing import Any


class Callback:
    """
    训练流程事件回调基类。

    可按需覆写以下方法；Trainer 在相应时机触发。
    """

    def on_train_start(self, trainer: Any) -> None:
        """训练开始事件。

        参数：
        - trainer: 当前 Trainer 实例，用于访问训练状态与接口。
        """
        pass

    def on_epoch_start(self, trainer: Any, epoch: int) -> None:
        """Epoch 开始事件（epoch 模式）。

        参数：
        - trainer: 当前 Trainer 实例。
        - epoch: 当前轮次编号（从 1 开始）。
        """
        pass

    def on_step_end(self, trainer: Any, step: int, logs: dict[str, Any]) -> None:
        """单步结束事件（step 模式或通用步进回调）。

        参数：
        - trainer: 当前 Trainer 实例。
        - step: 全局步编号（从 1 开始）。
        - logs: 本步的指标或摘要信息，例如 {"loss": 0.123}。
        """
        pass

    def on_validation_end(self, trainer: Any, tag: str, metrics: dict[str, Any]) -> None:
        """验证结束事件。

        参数：
        - trainer: 当前 Trainer 实例。
        - tag: 验证标签（例如 "epoch_1" 或 "step_100"）。
        - metrics: 验证指标字典，例如 {"val_loss": 0.456}。
        """
        pass

    def on_save_checkpoint(self, trainer: Any, tag: str, path: str) -> None:
        """保存 checkpoint 事件。

        参数：
        - trainer: 当前 Trainer 实例。
        - tag: 保存标签（例如 "epoch_1" 或 "step_100"）。
        - path: 写出的 checkpoint 文件路径。
        """
        pass

    def on_exception(self, trainer: Any, exc: Exception) -> None:
        """训练过程中捕获到异常时触发的事件。

        参数：
        - trainer: 当前 Trainer 实例。
        - exc: 捕获的异常对象，用于诊断或上报。
        """
        pass

    def on_train_end(self, trainer: Any) -> None:
        """训练结束事件（无论是否异常退出，都会触发）。

        参数：
        - trainer: 当前 Trainer 实例。
        """
        pass