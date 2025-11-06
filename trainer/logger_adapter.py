"""
日志适配器模块（LoggerAdapter）
------------------------------
适配内部 zeqi_train_logger，使其以更易于 Trainer 使用的接口暴露：
- 元数据写入（配置、设备、数据集信息）；
- 训练指标与消息记录；
- 统一异常记录（ERROR/WARN/FATAL）；
- 图像保存与日志目录查询。
"""
from __future__ import annotations
from typing import Any
from logger.zeqi_train_logger import zeqi_train_logger


class LoggerAdapter:
    """对内部 zeqi_train_logger 的轻量封装，统一接口与类型注解。"""
    def __init__(self, inner: zeqi_train_logger) -> None:
        """构造适配器。
        - inner: 具体的 zeqi_train_logger 实例。
        """
        self.inner = inner

    @staticmethod
    def create(logger_name: str,
               log_freq: int,
               log_root_dir: str,
               task_name: str,
               **kwargs: Any) -> LoggerAdapter:
        """工厂方法：创建并返回 LoggerAdapter。
        - logger_name: 日志器名称（如 'train'/'debug'/'error'）
        - log_freq: 写日志的步频（用于内部滚动策略）
        - log_root_dir: 日志根目录
        - task_name: 任务名/子目录
        - kwargs: 透传给 zeqi_train_logger 的其他参数（如 max_file_mb、resume 等）
        """
        inner = zeqi_train_logger(
            logger_name=logger_name,
            log_freq=log_freq,
            log_root_dir=log_root_dir,
            task_name=task_name,
            **kwargs,
        )
        return LoggerAdapter(inner)

    def write_metadata(self,
                       config_snapshot: dict[str, Any] | None = None,
                       dataset_length: int | None = None,
                       device: str | None = None,
                       early_stop: bool | None = None,
                       extra: dict[str, Any] | None = None) -> None:
        """写入一次元数据快照，供可视化或后续分析。
        - config_snapshot: 训练配置（已序列化字典）
        - dataset_length: 训练集样本数量（可选）
        - device: 设备信息（如 'cuda:0'/'cpu'）
        - early_stop: 是否启用早停功能
        - extra: 其他附加信息
        """
        self.inner.write_metadata(
            dataset_length=dataset_length,
            total_epochs=(config_snapshot or {}).get("max_epochs"),
            early_stop=early_stop,
            device=device,
            hyper_params=config_snapshot or {},
            extra=extra,
        )

    def log_metrics(self,
                    step: int | None = None,
                    epoch: int | None = None,
                    metrics: dict[str, Any] | None = None,
                    **kwargs: Any) -> None:
        """记录训练或验证指标。
        - step/epoch: 关联的步或轮编号
        - metrics: 指标字典（如 {'loss': 0.123}）
        - kwargs: 其他透传参数
        """
        self.inner.log_metrics(step=step, epoch=epoch, metrics=metrics, **kwargs)

    def log_message(self, level: str, message: str) -> None:
        """写入文本消息。
        - level: 日志级别（如 'DEBUG'/'INFO'/'WARN'/'ERROR'）
        - message: 文本内容
        """
        self.inner.log_message(level, message)

    def log_exception(self,
                      *,
                      stage: str | None = None,
                      where: str | None = None,
                      exc_type: str | None = None,
                      exc_message: str | None = None,
                      traceback_text: str | None = None,
                      severity: str = "ERROR",
                      step: int | None = None,
                      epoch: int | None = None,
                      extra: dict[str, Any] | None = None) -> None:
        """记录一次异常信息。
        - stage: 发生阶段标识（如 'run'/'train_step'）
        - where: 发生位置（如 'scheduler.step'）
        - exc_type/exc_message: 异常类型与消息
        - traceback_text: 追踪文本
        - severity: 严重程度（'ERROR'/'WARN'/'FATAL'）
        - step/epoch: 关联的步或轮编号
        - extra: 附加上下文
        """
        self.inner.log_exception(
            stage=stage,
            where=where,
            exc_type=exc_type,
            exc_message=exc_message,
            traceback_text=traceback_text,
            severity=severity,
            step=step,
            epoch=epoch,
            extra=extra,
        )

    def save_image(self, img: Any, name: str) -> str:
        """保存图像并返回保存路径。"""
        return self.inner.save_image(img, name)

    def mark_finished(self) -> None:
        """标记日志流程结束（支持追加/恢复判断）。"""
        self.inner.mark_finished()

    def get_log_path(self) -> str:
        """获取主日志文件的路径（便于复用日志根目录与任务名）。"""
        return self.inner.get_log_path()