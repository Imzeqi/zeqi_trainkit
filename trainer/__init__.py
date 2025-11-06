"""trainer 包公开 API

该包聚合了训练配置、状态管理、检查点持久化、日志适配器、人工停止器以及统一的训练器。
推荐以 `from trainer import ...` 的方式使用下列对象：

- TrainConfig/TrainState：训练配置与运行状态的数据类
- confirm_or_write_config / write_yaml_file / load_yaml_file / get_config_file_path：配置文件的读取与写出工具
- CheckpointManager：保存/加载模型与优化器的检查点工具
- LoggerAdapter：统一结构化日志与图片保存适配器
- ManualStopper：通过文件标记进行人工停止检测
- Callback：训练流程的回调基类
- Trainer：高层训练器，封装训练、验证、保存与早停逻辑

"""

from .types import TrainConfig, TrainState
from .config_io import confirm_or_write_config, write_yaml_file, load_yaml_file, get_config_file_path
from .checkpoint import CheckpointManager
from .logger_adapter import LoggerAdapter
from .callbacks import Callback
from .manual_stop import ManualStopper
from .trainer import Trainer

__all__ = [
    "TrainConfig",
    "TrainState",
    "confirm_or_write_config",
    "write_yaml_file",
    "load_yaml_file",
    "get_config_file_path",
    "CheckpointManager",
    "LoggerAdapter",
    "Callback",
    "ManualStopper",
    "Trainer",
]