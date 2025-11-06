# ZeQi TrainKit - 深度学习训练工具包
# 统一导入接口，方便用户使用

# ===== 训练核心模块 =====
from .trainer.trainloop import (
    train_unified,           # 统一训练主循环（支持 epoch/step 模式）
    save_checkpoint,         # 检查点保存
    default_logger,          # 默认日志记录器
    ManualStopper,           # 手动早停机制
    MetricTracker,           # 指标跟踪器
)

from .trainer.trainer_utils import (
    train_step_core,         # 单步训练核心函数
    evaluate,                # 模型评估函数
    save_checkpoint as save_checkpoint_utils,  # 检查点保存工具函数
)
from .trainer.lr_lambda import make_lr_lambda

# ===== 日志记录模块 =====
from .logger.zeqi_train_logger import (
    zeqi_train_logger,       # 训练日志记录器（JSONL + 滚动 + 线程安全）
)

# ===== 模型冻结模块 =====
from .freezeflow.freezer import (
    freeze_layers,           # 分阶段冻结/解冻模型参数
)

from .initializer import initialize_layers

# ===== 版本信息 =====
__version__ = "2.0.0"
__author__ = "ZeQi"
__description__ = "深度学习训练工具包 - 提供统一的训练循环、日志记录、模型冻结等功能"

# ===== 便捷导入别名 =====
# 为常用功能提供简短别名
Train = train_unified
Logger = zeqi_train_logger
Freeze = freeze_layers
Evaluate = evaluate
TrainStep = train_step_core

# ===== 模块列表 =====
__all__ = [  # pyright: ignore[reportUnsupportedDunderAll]

    # 训练核心
    "train_unified",
    "train_step_core", 
    "evaluate",
    "save_checkpoint",
    "save_checkpoint_utils",
    "default_logger",
    "ManualStopper",
    "MetricTracker",
    "make_lr_lambda",
    
    # 日志记录
    "zeqi_train_logger",
    
    # 模型冻结
    "freeze_layers",
    
    # 模块初始化
    "initialize_layers"  # pyright: ignore[reportImplicitStringConcatenation]

    # 便捷别名
    "Train",
    "Logger", 
    "Freeze",
    "Evaluate",
    "TrainStep",
    
    # 元信息
    "__version__",
    "__author__",
    "__description__",
]