"""
zeqi_trainkit.argflow
-------------------

提供简化的命令行参数处理和配置管理工具，让参数流转更加流畅。

主要功能：
- cli_entry: 装饰器，将普通函数自动改造为支持命令行参数的函数
- resolve_config: 融合dataclass配置、YAML文件和命令行参数

特性：
- 自动类型转换 (int/float/bool/str)
- 支持多种配置来源 (默认值、YAML文件、命令行参数)
- 动态参数支持 (未在类或函数中预定义的参数)
- 无需手写argparse代码
- 配置优先级：命令行参数 > YAML文件 > 默认值

使用示例：
    # 作为函数装饰器
    from zeqi_trainkit.argflow import cli_entry
    
    @cli_entry
    def train(batch_size=16, lr=1e-4, **kwargs):
        print(f"训练批次大小: {batch_size}, 学习率: {lr}")
        print(f"额外参数: {kwargs}")
    
    # 作为配置解析器
    from zeqi_trainkit.argflow import resolve_config
    from dataclasses import dataclass
    
    @dataclass
    class Config:
        batch_size: int = 16
        lr: float = 1e-4
    
    config = resolve_config(Config)
"""

from .auto_cli import cli_entry
from .auto_config import resolve_config

__version__ = '1.0.0'

__all__ = ['cli_entry', 'resolve_config', '__version__']
