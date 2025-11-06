"""
my_trainkit.auto_config
-----------------------

提供一个自动化配置解析工具：
- 基于 dataclass 定义配置类
- 支持 IDE 运行（默认配置）
- 支持 Console 运行（命令行 key=value 覆盖）
- 支持 YAML 配置文件 (config=xxx.yaml)
- 支持 动态参数（类里未定义的字段）

使用方法：
-----------
1. IDE 模式 (train_ide.py)
   ------------------------
   from my_trainkit.auto_config import resolve_config
   from dataclasses import dataclass

   @dataclass
   class TrainConfig:
       batch_size: int = 16
       lr: float = 1e-4
       epochs: int = 10
       device: str = "cuda"

   if __name__ == "__main__":
       config = resolve_config(TrainConfig)
       print(config)

   ------------------------

2. Console 模式 (train_console.py)
   --------------------------------
   python train_console.py batch_size=32 lr=1e-3 device=cuda:1 note="实验1"

   输出:
       TrainConfig(batch_size=32, lr=0.001, epochs=10, device='cuda:1', note='实验1')

   --------------------------------

3. YAML 模式 (train_console.py)
   ------------------------------
   # train.yaml
   batch_size: 64
   lr: 2e-4
   epochs: 100
   device: cuda:0

   命令行运行：
       python train_console.py config=train.yaml lr=1e-4

   输出:
       TrainConfig(batch_size=64, lr=0.0001, epochs=100, device='cuda:0')

支持特性：
-----------
- 自动识别类型 (int/float/bool/str)
- 动态参数接收（保存为 str）
- YAML 文件加载 + 命令行覆盖
"""

import sys
import yaml
from dataclasses import fields, asdict, is_dataclass


def _load_yaml(path: str) -> dict:
    """加载 YAML 配置文件"""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_config(cls):
    """
    将 dataclass 风格的 Config 类与命令行参数/YAML 融合，生成最终可用配置。

    参数
    ----
    cls : dataclass class
        你的配置类，例如 TrainConfig。

    返回
    ----
    config : cls 实例
        包含默认值 + YAML 文件 + 命令行覆盖的最终配置。
    """
    if not is_dataclass(cls):
        raise TypeError("resolve_config 需要 dataclass 类型作为输入")

    # 1) IDE 模式：没有命令行参数
    if len(sys.argv) == 1:
        print("[INFO] IDE 模式运行，使用默认配置")
        return cls()

    # 2) Console 模式：解析参数
    kwargs = {}
    valid_fields = {f.name: f.type for f in fields(cls)}

    yaml_config = {}
    cli_args = sys.argv[1:]

    for arg in cli_args:
        if "=" not in arg:
            raise ValueError(f"参数格式错误: {arg}, 必须是 key=value")

        k, v = arg.split("=", 1)

        # 先处理 config=xxx.yaml
        if k == "config":
            yaml_config = _load_yaml(v)
            continue

        # 已定义字段 → 类型转换
        if k in valid_fields:
            f_type = valid_fields[k]
            try:
                if f_type == int:
                    v = int(v)
                elif f_type == float:
                    v = float(v)
                elif f_type == bool:
                    v = v.lower() in ["true", "1", "yes"]
                else:
                    v = str(v)
            except Exception as e:
                raise ValueError(f"参数 {k} 类型转换失败: {e}")
        else:
            # 动态参数
            print(f"[WARN] 检测到动态参数 {k}={v}")
            v = str(v)

        kwargs[k] = v

    # 默认配置
    base_config = asdict(cls())

    # 合并逻辑：默认值 < YAML < CLI
    merged = {**base_config, **yaml_config, **kwargs}

    return cls(**merged)
