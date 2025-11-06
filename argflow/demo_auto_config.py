"""
demo_auto_config.py
-------------------

演示 my_trainkit.auto_config 的用法：
1. IDE 模式：直接运行，使用默认值
2. Console 模式：命令行传参覆盖
3. YAML 模式：加载配置文件并支持命令行覆盖
"""

from dataclasses import dataclass
from .auto_config import resolve_config


@dataclass
class TrainConfig:
    # ==== 基础训练参数 ====
    batch_size: int = 16
    lr: float = 1e-4
    epochs: int = 10
    device: str = "cuda"

    # ==== 可选扩展参数 ====
    exp_name: str = "demo_exp"
    note: str = ""  # 备注信息，可以通过命令行动态修改


def main():
    # 自动解析：IDE / Console / YAML
    config = resolve_config(TrainConfig)

    print("====== 最终配置 ======")
    print(config)

    # 模拟训练逻辑
    print("\n[TRAIN] 开始训练 ...")
    print(f"- 实验名: {config.exp_name}")
    print(f"- 设备: {config.device}")
    print(f"- 批大小: {config.batch_size}")
    print(f"- 学习率: {config.lr}")
    print(f"- 训练轮数: {config.epochs}")
    if config.note:
        print(f"- 备注: {config.note}")


if __name__ == "__main__":
    main()
