"""
demo_auto_cli.py
----------------

演示 my_trainkit.auto_cli (增强版) 的用法：
1. 函数有 **kwargs
2. 函数无 **kwargs，但定义了 extra_args: dict
"""

from .auto_cli import cli_entry


# ===== 场景 1：函数有 **kwargs =====
@cli_entry
def train_with_kwargs(batch_size: int = 16, lr: float = 1e-4, epochs: int = 10, **kwargs):
    print("====== train_with_kwargs ======")
    print("batch_size:", batch_size)
    print("lr:", lr)
    print("epochs:", epochs)
    print("动态参数 kwargs:", kwargs)
    print()


# ===== 场景 2：函数无 **kwargs，但有 extra_args =====
@cli_entry
def train_with_extra(batch_size: int = 16, lr: float = 1e-4, note: str = "", extra_args: dict = None):
    print("====== train_with_extra ======")
    print("batch_size:", batch_size)
    print("lr:", lr)
    print("note:", note)
    print("动态参数 extra_args:", extra_args)
    print()


if __name__ == "__main__":
    # 可以分别注释/启用测试不同函数
    train_with_kwargs()
    # train_with_extra()
