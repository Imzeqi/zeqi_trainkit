"""
my_trainkit.auto_cli (增强版)
---------------------------

提供一个装饰器/工具，可以把任何带参数的函数，自动改造成支持命令行覆盖。
支持动态参数（extra_args），无需手写 argparse。

特性：
- 自动解析函数参数（inspect.signature）
- 支持 int / float / bool / str 类型
- 支持默认值和命令行覆盖
- 支持动态参数：
  * 函数有 **kwargs → 动态参数直接进入 kwargs
  * 函数没有 **kwargs → 自动传递 extra_args=dict()
"""

import sys
import inspect


def _convert_value(v: str, target_type):
    """尝试将字符串 v 转换为目标类型"""
    if target_type == bool:
        return v.lower() in ["true", "1", "yes"]
    try:
        return target_type(v)
    except Exception:
        return v  # fallback 为 str


def cli_entry(func):
    """
    装饰器：把一个带参数的函数，改造成支持命令行覆盖 + 动态参数。

    使用方法：
    ----------
    @cli_entry
    def train(batch_size=16, lr=1e-4, note="", **kwargs):
        print(batch_size, lr, note, kwargs)

    命令行：
        python train.py batch_size=32 lr=1e-3 new_flag=hello debug=true
    """
    sig = inspect.signature(func)
    params = sig.parameters
    has_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    def wrapper(*args, **kwargs):
        # 没有命令行参数 → 直接用默认值
        if len(sys.argv) == 1:
            return func(*args, **kwargs)

        cli_kwargs = {}
        extra_args = {}

        for arg in sys.argv[1:]:
            if "=" not in arg:
                raise ValueError(f"参数格式错误: {arg}, 必须是 key=value")
            k, v = arg.split("=", 1)

            if k in params:
                param = params[k]
                anno = param.annotation
                default = param.default
                target_type = str
                if anno != inspect._empty:
                    target_type = anno
                elif default != inspect._empty:
                    target_type = type(default)
                cli_kwargs[k] = _convert_value(v, target_type)
            else:
                # 动态参数
                if has_kwargs:
                    cli_kwargs[k] = v
                else:
                    print(f"[WARN] 检测到动态参数 {k}={v} (存入 extra_args)")
                    extra_args[k] = v

        # 构建默认参数
        merged = {k: v.default for k, v in params.items() if v.default != inspect._empty}
        merged.update(kwargs)
        merged.update(cli_kwargs)

        # 如果函数没有 **kwargs，则把动态参数打包到 extra_args
        if not has_kwargs and "extra_args" in params:
            merged["extra_args"] = extra_args

        return func(**merged)

    return wrapper

