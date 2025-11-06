"""
通用工具函数模块
----------------
提供路径、时间戳与字典差异摘要等常用工具函数，供训练器各组件复用。
"""
from typing import Any
import os
import datetime as _dt


def ensure_dir(path: str) -> None:
    """确保目录存在。
    - path: 目录路径；若不存在则递归创建。
    """
    os.makedirs(path, exist_ok=True)


def normpath(path: str) -> str:
    """规范化路径字符串，失败时回退原值。
    - path: 原始路径字符串
    返回: 规范化后的路径（如将斜杠与上级目录统一处理）。
    """
    try:
        return os.path.normpath(path)
    except Exception:
        return path


def timestamp_str() -> str:
    """返回当前时间戳字符串（格式为 YYYYMMDD_HHMMSS）。"""
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def deep_diff(old: dict[str, Any], new: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, tuple[Any, Any]]]:
    """
    返回 (added, removed, changed)
      - added: 在 new 中新增的键 -> 值
      - removed: 在 old 中有而 new 中没有的键 -> 值
      - changed: 两者都存在但值不同的键 -> (old_val, new_val)

    仅对第一层键做摘要 diff（更深层次可通过 D/diff 查看完整 YAML）。
    """
    added: dict[str, Any] = {}
    removed: dict[str, Any] = {}
    changed: dict[str, tuple[Any, Any]] = {}
    old_keys = set(old.keys())
    new_keys = set(new.keys())
    for k in new_keys - old_keys:
        added[k] = new[k]
    for k in old_keys - new_keys:
        removed[k] = old[k]
    for k in old_keys & new_keys:
        if old[k] != new[k]:
            changed[k] = (old[k], new[k])
    return added, removed, changed


def format_diff(added: dict[str, Any], removed: dict[str, Any], changed: dict[str, tuple[Any, Any]]) -> str:
    """将摘要 diff（added/removed/changed）格式化为可读文本。
    - added: 新增键集合（键 -> 值）
    - removed: 删除键集合（键 -> 旧值）
    - changed: 修改键集合（键 -> (旧值, 新值)）
    返回: 多行字符串，可直接打印到控制台。
    """
    lines = []
    if added:
        lines.append("新增键:")
        for k, v in added.items():
            lines.append(f"  + {k}: {v}")
    if removed:
        lines.append("删除键:")
        for k, v in removed.items():
            lines.append(f"  - {k}: {v}")
    if changed:
        lines.append("修改键:")
        for k, (ov, nv) in changed.items():
            lines.append(f"  * {k}: {ov} -> {nv}")
    if not lines:
        return "无差异"
    return "\n".join(lines)