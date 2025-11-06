"""
训练配置文件读写与交互模块
--------------------------
统一提供 YAML 配置的读写、路径推导、交互确认与差异展示能力，以保障训练前配置的可追溯与一致性。
"""
from __future__ import annotations
import os
from typing import Any
from .types import TrainConfig
from .utils import ensure_dir, normpath, deep_diff, format_diff, timestamp_str


def _import_yaml():
    """导入并返回 PyYAML 模块；缺失时抛出友好的安装提示。"""
    try:
        import yaml  # type: ignore
        return yaml
    except Exception as e:
        raise RuntimeError("缺少 PyYAML 依赖，请先 'pip install pyyaml' 后重试。") from e


def get_config_file_path(config: TrainConfig) -> str:
    """根据配置的 interactive_config 推导 YAML 文件的绝对路径。"""
    ic = config.interactive_config or {}
    dir_ = ic.get("config_file_dir", ".")
    name = ic.get("config_file_name", "train_config.yaml")
    dir_ = normpath(dir_)
    return os.path.abspath(os.path.join(dir_, name))


def write_yaml_file(config: TrainConfig, path: str) -> None:
    """将配置写出为 YAML 文件（保留键顺序，允许中文）。"""
    yaml = _import_yaml()
    ensure_dir(os.path.dirname(path))
    data = config.to_yaml_dict()
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def load_yaml_file(path: str) -> TrainConfig:
    """从 YAML 文件加载配置，并进行规范化与校验。"""
    yaml = _import_yaml()
    with open(path, "r", encoding="utf-8") as f:
        data: dict[str, Any] = yaml.safe_load(f) or {}
    cfg = TrainConfig.from_yaml_dict(data)
    return cfg


def _canonical_dict_from_config(cfg: TrainConfig) -> dict[str, Any]:
    """获取配置的规范化字典表示，用于差异比较。"""
    return cfg.to_canonical_dict()


def _show_header(path: str) -> None:
    """在命令行打印交互提示头信息。"""
    print("================ 训练配置（YAML）================")
    print(f"路径: {path}")
    print("说明: 可在编辑器中修改此文件，然后回到命令行进行确认。")
    print("键值合法性示例：布尔 true/false，枚举 'min'/'max' 等。")
    print("输入 Y/yes 确认继续；N/no 取消训练；Q/quit 退出；R/reload 重新加载。")
    print("================================================")


def confirm_or_write_config(initial: TrainConfig, *, interactive: bool = True, prefer_existing: bool = True) -> TrainConfig:
    """
    写出或加载 YAML 配置文件并交互确认，返回最终用于训练的配置。

    流程：
      - 若文件不存在：写出文件 -> 显示提示 -> 等待 Y/N/Q/R -> Y 后加载校验并返回；失败则提示并继续编辑。
      - 若文件存在：加载现有 YAML -> 与本次内存配置进行规范化比较 -> 一致则按常规确认；不一致则展示差异，提供 U/O/D/Q 选项。
    """
    path = get_config_file_path(initial)
    # 先规范化再校验，确保默认值（如 early_stopping.mode 默认 "min"）被填充
    initial._canonicalize_inplace()
    initial.validate()
    initial_canon = _canonical_dict_from_config(initial)

    # 非交互模式：根据标志直接决策
    if not interactive or not bool(initial.interactive_config.get("enabled", True)):
        if not os.path.exists(path):
            write_yaml_file(initial, path)
            return load_yaml_file(path)
        else:
            try:
                existing = load_yaml_file(path)
                return existing if prefer_existing else initial
            except Exception:
                backup = path + ".bak." + timestamp_str()
                try:
                    os.replace(path, backup)
                except Exception:
                    pass
                write_yaml_file(initial, path)
                return load_yaml_file(path)

    if not os.path.exists(path):
        # 写出并提示
        write_yaml_file(initial, path)
        _show_header(path)
        while True:
            ans = input("操作 (Y/N/Q/R): ").strip().lower()
            if ans in ("y", "yes"):
                try:
                    cfg = load_yaml_file(path)
                    return cfg
                except Exception as e:
                    print("加载或校验失败：", e)
                    print("请修复文件后输入 R 重新加载，或输入 Q 退出。")
            elif ans in ("n", "no"):
                raise SystemExit(1)
            elif ans in ("q", "quit"):
                raise SystemExit(0)
            elif ans in ("r", "reload"):
                # 重新加载但不返回，便于连续编辑
                try:
                    _ = load_yaml_file(path)
                    print("重新加载成功，请按 Y 确认或继续编辑。")
                except Exception as e:
                    print("重新加载失败：", e)
            else:
                print("无效输入，请按 Y/N/Q/R。")
    else:
        # 文件已存在：加载现有并比较
        try:
            existing = load_yaml_file(path)
        except Exception as e:
            print("读取现有 YAML 失败：", e)
            print("将以内存配置覆盖现有文件。")
            backup = path + ".bak." + timestamp_str()
            try:
                os.replace(path, backup)
                print(f"已备份原文件到: {backup}")
            except Exception:
                pass
            write_yaml_file(initial, path)
            _show_header(path)
            # 进入常规确认
            while True:
                ans = input("操作 (Y/N/Q/R): ").strip().lower()
                if ans in ("y", "yes"):
                    cfg = load_yaml_file(path)
                    return cfg
                elif ans in ("n", "no"):
                    raise SystemExit(1)
                elif ans in ("q", "quit"):
                    raise SystemExit(0)
                elif ans in ("r", "reload"):
                    try:
                        _ = load_yaml_file(path)
                        print("重新加载成功，请按 Y 确认或继续编辑。")
                    except Exception as e2:
                        print("重新加载失败：", e2)
                else:
                    print("无效输入，请按 Y/N/Q/R。")
            # 结束异常流程

        existing._canonicalize_inplace()
        existing_canon = _canonical_dict_from_config(existing)
        if existing_canon == initial_canon:
            # 一致：走常规确认/编辑
            _show_header(path)
            while True:
                ans = input("操作 (Y/N/Q/R): ").strip().lower()
                if ans in ("y", "yes"):
                    return existing
                elif ans in ("n", "no"):
                    raise SystemExit(1)
                elif ans in ("q", "quit"):
                    raise SystemExit(0)
                elif ans in ("r", "reload"):
                    try:
                        existing2 = load_yaml_file(path)
                        existing2._canonicalize_inplace()
                        print("重新加载成功，请按 Y 确认或继续编辑。")
                        existing = existing2
                        existing_canon = _canonical_dict_from_config(existing)
                    except Exception as e2:
                        print("重新加载失败：", e2)
                else:
                    print("无效输入，请按 Y/N/Q/R。")
        else:
            # 不一致：展示差异并提供 U/O/D/Q
            added, removed, changed = deep_diff(existing_canon, initial_canon)
            print("检测到现有 YAML 与本次配置不一致，差异摘要如下：")
            print(format_diff(added, removed, changed))
            print("选择：U(use现有)、O(overwrite覆盖为本次)、D(diff显示完整差异)、Q(退出)")
            while True:
                ans = input("操作 (U/O/D/Q): ").strip().lower()
                if ans in ("u", "use"):
                    # 使用现有文件
                    _show_header(path)
                    # 常规确认
                    while True:
                        s = input("操作 (Y/N/Q/R): ").strip().lower()
                        if s in ("y", "yes"):
                            return existing
                        elif s in ("n", "no"):
                            raise SystemExit(1)
                        elif s in ("q", "quit"):
                            raise SystemExit(0)
                        elif s in ("r", "reload"):
                            try:
                                existing = load_yaml_file(path)
                                existing._canonicalize_inplace()
                                print("重新加载成功，请按 Y 确认或继续编辑。")
                            except Exception as e2:
                                print("重新加载失败：", e2)
                        else:
                            print("无效输入，请按 Y/N/Q/R。")
                    # 结束 U 分支
                elif ans in ("o", "overwrite"):
                    # 覆盖现有文件，备份 .bak.timestamp
                    backup = path + ".bak." + timestamp_str()
                    try:
                        os.replace(path, backup)
                        print(f"已备份原文件到: {backup}")
                    except Exception:
                        pass
                    write_yaml_file(initial, path)
                    print("已用本次内存配置覆盖 YAML。")
                    _show_header(path)
                    # 常规确认
                    while True:
                        s = input("操作 (Y/N/Q/R): ").strip().lower()
                        if s in ("y", "yes"):
                            return load_yaml_file(path)
                        elif s in ("n", "no"):
                            raise SystemExit(1)
                        elif s in ("q", "quit"):
                            raise SystemExit(0)
                        elif s in ("r", "reload"):
                            try:
                                _ = load_yaml_file(path)
                                print("重新加载成功，请按 Y 确认或继续编辑。")
                            except Exception as e2:
                                print("重新加载失败：", e2)
                        else:
                            print("无效输入，请按 Y/N/Q/R。")
                    # 结束 O 分支
                elif ans in ("d", "diff"):
                    # 完整 diff：打印两个规范化字典（便于比较）
                    print("—— 现有 YAML 规范化 ——")
                    print(existing_canon)
                    print("—— 本次内存配置规范化 ——")
                    print(initial_canon)
                elif ans in ("q", "quit"):
                    raise SystemExit(0)
                else:
                    print("无效输入，请按 U/O/D/Q。")