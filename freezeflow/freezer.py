#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Freezer V2.0 — 分阶段冻结/解冻 PyTorch 模型参数的小工具（层级化 JSON + 日志 + 交互改进）

变更点（相对 V1）：
1) 层级化 JSON：与模型结构一致的树状 JSON（children 节点），便于按层覆写 trainable。
2) 已有 JSON 匹配检查：当冻结文件已存在时，与当前模型层级对比；
   - 若完全匹配：可直接沿用；
   - 若不匹配：提示差异，等待用户选择【Y 重新生成 / N 继续沿用旧文件 / Q 退出】。
3) 输出信息简化 + 日志机制：控制台仅打印——冻结参数总量 与 剩余可训练参数量（人类友好格式）；
   - 可选参数 `log_dir`：如提供，则将“具体冻结了哪些层”清晰写入日志（时间戳文件）。
4) 安全确认逻辑改进：
   - 新增“按 Enter 立即应用”的快捷方式；
   - 否则进入倒计时（默认 10s）；倒计时结束后再次确认（可取消）。

用法：
    from freezer_v2 import freeze_layers

    freeze_layers(model, freeze_spec=None, json_path='layer_freeze_spec.json',
                  countdown=10, log_dir='./freeze_logs')

    # freeze_spec:
    #   - None: 进入交互模式（生成/读取层级 JSON）
    #   - -1  : 全部解冻（requires_grad=True）
    #   - list[str] / str: 通配匹配（同时对比层路径 / 模块类名 / 短名，fnmatch 风格）

注意：本工具仅设置“各层**自身**参数（parameters(recurse=False)）”的 requires_grad，
不递归影响子层；子层可单独覆写，配合层级继承即可实现“父层默认、子层覆盖”的效果。

Freezer V2 — 分阶段冻结/解冻 PyTorch 模型参数的小工具（层级化 JSON + 日志 + 交互改进）
- 倒计时：默认自动开始；倒计时期间【Enter=立即应用】【C/c=取消】；到时自动应用
- 日志：默认 TXT，可选 JSON（便于程序解析）
- 统一路径：所有模块路径以 `model.` 开头，和 JSON 一致
"""

from __future__ import annotations
import json
import os
import sys
import time
import fnmatch
import datetime as _dt
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Iterable

import torch
import torch.nn as nn

# ------------------------------
# 工具函数
# ------------------------------

def _format_int(n: int) -> str:
    """人类友好格式：带千分位与 SI 近似。"""
    s = f"{n:,}"
    for unit, base in [("K", 1_000), ("M", 1_000_000), ("B", 1_000_000_000)]:
        if n >= base:
            approx = n / base
            s += f"  (~{approx:.2f}{unit})"
            break
    return s

@dataclass
class Node:
    name: str              # 相对父节点的名字（例如 'layer1'）
    path: str              # 从根到此的唯一路径（例如 'model.backbone.layer1.0'）
    type: str              # 模块类名
    trainable: Optional[bool]  # None 表示继承父层
    children: List['Node']

    def to_dict(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'path': self.path,
            'type': self.type,
            'trainable': self.trainable,
            'children': [c.to_dict() for c in self.children],
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> 'Node':
        return Node(
            name=d['name'],
            path=d['path'],
            type=d.get('type', 'Module'),
            trainable=d.get('trainable', None),
            children=[Node.from_dict(x) for x in d.get('children', [])]
        )

# ------------------------------
# 构建模型层级树
# ------------------------------

def _build_tree(module: nn.Module, name: str = 'model', parent_path: str = '') -> Node:
    path = name if parent_path == '' else f"{parent_path}.{name}"
    children = []
    for child_name, child in module.named_children():
        children.append(_build_tree(child, child_name, path))
    # 根默认 trainable=True，其他节点默认为 None（继承）
    trainable = True if parent_path == '' else None
    return Node(name=name, path=path, type=module.__class__.__name__, trainable=trainable, children=children)

# ------------------------------
# Tree <-> Dict / JSON
# ------------------------------

def _export_tree_json(root: Node, json_path: str) -> None:
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(root.to_dict(), f, ensure_ascii=False, indent=2)


def _load_tree_json(json_path: str) -> Node:
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return Node.from_dict(data)

# ------------------------------
# 结构匹配检查
# ------------------------------

def _collect_paths(node: Node) -> List[str]:
    out = [node.path]
    for c in node.children:
        out.extend(_collect_paths(c))
    return out


def _diff_paths(model_root: Node, file_root: Node) -> Tuple[List[str], List[str]]:
    """返回 (model_only, file_only) 两个列表，用于提示差异。"""
    model_set = set(_collect_paths(model_root))
    file_set = set(_collect_paths(file_root))
    return sorted(model_set - file_set), sorted(file_set - model_set)

# ------------------------------
# 根据层级继承解析最终的 trainable
# ------------------------------

def _resolve_trainable_map(root: Node) -> Dict[str, bool]:
    path2trainable: Dict[str, bool] = {}

    def dfs(node: Node, inherited: bool):
        cur = inherited if node.trainable is None else bool(node.trainable)
        path2trainable[node.path] = cur
        for ch in node.children:
            dfs(ch, cur)

    dfs(root, True)  # 根的 inherited 传 True（与 _build_tree 的根默认一致）
    return path2trainable

# ------------------------------
# 统计与应用冻结
# ------------------------------

def _iter_modules_with_params(model: nn.Module) -> Iterable[Tuple[str, nn.Module]]:
    """
    仅返回拥有自身参数的模块（parameters(recurse=False) 非空）。
    路径统一加 'model.' 前缀；根节点为 'model'。
    """
    for module_name, module in model.named_modules():
        has_own_params = any(True for _ in module.parameters(recurse=False))
        if has_own_params:
            # 统一路径命名，确保与 JSON 的 path 对齐
            path = 'model' if module_name == '' else f'model.{module_name}'
            yield path, module


def _apply_freeze_by_map(model: nn.Module, path2trainable: Dict[str, bool]) -> Tuple[int, int, List[str]]:
    frozen_params = 0
    trainable_params = 0
    frozen_layer_paths: List[str] = []

    for path, module in _iter_modules_with_params(model):
        # 路径在层级树中一定存在；若不存在，默认 trainable=True（冗余防御）
        flag = path2trainable.get(path, True)
        for p in module.parameters(recurse=False):
            p.requires_grad = flag
            if flag:
                trainable_params += p.numel()
            else:
                frozen_params += p.numel()
        if not flag:
            frozen_layer_paths.append(path)

    return frozen_params, trainable_params, frozen_layer_paths

# ------------------------------
# 通配冻结（非交互）
# ------------------------------

def _compile_freeze_patterns(spec: Optional[Iterable[str]]) -> List[str]:
    if spec is None:
        return []
    if isinstance(spec, str):
        return [spec]
    return list(spec)


def _apply_freeze_by_patterns(model: nn.Module, patterns: List[str]) -> Tuple[int, int, List[str]]:
    # 规则：若任意模式匹配 node.path 或 node.type 或 node.name，则该层冻结
    def match_any(node: Node) -> bool:
        keys = [node.path, node.type, node.name]
        return any(any(fnmatch.fnmatchcase(k, pat) for k in keys) for pat in patterns)

    tree = _build_tree(model)
    path2trainable = {}

    def dfs(node: Node, inherited: bool):
        hit = match_any(node)
        cur = (False if hit else inherited)
        path2trainable[node.path] = cur
        for ch in node.children:
            dfs(ch, cur)

    dfs(tree, True)
    return _apply_freeze_by_map(model, path2trainable)

# ------------------------------
# 非阻塞输入轮询（支持 Windows / POSIX）
# ------------------------------

def _poll_user_input(timeout: float = 0.1) -> Optional[str]:
    """在给定的 timeout 内非阻塞轮询用户输入。
    返回值：'enter' | 'c' | None
    """
    try:
        if os.name == 'nt':
            import msvcrt  # Windows 专用
            end = time.time() + timeout
            while time.time() < end:
                if msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch in ('\r', '\n'):
                        return 'enter'
                    if ch in ('c', 'C'):
                        return 'c'
                time.sleep(0.01)
            return None
        else:
            import select
            rlist, _, _ = select.select([sys.stdin], [], [], timeout)
            if rlist:
                line = sys.stdin.readline()
                if line is None:
                    return None
                s = line.strip().lower()
                if s == '':
                    return 'enter'
                if s.startswith('c'):
                    return 'c'
            return None
    except Exception:
        # 在不支持的环境中，退化为 None
        time.sleep(timeout)
        return None

# ------------------------------
# 确认与倒计时（默认立即进入倒计时，可中断）
# ------------------------------

def _confirm_apply(countdown: int = 10) -> bool:
    """默认立即进入倒计时；期间【Enter=立即应用】【C/c=取消】；超时后自动应用。
    返回 True 表示继续应用；False 表示取消。
    """
    if countdown <= 0:
        return True

    print(f"将于 {countdown}s 后自动应用。倒计时期间：Enter=立即应用，C/c=取消。")
    for t in range(countdown, 0, -1):
        sys.stdout.write(f"\r  倒计时 {t:2d}s … (Enter=立即应用 / C=取消)")
        sys.stdout.flush()
        # 轮询输入（非阻塞）
        key = _poll_user_input(timeout=1.0)
        if key == 'enter':
            sys.stdout.write("\r  已确认，立即应用。                      \n")
            sys.stdout.flush()
            return True
        if key == 'c':
            sys.stdout.write("\r  已取消。                                 \n")
            sys.stdout.flush()
            return False
    sys.stdout.write("\r  倒计时结束，自动应用。                      \n")
    sys.stdout.flush()
    return True

# ------------------------------
# 日志记录（支持 txt/json）
# ------------------------------

def _write_log(log_dir: str, frozen_layers: List[str], frozen_params: int, trainable_params: int, fmt: str = "txt") -> str:
    os.makedirs(log_dir, exist_ok=True)
    ts = _dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    if fmt == "json":
        path = os.path.join(log_dir, f"freeze_log_{ts}.json")
        payload = {
            "time": ts,
            "frozen_params": frozen_params,
            "trainable_params": trainable_params,
            "frozen_layers": frozen_layers,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return path
    else:
        path = os.path.join(log_dir, f"freeze_log_{ts}.txt")
        with open(path, 'w', encoding='utf-8') as f:
            f.write("# Freeze Application Log\n")
            f.write(f"time: {ts}\n")
            f.write(f"frozen_params: {frozen_params} ({_format_int(frozen_params)})\n")
            f.write(f"trainable_params: {trainable_params} ({_format_int(trainable_params)})\n")
            f.write("\n# Frozen Layers (paths)\n")
            for p in frozen_layers:
                f.write(p + "\n")
        return path

# ------------------------------
# 主入口
# ------------------------------

def freeze_layers(
    model: nn.Module,
    freeze_spec: Optional[Any] = None,
    json_path: str = 'layer_freeze_spec.json',
    countdown: int = 10,
    log_dir: Optional[str] = None,
    log_fmt: str = 'txt',  # 'txt' 或 'json'
) -> Tuple[int, int]:
    """
    应用冻结/解冻策略。

    参数
    ----
    model : nn.Module
        要处理的模型。
    freeze_spec : None | -1 | str | list[str]
        - None ：交互式（层级 JSON）
        - -1   ：全解冻
        - str / list[str] ：通配匹配路径/模块类名/短名（fnmatch）→ 命中则冻结
    json_path : str
        交互模式使用的层级 JSON 文件路径。
    countdown : int
        应用前的倒计时（秒）；默认立即进入倒计时；倒计时期间 Enter=立即应用，C=取消。
    log_dir : Optional[str]
        若提供，将把【被冻结的层列表】与统计信息写入该目录的时间戳日志；
        如未提供，仅在控制台打印总量统计。
    log_fmt : str
        日志格式：'txt'（默认）或 'json'。

    返回
    ----
    (frozen_params, trainable_params)
    """

    if freeze_spec == -1:
        # 全解冻
        for p in model.parameters():
            p.requires_grad = True
        frozen = 0
        trainable = sum(p.numel() for p in model.parameters())
        print(f"[解冻完成] frozen=0, trainable={_format_int(trainable)}")
        if log_dir:
            _write_log(log_dir, frozen_layers=[], frozen_params=frozen, trainable_params=trainable, fmt=log_fmt)
            print(f"日志已写入：{os.path.abspath(log_dir)}")
        else:
            print("未提供日志保存路径，仅显示统计信息。")
        return frozen, trainable

    # 非交互：通配模式
    if freeze_spec is not None:
        if not _confirm_apply(countdown=countdown):
            return 0, sum(p.numel() for p in model.parameters())
        patterns = _compile_freeze_patterns(freeze_spec)
        frozen, trainable, frozen_layers = _apply_freeze_by_patterns(model, patterns)
        print(f"[应用完成] 冻结参数: {_format_int(frozen)}  |  可训练参数: {_format_int(trainable)}")
        if log_dir:
            log_file = _write_log(log_dir, frozen_layers, frozen, trainable, fmt=log_fmt)
            print(f"冻结明细日志：{log_file}")
        else:
            print("未提供日志保存路径，仅显示统计信息。")
        return frozen, trainable

    # 交互：层级 JSON
    model_root = _build_tree(model)
    file_exists = os.path.exists(json_path)

    if file_exists:
        try:
            file_root = _load_tree_json(json_path)
            model_only, file_only = _diff_paths(model_root, file_root)
            if not model_only and not file_only:
                print(f"[检测到已有冻结文件] {json_path} 与当前模型结构匹配。按 Enter 继续或 Y 重新生成，Q 退出：")
                try:
                    resp = input().strip().lower()
                except EOFError:
                    resp = ''
                if resp == 'q':
                    print("已退出。")
                    sys.exit(0)
                if resp == 'y':
                    _export_tree_json(model_root, json_path)
                    print(f"已重新生成层级 JSON：{json_path}。请根据需要编辑 'trainable' 字段后回车继续……")
                    input()
                    file_root = _load_tree_json(json_path)
            else:
                print(f"[警告] 现有冻结文件与模型不匹配：{json_path}")
                if model_only:
                    print("  模型中存在但文件缺失的路径示例：")
                    print("   - " + "\n   - ".join(model_only[:8]))
                    if len(model_only) > 8:
                        print(f"   … (共 {len(model_only)} 条)")
                if file_only:
                    print("  文件中存在但模型缺失的路径示例：")
                    print("   - " + "\n   - ".join(file_only[:8]))
                    if len(file_only) > 8:
                        print(f"   … (共 {len(file_only)} 条)")
                print("\n是否创建**新**的层级 JSON？ [Y=新建 / N=沿用旧文件 / Q=退出]")
                while True:
                    resp = input().strip().lower()
                    if resp in ('y', 'n', 'q'):
                        break
                    print("请输入 Y / N / Q：")
                if resp == 'q':
                    print("已退出。")
                    sys.exit(0)
                if resp == 'y':
                    _export_tree_json(model_root, json_path)
                    print(f"已生成新文件：{json_path}。请根据需要编辑 'trainable' 后回车继续……")
                    input()
                    file_root = _load_tree_json(json_path)
                else:
                    # 沿用旧文件
                    pass
        except Exception as e:
            print(f"读取现有 JSON 失败，将重新生成。错误: {e}")
            _export_tree_json(model_root, json_path)
            print(f"已生成层级 JSON：{json_path}。请根据需要编辑 'trainable' 后回车继续……")
            input()
            file_root = _load_tree_json(json_path)
    else:
        _export_tree_json(model_root, json_path)
        print(f"已生成层级 JSON：{json_path}。请根据需要编辑 'trainable' 后回车继续……")
        input()
        file_root = _load_tree_json(json_path)

    # 解析继承得到最终 trainable 映射
    path2trainable = _resolve_trainable_map(file_root)

    # 最后确认（默认立即进入倒计时，可中断）
    if not _confirm_apply(countdown=countdown):
        return 0, sum(p.numel() for p in model.parameters())

    frozen, trainable, frozen_layers = _apply_freeze_by_map(model, path2trainable)
    print(f"[应用完成] 冻结参数: {_format_int(frozen)}  |  可训练参数: {_format_int(trainable)}")
    if log_dir:
        log_file = _write_log(log_dir, frozen_layers, frozen, trainable, fmt=log_fmt)
        print(f"冻结明细日志：{log_file}")
    else:
        print("未提供日志保存路径，仅显示统计信息。")
    return frozen, trainable

# ------------------------------
# Demo（可直接运行）
# ------------------------------
class ToyBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.lin1 = nn.Linear(d, d)
        self.bn1 = nn.BatchNorm1d(d)
        self.lin2 = nn.Linear(d, d)
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.lin2(self.bn1(self.lin1(x))))

class TinyNet(nn.Module):
    """层级结构：
    model
    ├─ stem: Linear
    ├─ backbone: Sequential
    │   ├─ 0: ToyBlock
    │   │   ├─ lin1 / bn1 / lin2 / act
    │   └─ 1: ToyBlock
    └─ head: Linear
    """
    def __init__(self, d=8):
        super().__init__()
        self.stem = nn.Linear(d, d)
        self.backbone = nn.Sequential(ToyBlock(d), ToyBlock(d))
        self.head = nn.Linear(d, 2)
    def forward(self, x):
        x = self.stem(x)
        x = self.backbone(x)
        x = self.head(x)
        return x


def _demo_interactive():
    print("===== Demo: 交互式层级 JSON =====")
    net = TinyNet(d=8)
    freeze_layers(net, freeze_spec=None, json_path='layer_freeze_spec.json', countdown=10, log_dir='./freeze_logs', log_fmt='txt')


def _demo_patterns():
    print("===== Demo: 模式匹配（冻结 backbone.* 和 head） =====")
    net = TinyNet(d=8)
    patterns = ['model.backbone.*', 'head']  # 同时支持路径/模块类名/短名
    freeze_layers(net, freeze_spec=patterns, countdown=5, log_dir='./freeze_logs', log_fmt='json')


def _demo_unfreeze_all():
    print("===== Demo: 全解冻 =====")
    net = TinyNet(d=8)
    # 先冻结一点点（仅示例）
    freeze_layers(net, freeze_spec=['model.backbone.0.*'], countdown=0)
    # 然后全解冻
    freeze_layers(net, freeze_spec=-1, countdown=0)

if __name__ == '__main__':
    print("选择演示：1=交互式  2=通配  3=全解冻  (默认1)")
    choice = input().strip() or '1'
    if choice == '1':
        _demo_interactive()
    elif choice == '2':
        _demo_patterns()
    else:
        _demo_unfreeze_all()
