#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Initializer V2.0 — 按需初始化 PyTorch 模型参数的小工具（独立版）

特性一览：
1) 默认跳过：只有 enable=True 才会执行；否则直接返回模型。
2) 交互式 JSON：根节点 init=false；子节点 init=null(继承)。
   - 父 true → 所有后代初始化
   - 子 false → 打断继承
   - 子 true → 仅影响自身分支
3) 初始化优先级（仅作用于“本模块自身参数”以避免重复）：
   init_weights() → post_init() → reset_parameters() → 默认策略
4) 默认策略（更全）：
   - Linear / Conv(1/2/3d) / ConvTranspose(1/2/3d)：Xavier Uniform + bias=0
   - Embedding：N(0, embedding_std)，若 padding_idx 存在 → 强制将该行清零
   - BatchNorm(1/2/3d) / LayerNorm / GroupNorm / InstanceNorm(1/2/3d)：weight=1, bias=0
   - 其他自定义参数：dim>1 → Xavier Uniform；dim<=1 → 0
   - Xavier 采用 dtype 安全版本（CPU 的 fp16/bf16 会临时转 fp32 再拷回）
5) 统计与告警：
   - 逐张量打印 shape/mean/std/min/max（可关闭或限流）
   - 聚合统计：张量数、参数总量、dtype/device 分布
   - 异常检测：NaN/Inf、std==0（忽略 bias 和常见 Norm 的 weight）、|mean| 过大（阈值可调）
6) 工程增强：
   - 全局 no_grad 保护
   - 跨平台倒计时输入（Windows/POSIX）：Enter=立即执行，C=取消
   - 可选尊重 requires_grad（跳过冻结参数）
   - 可选临时 RNG 上下文（seed）保证初始化复现但不污染外部随机序列
   - 日志落盘（初始化模块清单 + 统计 JSON）
   - JSON 健壮性：解析失败会重建模板并提示

用法示例：
    from initialier import initialize_layers
    model = build_model(...)
    model = initialize_layers(
        model,
        enable=True,
        json_path="layer_init_spec.json",
        countdown=5,
        log_dir="./init_logs",
        respect_requires_grad=False,
        seed=42,
        embedding_std=0.02,
        mean_warn_threshold=0.1,
        collect_per_tensor=True,
        max_stats_tensors=None,
    )
"""

from __future__ import annotations
import os
import sys
import time
import json
import datetime as _dt
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Iterable

import torch
import torch.nn as nn
import torch.nn.init as init


# ==============================
# 工具：跨平台非阻塞输入轮询
# ==============================

def _poll_user_input(timeout: float = 0.1) -> Optional[str]:
    """在给定 timeout 内非阻塞轮询用户输入。
    返回值：'enter' | 'c' | None
    """
    try:
        if os.name == 'nt':
            import msvcrt  # Windows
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
    except Exception as e:
        # 记录一次异常，但不打断流程
        sys.stderr.write(f"[Initializer] _poll_user_input 异常：{type(e).__name__}: {e}\n")
        time.sleep(timeout)
        return None


def _confirm_apply(countdown: int = 10) -> bool:
    """倒计时确认：Enter 立即执行，C 取消；超时自动执行。"""
    if countdown <= 0:
        return True
    print(f"[Initializer] 将于 {countdown}s 后自动执行初始化。倒计时期间：Enter=立即执行，C=取消。")
    for t in range(countdown, 0, -1):
        sys.stdout.write(f"\r  倒计时 {t:2d}s … (Enter=立即执行 / C=取消)")
        sys.stdout.flush()
        key = _poll_user_input(timeout=1.0)
        if key == 'enter':
            sys.stdout.write("\r  已确认，立即执行。                      \n")
            sys.stdout.flush()
            return True
        if key == 'c':
            sys.stdout.write("\r  已取消。                                 \n")
            sys.stdout.flush()
            return False
    sys.stdout.write("\r  倒计时结束，自动执行。                      \n")
    sys.stdout.flush()
    return True


# ==============================
# 临时 RNG 上下文（可选）
# ==============================

from contextlib import contextmanager

@contextmanager
def _temporary_rng(seed: int):
    """临时设置 RNG 并在退出时恢复，避免污染外部随机状态。"""
    cpu_state = torch.random.get_rng_state()
    cuda_states = None
    if torch.cuda.is_available():
        cuda_states = torch.cuda.get_rng_state_all()
    torch.manual_seed(seed)
    try:
        yield
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


# ==============================
# 树节点定义与 JSON
# ==============================

@dataclass
class Node:
    name: str
    path: str
    type: str
    init: Optional[bool]      # True=初始化, False=不初始化, None=继承
    children: List["Node"]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "path": self.path,
            "type": self.type,
            "init": self.init,
            "children": [c.to_dict() for c in self.children],
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Node":
        return Node(
            name=d["name"],
            path=d["path"],
            type=d.get("type", "Module"),
            init=d.get("init", None),
            children=[Node.from_dict(x) for x in d.get("children", [])],
        )


def _build_tree(module: nn.Module, name: str = "model", parent_path: str = "") -> Node:
    path = name if parent_path == "" else f"{parent_path}.{name}"
    children = [_build_tree(c, n, path) for n, c in module.named_children()]
    # 根默认 False；其余默认 None=继承
    init_flag = False if parent_path == "" else None
    return Node(name=name, path=path, type=module.__class__.__name__, init=init_flag, children=children)


def _export_json(root: Node, json_path: str) -> None:
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(root.to_dict(), f, ensure_ascii=False, indent=2)


def _load_json(json_path: str) -> Node:
    with open(json_path, "r", encoding="utf-8") as f:
        return Node.from_dict(json.load(f))


def _resolve_init_map(root: Node) -> Dict[str, bool]:
    """将继承语义解析为每个 path 的最终布尔值。"""
    path2init: Dict[str, bool] = {}

    def dfs(node: Node, inherited: bool):
        cur = inherited if node.init is None else bool(node.init)
        path2init[node.path] = cur
        for ch in node.children:
            dfs(ch, cur)

    dfs(root, False)  # 根默认 False
    return path2init


def _collect_all_json_paths(root: Node) -> List[str]:
    out: List[str] = []
    def dfs(n: Node):
        out.append(n.path)
        for c in n.children:
            dfs(c)
    dfs(root)
    return out


# ==============================
# 遍历仅包含“自身参数”的模块
# ==============================

def _iter_modules_with_params(model: nn.Module) -> Iterable[Tuple[str, nn.Module]]:
    """仅返回拥有自身参数的模块（parameters(recurse=False) 非空）。
    路径统一：根为 'model'，其余 'model.xxx'。
    """
    for module_name, module in model.named_modules():
        has_own_params = any(True for _ in module.parameters(recurse=False))
        if has_own_params:
            path = 'model' if module_name == '' else f'model.{module_name}'
            yield path, module


# ==============================
# 初始化策略（默认 + 智能）
# ==============================

def _safe_xavier_uniform_(p: torch.Tensor) -> None:
    """Xavier Uniform 的 dtype 安全实现（CPU 下的 fp16/bf16 临时转 fp32 再拷回）。"""
    if p.dtype in (torch.float16, torch.bfloat16) and not p.is_cuda:
        with torch.no_grad():
            tmp = torch.empty_like(p, dtype=torch.float32)
            init.xavier_uniform_(tmp)
            p.copy_(tmp.to(dtype=p.dtype))
    else:
        init.xavier_uniform_(p)


def _init_weight_bias_xavier_zero_bias(
    module: nn.Module,
    respect_requires_grad: bool
) -> None:
    w = getattr(module, "weight", None)
    b = getattr(module, "bias", None)
    if w is not None and (not respect_requires_grad or w.requires_grad):
        _safe_xavier_uniform_(w)
    if b is not None and (not respect_requires_grad or b.requires_grad):
        init.zeros_(b)


def _init_tensor_default(t: torch.Tensor) -> None:
    """兜底：dim>1 → Xavier Uniform；dim<=1 → 0。"""
    if t.dim() > 1:
        _safe_xavier_uniform_(t)
    else:
        init.zeros_(t)


def _default_init(
    module: nn.Module,
    respect_requires_grad: bool = False,
    embedding_std: float = 0.02
) -> None:
    """默认初始化策略（仅处理本模块自身参数）。"""
    # Linear/Conv
    if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        _init_weight_bias_xavier_zero_bias(module, respect_requires_grad)
        return

    # ConvTranspose
    if isinstance(module, (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
        _init_weight_bias_xavier_zero_bias(module, respect_requires_grad)
        return

    # Embedding（含 padding 行清零）
    if isinstance(module, nn.Embedding):
        w = module.weight
        if not respect_requires_grad or w.requires_grad:
            init.normal_(w, mean=0.0, std=embedding_std)
            pad = getattr(module, "padding_idx", None)
            if pad is not None and 0 <= pad < w.size(0):
                w[pad].zero_()
        return

    # Norm 系列
    if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
                           nn.LayerNorm, nn.GroupNorm,
                           nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d)):
        w = getattr(module, "weight", None)
        b = getattr(module, "bias", None)
        if w is not None and (not respect_requires_grad or w.requires_grad):
            init.ones_(w)
        if b is not None and (not respect_requires_grad or b.requires_grad):
            init.zeros_(b)
        return

    # 其它自定义参数 → 逐个兜底
    for p in module.parameters(recurse=False):
        if respect_requires_grad and not p.requires_grad:
            continue
        _init_tensor_default(p)


def _smart_initialize(
    module: nn.Module,
    respect_requires_grad: bool = False,
    embedding_std: float = 0.02
) -> str:
    """优先调用模块自带的初始化方法；若无，则使用默认策略。仅作用于自身参数。"""
    if hasattr(module, "init_weights") and callable(module.init_weights):
        module.init_weights()
        return "init_weights()"
    if hasattr(module, "post_init") and callable(module.post_init):
        module.post_init()
        return "post_init()"
    if hasattr(module, "reset_parameters") and callable(module.reset_parameters):
        module.reset_parameters()
        return "reset_parameters()"
    _default_init(module, respect_requires_grad=respect_requires_grad, embedding_std=embedding_std)
    return "default_init"


# ==============================
# 统计与告警
# ==============================

def _param_stats(t: torch.Tensor) -> Dict[str, float]:
    if t.numel() == 0:
        return {"shape": list(t.shape), "numel": 0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    mean = float(t.mean().item())
    std = float(t.std(unbiased=False).item()) if t.numel() > 1 else 0.0
    tmin = float(t.min().item())
    tmax = float(t.max().item())
    return {"shape": list(t.shape), "numel": t.numel(), "mean": mean, "std": std, "min": tmin, "max": tmax}


def _is_norm_weight(module: nn.Module, pname: str) -> bool:
    return isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
                               nn.LayerNorm, nn.GroupNorm, nn.InstanceNorm1d,
                               nn.InstanceNorm2d, nn.InstanceNorm3d)) and pname == "weight"


def _summarize_initialized(
    model: nn.Module,
    initialized_paths: List[str],
    mean_abs_warn_threshold: float = 0.1,
    collect_per_tensor: bool = True,
    max_stats_tensors: Optional[int] = None,
) -> Tuple[Dict[str, Any], List[str], List[Dict[str, Any]]]:
    """打印每个张量统计，并返回(聚合统计, 警告列表, 逐张量记录)。"""
    total_tensors = 0
    total_params = 0
    dtype_counter: Dict[str, int] = {}
    device_counter: Dict[str, int] = {}
    warnings: List[str] = []
    per_param_records: List[Dict[str, Any]] = []

    recorded = 0
    def _should_record() -> bool:
        nonlocal recorded
        if not collect_per_tensor:
            return False
        if max_stats_tensors is None:
            recorded += 1
            return True
        if recorded < max_stats_tensors:
            recorded += 1
            return True
        return False

    print("\n[Initializer] 初始化总结（逐张量）：")
    for name, module in model.named_modules():
        path = "model" if name == "" else f"model.{name}"
        if path not in initialized_paths:
            continue
        for pname, p in module.named_parameters(recurse=False):
            t = p.data
            stats = _param_stats(t)
            total_tensors += 1
            total_params += stats["numel"]
            dt = str(t.dtype).replace("torch.", "")
            dv = str(t.device)
            dtype_counter[dt] = dtype_counter.get(dt, 0) + 1
            device_counter[dv] = device_counter.get(dv, 0) + 1

            # 打印一行（仍打印；如需完全静默，可加一个参数控制）
            print(f" - {path}.{pname:>16s}: {stats['shape']!s:<18s} | "
                  f"mean={stats['mean']:+.4e}, std={stats['std']:.4e}, "
                  f"min={stats['min']:+.4e}, max={stats['max']:+.4e}")

            if _should_record():
                per_param_records.append({
                    "tensor": f"{path}.{pname}",
                    "shape": stats["shape"],
                    "numel": stats["numel"],
                    "mean": stats["mean"],
                    "std": stats["std"],
                    "min": stats["min"],
                    "max": stats["max"],
                    "dtype": dt,
                    "device": dv,
                })

            # 基础体检：NaN/Inf
            if not torch.isfinite(t).all():
                warnings.append(f"[WARN] 非有限值出现：{path}.{pname}")
            # std==0：忽略 bias 与常见 Norm 的 weight
            if stats["numel"] > 1 and stats["std"] == 0.0 and (pname != "bias") and (not _is_norm_weight(module, pname)):
                warnings.append(f"[WARN] 常量张量（std=0）：{path}.{pname}")
            # |mean| 超阈值
            if abs(stats["mean"]) > mean_abs_warn_threshold and (pname != "bias"):
                warnings.append(f"[WARN] 平均值绝对值偏大：{path}.{pname} (|mean|={abs(stats['mean']):.4e})")

    summary = {
        "total_tensors": total_tensors,
        "total_params": total_params,
        "dtype_counter": dtype_counter,
        "device_counter": device_counter,
    }

    # 打印聚合
    print("\n[Initializer] 聚合统计：")
    print(f"  - 初始化张量数：{total_tensors}")
    print(f"  - 初始化参数总量：{total_params:,}")
    if dtype_counter:
        print(f"  - dtype 分布：{dtype_counter}")
    if device_counter:
        print(f"  - device 分布：{device_counter}")
    if warnings:
        print("\n[Initializer] 警告：")
        for w in warnings:
            print("  ", w)
    else:
        print("\n[Initializer] 未发现明显异常。")

    return summary, warnings, per_param_records


# ==============================
# 主入口
# ==============================

def initialize_layers(
    model: nn.Module,
    enable: bool = False,
    json_path: str = "layer_init_spec.json",
    countdown: int = 10,
    log_dir: Optional[str] = None,
    respect_requires_grad: bool = False,
    seed: Optional[int] = None,
    # 参数化配置
    embedding_std: float = 0.02,
    mean_warn_threshold: float = 0.1,
    collect_per_tensor: bool = True,
    max_stats_tensors: Optional[int] = None,
) -> nn.Module:
    """按 JSON 选择性初始化模型。
    参数
    ----
    model : nn.Module
    enable : bool
        是否执行初始化（False=跳过）
    json_path : str
        层级 JSON 路径
    countdown : int
        应用前倒计时（秒）
    log_dir : Optional[str]
        若提供，写入初始化明细与统计 JSON
    respect_requires_grad : bool
        True 时跳过 requires_grad=False 的参数
    seed : Optional[int]
        若提供，使用临时 RNG 上下文确保可复现且不污染外部状态
    embedding_std : float
        Embedding 默认初始化的标准差
    mean_warn_threshold : float
        |mean| 超过该阈值会报警（忽略 bias）
    collect_per_tensor : bool
        是否记录逐张量统计（大模型可关闭以省内存/IO）
    max_stats_tensors : Optional[int]
        限制最多记录的张量数；None 表示不限
    """
    if not enable:
        print("[Initializer] 已跳过，直接返回模型。")
        return model

    # Step 1: 构建或读取 JSON
    root = _build_tree(model)
    if not os.path.exists(json_path):
        _export_json(root, json_path)
        print(f"[Initializer] 已生成 JSON：{json_path}，请编辑 'init' 字段后回车继续……")
        try:
            input()
        except EOFError:
            pass  # 非交互环境（如流水线）下直接继续，按默认 init=false/None 处理
    else:
        pass

    # 健壮读取：解析失败则重建模板并提示
    try:
        root = _load_json(json_path)
    except (json.JSONDecodeError, KeyError, FileNotFoundError) as e:
        print(f"[Initializer] JSON 读取失败：{e}；将重建模板并跳过本次初始化。")
        _export_json(_build_tree(model), json_path)
        return model

    # Step 2: 解析继承
    path2init = _resolve_init_map(root)

    # JSON 路径存在性提示（非阻断）
    json_paths = set(_collect_all_json_paths(root))
    model_paths = set(p for p, _ in _iter_modules_with_params(model))
    chosen_paths = {p for p, v in path2init.items() if v}
    unknown = sorted(list(chosen_paths - model_paths))
    if unknown:
        print("[Initializer] 警告：JSON 中存在无法匹配到“自身带参数模块”的路径：")
        for p in unknown[:20]:
            print("  -", p)
        if len(unknown) > 20:
            print(f"  ... 以及其它 {len(unknown)-20} 条")

    # Step 3: 最终确认
    if not _confirm_apply(countdown=countdown):
        return model

    # Step 4: 执行初始化（仅对“自身参数”的模块）
    initialized_paths: List[str] = []

    def _do_init():
        for path, module in _iter_modules_with_params(model):
            if path2init.get(path, False):
                method = _smart_initialize(
                    module,
                    respect_requires_grad=respect_requires_grad,
                    embedding_std=embedding_std,
                )
                # 若是 Embedding，额外确保 padding_idx 行清零（防止自定义 init 覆盖）
                if isinstance(module, nn.Embedding):
                    pad = getattr(module, "padding_idx", None)
                    if pad is not None and 0 <= pad < module.weight.size(0):
                        module.weight[pad].zero_()
                print(f"[Initializer] {path} ({module.__class__.__name__}) → {method}")
                initialized_paths.append(path)

    with torch.no_grad():  # 全局 no_grad 保护
        if seed is not None:
            with _temporary_rng(seed):
                _do_init()
        else:
            _do_init()

    # Step 5: 统计总结
    summary, warnings, per_tensor_records = _summarize_initialized(
        model,
        initialized_paths,
        mean_abs_warn_threshold=mean_warn_threshold,
        collect_per_tensor=collect_per_tensor,
        max_stats_tensors=max_stats_tensors,
    )

    # Step 6: 日志写入
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        ts = _dt.datetime.now().strftime('%Y%m%d_%H%M%S')
        txt_path = os.path.join(log_dir, f"init_log_{ts}.txt")
        json_path_out = os.path.join(log_dir, f"init_stats_{ts}.json")
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("# Initialized Modules (own-params only)\n")
            for p in initialized_paths:
                f.write(p + "\n")
            if warnings:
                f.write("\n# Warnings\n")
                for w in warnings:
                    f.write(w + "\n")
        payload = {
            "time": ts,
            "initialized_modules": initialized_paths,
            "summary": summary,
            "per_tensor": per_tensor_records if collect_per_tensor else [],
            "warnings": warnings,
            "config": {
                "respect_requires_grad": respect_requires_grad,
                "embedding_std": embedding_std,
                "mean_warn_threshold": mean_warn_threshold,
                "collect_per_tensor": collect_per_tensor,
                "max_stats_tensors": max_stats_tensors,
            }
        }
        with open(json_path_out, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"[Initializer] 日志已保存：\n  - {txt_path}\n  - {json_path_out}")

    return model


# ==============================
# Demo（可直接运行）
# ==============================

if __name__ == "__main__":
    class TinyNet(nn.Module):
        def __init__(self, d=8):
            super().__init__()
            self.stem = nn.Linear(d, d)
            self.bn = nn.BatchNorm1d(d)
            self.emb = nn.Embedding(16, d, padding_idx=0)
            self.head = nn.Conv2d(4, 8, 3, padding=1)
        def forward(self, x, idx):
            return x

    net = TinyNet()
    # 首次运行会生成 layer_init_spec.json；编辑后回车继续
    net = initialize_layers(
        net,
        enable=True,
        countdown=5,
        log_dir="./init_logs",
        respect_requires_grad=False,
        seed=123,
        embedding_std=0.02,
        mean_warn_threshold=0.1,
        collect_per_tensor=True,
        max_stats_tensors=None,
    )
