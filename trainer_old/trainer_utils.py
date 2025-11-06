import contextlib
import warnings
from typing import Any, Callable, Dict, Optional, Tuple, List

import torch
import torch.nn as nn


# =========================
# 辅助工具
# =========================

def _assert_cuda_device(device: torch.device):
    if device.type != "cuda":
        raise RuntimeError(
            f"[train_step_core] 该训练脚本限定 CUDA 设备，但当前 device={device}。"
        )

def _maybe_default_prepare_inputs(
    batch: Dict[str, Any],
    device: torch.device
) -> Dict[str, Any]:
    """
    当 prepare_inputs 未提供时的默认迁移逻辑：
    - 对张量：若 device 不同则 .to(device, non_blocking=True)
    - 对嵌套结构（dict/list/tuple）做递归处理
    - 其它类型原样返回
    说明：很多数据管道已在 collate_fn 中处理好，这里只在确有必要时迁移。
    """
    def _move(x):
        if torch.is_tensor(x):
            return x if x.device == device else x.to(device, non_blocking=True)
        elif isinstance(x, dict):
            return {k: _move(v) for k, v in x.items()}
        elif isinstance(x, (list, tuple)):
            t = [_move(v) for v in x]
            return type(x)(t)  # 保持原容器类型
        else:
            return x
    return _move(batch)

def _extract_loss_from_outputs(outputs: Any) -> Optional[torch.Tensor]:
    """
    次选：从模型输出抽取 .loss（若存在）。
    """
    if outputs is None:
        return None
    if hasattr(outputs, "loss"):
        return outputs.loss
    if isinstance(outputs, dict) and "loss" in outputs:
        return outputs["loss"]
    return None

def _extract_loss_dict(outputs: Any) -> Optional[Dict[str, torch.Tensor]]:
    """
    若模型带有 loss_dict，则取出；否则返回 None。
    """
    if outputs is None:
        return None
    if hasattr(outputs, "loss_dict"):
        return outputs.loss_dict
    if isinstance(outputs, dict) and "loss_dict" in outputs:
        return outputs["loss_dict"]
    return None

def _loss_dict_to_floats(loss_dict: Dict[str, Any]) -> Dict[str, float]:
    """
    将 loss_dict 的值统一转为 float，兼容以下情况：
    - torch.Tensor（标量张量直接 item，非标量取均值）
    - Python 数值（float/int/np.number 等）
    - 其它可被 float() 转换的类型（尽力而为，否则返回 NaN）
    """
    out: Dict[str, float] = {}
    for k, v in loss_dict.items():
        try:
            if torch.is_tensor(v):
                with torch.no_grad():
                    if v.numel() == 1:
                        out[k] = float(v.detach().item())
                    else:
                        out[k] = float(v.detach().mean().item())
            else:
                # 包含 Python float/int、numpy.number 等
                out[k] = float(v)
        except Exception:
            # 兜底：无法安全转换时标记为 NaN，避免训练中断
            out[k] = float('nan')
    return out

def _current_lrs(optimizer: torch.optim.Optimizer) -> List[float]:
    return [float(group.get("lr", 0.0)) for group in optimizer.param_groups]

def _clip_grad(model: nn.Module, max_norm: Optional[float]) -> Optional[float]:
    if max_norm is None:
        return None
    return float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm).item())

def _detach_outputs_for_logging(outputs: Any) -> Any:
    """
    将 outputs 中的张量做 detach()，以便安全返回用于日志抓取。
    - 支持 dict / list / tuple / HuggingFace 的 ModelOutput（视为 dict-like）
    - 非张量/容器类型原样返回
    """
    from transformers.utils import ModelOutput as HFModelOutput  # 可选依赖；若无 transformers 可改 try/except
    def is_hf_model_output(x):
        try:
            return isinstance(x, HFModelOutput)
        except Exception:
            return False

    def _f(x):
        if torch.is_tensor(x):
            return x.detach()
        elif isinstance(x, dict) or is_hf_model_output(x):
            return {k: _f(v) for k, v in dict(x).items()}
        elif isinstance(x, (list, tuple)):
            t = [_f(v) for v in x]
            return type(x)(t)
        else:
            return x
    try:
        return _f(outputs)
    except Exception:
        # 回退：只返回 None，避免因为结构复杂导致训练中断
        return None


# =========================
# 训练核心（CUDA-only）
# =========================

def train_step_core(
    model: nn.Module,
    batch: Dict[str, Any],
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    prepare_inputs: Optional[Callable[[Dict[str, Any], torch.device], Dict[str, Any]]] = None,
    compute_loss: Optional[Callable[[Any, Dict[str, Any]], torch.Tensor]] = None,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    *,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    zero_grad: bool = True,
    clip_grad_norm: Optional[float] = None,
    scheduler_step: Optional[Callable[[], None]] = None,  # 固定为无参调用
    grad_accum_steps: int = 1,
    step_idx_in_accum: int = 0,
    detect_anomaly: bool = False,
    return_outputs: bool = False,   # 若 True，返回“已 detach 的 outputs_for_logging”
) -> Dict[str, Any]:
    """
    CUDA-only 单步训练核心（compute_loss 优先）。
    - 训练终止/日志统计由上层循环控制；
    - 该函数关注单步前向/反向/（可选）优化/（可选）调度器。

    关键约定
    -------
    1) CUDA-only：若 device 非 CUDA，将直接报错。
    2) compute_loss 优先：如提供则以其为准；否则回退到 outputs.loss。
    3) AMP/GradScaler：默认启用 AMP；scaler 若不传则不做缩放，仅启用 autocast。
    4) 梯度累积：通过 grad_accum_steps 与 step_idx_in_accum 控制，仅在“累积末步”进行
       optimizer.step() 与 scheduler_step()。
    5) return_outputs：若 True，将返回已 detach 的 outputs_for_logging（仅用于抓取信息，避免持有图）。

    返回
    ----
    {
      "loss": float,
      "loss_dict": Optional[Dict[str, float]],
      "grad_norm": Optional[float],
      "lrs": List[float],
      "stepped": bool,                 # 本步是否执行了 optimizer.step()
      "outputs_for_logging": Optional[Any]  # 仅在 return_outputs=True 时返回（张量均已 detach）
    }
    """
    _assert_cuda_device(device)

    if detect_anomaly:
        warnings.warn("[train_step_core] detect_anomaly=True 会显著降低速度，仅用于定位异常时开启。")

    # 0) 可选的 zero_grad（仅在一个累积周期的起始步执行）
    if zero_grad and (step_idx_in_accum % grad_accum_steps == 0):
        optimizer.zero_grad(set_to_none=True)

    # 1) 数据准备
    inputs = (
        prepare_inputs(batch, device)
        if prepare_inputs is not None
        else _maybe_default_prepare_inputs(batch, device)
    )

    # 2) 前向（更可读的 autocast 作用域）
    model.train()
    with torch.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else contextlib.nullcontext():
        outputs = model(**inputs)

        # compute_loss 优先
        if compute_loss is not None:
            loss = compute_loss(outputs, batch)
        else:
            loss = _extract_loss_from_outputs(outputs)
            if loss is None:
                raise RuntimeError(
                    "未提供 compute_loss，且模型输出中无 `.loss`。"
                    "请提供 compute_loss 或让模型返回 loss。"
                )

    # 3) 反向 + （可选）梯度裁剪 + （可选）优化器与调度器
    is_last_in_accum = ((step_idx_in_accum + 1) % grad_accum_steps == 0)
    grad_norm_val: Optional[float] = None
    stepped = False

    anomaly_ctx = torch.autograd.set_detect_anomaly(True) if detect_anomaly else contextlib.nullcontext()
    with anomaly_ctx:
        if scaler is not None:
            # 使用缩放
            scaler.scale(loss / grad_accum_steps).backward()
            if is_last_in_accum:
                if clip_grad_norm is not None:
                    scaler.unscale_(optimizer)
                    grad_norm_val = _clip_grad(model, clip_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                stepped = True
                if scheduler_step is not None:
                    scheduler_step()
                # 累积末尾可主动清空
                optimizer.zero_grad(set_to_none=True)
        else:
            # 不使用缩放
            (loss / grad_accum_steps).backward()
            if is_last_in_accum:
                if clip_grad_norm is not None:
                    grad_norm_val = _clip_grad(model, clip_grad_norm)
                optimizer.step()
                stepped = True
                if scheduler_step is not None:
                    scheduler_step()
                optimizer.zero_grad(set_to_none=True)

    # 4) 学习率检查（Debug 用）——仅告警不打断
    lrs = _current_lrs(optimizer)
    if any(lr == 0.0 for lr in lrs):
        warnings.warn(f"[train_step_core] 检测到学习率为 0.0（可能是 warmup/冷却或配置问题），当前 lrs={lrs}")

    # 5) 组织返回
    loss_dict = _extract_loss_dict(outputs)
    loss_dict_f = _loss_dict_to_floats(loss_dict) if loss_dict is not None else None

    ret = {
        "loss": float(loss.detach().item()),
        "loss_dict": loss_dict_f,
        "grad_norm": grad_norm_val,
        "lrs": lrs,
        "stepped": stepped,
        "outputs_for_logging": None
    }
    if return_outputs:
        ret["outputs_for_logging"] = _detach_outputs_for_logging(outputs)

    return ret


# =========================
# 评估（CUDA-only）
# =========================

@torch.no_grad()
def evaluate(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    prepare_inputs: Optional[Callable[[Dict[str, Any], torch.device], Dict[str, Any]]] = None,
    compute_loss: Optional[Callable[[Any, Dict[str, Any]], torch.Tensor]] = None,
    compute_metrics: Optional[Callable[[Any, Dict[str, Any]], Dict[str, float]]] = None,
    *,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    return_outputs: bool = False,  # 若 True，返回一个“已 detach 的 outputs_for_logging”样例列表（可能较大，谨慎开启）
    max_logged_batches: int = 2,   # 限制返回的 logging 样例数量
) -> Tuple[float, Optional[Dict[str, float]], Optional[Dict[str, float]], Optional[List[Any]]]:
    """
    CUDA-only 验证评估循环（compute_loss 优先）。
    返回：
      avg_loss, avg_metrics(可选), avg_loss_dict(可选), outputs_samples(可选)
    说明：
      - avg_loss_dict：若模型/compute_loss 提供了 per-item 的 loss_dict，会进行逐键平均；
      - outputs_samples：仅在 return_outputs=True 时返回，包含最多 max_logged_batches 个“已 detach”的 outputs 样例用于日志抓取。
    """
    _assert_cuda_device(device)

    model.eval()
    total_loss = 0.0
    num_batches = 0

    # 聚合 loss_dict
    loss_dict_accum: Dict[str, float] = {}
    loss_dict_keys: Optional[List[str]] = None

    # 聚合 metrics
    metrics_sum: Dict[str, float] = {}

    outputs_samples: List[Any] = []

    for b_idx, raw_batch in enumerate(val_loader):
        inputs = (
            prepare_inputs(raw_batch, device)
            if prepare_inputs is not None
            else _maybe_default_prepare_inputs(raw_batch, device)
        )

        # 更可读的 autocast 作用域
        with torch.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else contextlib.nullcontext():
            outputs = model(**inputs)

            # compute_loss 优先
            if compute_loss is not None:
                loss = compute_loss(outputs, raw_batch)
            else:
                loss = _extract_loss_from_outputs(outputs)
                if loss is None:
                    raise RuntimeError(
                        "evaluate 阶段未提供 compute_loss，且模型输出中无 `.loss`。"
                    )

            total_loss += float(loss.item())
            num_batches += 1

            # loss_dict 聚合
            ld = _extract_loss_dict(outputs)
            if ld is not None:
                if loss_dict_keys is None:
                    loss_dict_keys = list(ld.keys())
                    for k in loss_dict_keys:
                        loss_dict_accum[k] = 0.0
                for k in loss_dict_keys:
                    if k in ld:
                        loss_dict_accum[k] += float(ld[k].item())

            # metrics 聚合
            if compute_metrics is not None:
                batch_metrics = compute_metrics(outputs, raw_batch)
                for k, v in batch_metrics.items():
                    metrics_sum[k] = metrics_sum.get(k, 0.0) + float(v)

            # 可选抓取 outputs 样例（已 detach）
            if return_outputs and len(outputs_samples) < max_logged_batches:
                outputs_samples.append(_detach_outputs_for_logging(outputs))

    avg_loss = total_loss / max(1, num_batches)

    avg_metrics = None
    if compute_metrics is not None and num_batches > 0:
        avg_metrics = {k: v / num_batches for k, v in metrics_sum.items()}

    avg_loss_dict = None
    if loss_dict_accum and num_batches > 0:
        avg_loss_dict = {k: v / num_batches for k, v in loss_dict_accum.items()}

    return (
        avg_loss,
        avg_metrics,
        avg_loss_dict,
        (outputs_samples if return_outputs else None),
    )


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    scaler: Optional[torch.cuda.amp.GradScaler],
    step_or_epoch: int,
    best_val_loss: float,
    save_dir: str,
    prefix: str = 'checkpoint'
) -> None:
    """保存训练检查点（模型、优化器、调度器、scaler、状态）。
    文件命名：{prefix}_{step_or_epoch}.pt"""
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{prefix}_{step_or_epoch}.pt")
    state: Dict[str, Any] = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict() if scheduler else None,
        'scaler': scaler.state_dict() if scaler else None,
        'step_or_epoch': step_or_epoch,
        'best_val_loss': best_val_loss,
    }
    torch.save(state, save_path)
    print(f"[Info] Checkpoint saved to {save_path}")