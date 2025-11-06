import os
import sys
import time
import math
import json
import warnings
from typing import Any, Callable, Dict, Optional, Tuple, List

import torch
from tqdm import tqdm

from .trainer_utils import train_step_core, evaluate
# 新增导入：时间与项目内自定义日志系统
from datetime import datetime
from ..logger.zeqi_train_logger import zeqi_train_logger

# --------------------------
# 杂项：checkpoint & logger
# --------------------------

def default_logger(msg: str) -> None:
    print(msg, flush=True)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    scaler: Optional[torch.cuda.amp.GradScaler],
    tag: str,
    best_metric: Optional[float],
    ckpt_dir: str,
    prefix: str = "ckpt",
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    os.makedirs(ckpt_dir, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "tag": tag,
        "best_metric": best_metric,
        "extra": extra or {},
        "ts": time.time(),
        "torch_version": torch.__version__,
    }
    path = os.path.join(ckpt_dir, f"{prefix}_{tag}.pt")
    torch.save(state, path)
    return path


# -----------------------------------
# 手动早停：Ctrl+T 非阻塞检测（最佳努力）
# -----------------------------------

class ManualStopper:
    """
    - Windows: 使用 msvcrt.kbhit()/getch() 捕获 Ctrl+T (b'\\x14')
    - POSIX  : 使用 select + termios 原始模式捕获 ASCII 0x14
    如果当前环境不支持非阻塞输入，会降级为“不可用”，并仅警告一次。
    """
    def __init__(self, logger: Callable[[str], None] = default_logger) -> None:
        self._warned = False
        self._enabled = True
        self._logger = logger
        self._platform = os.name  # 'nt' or 'posix'
        self._posix_setup_done = False
        self._orig_termios = None

        if self._platform == "nt":
            try:
                import msvcrt  # noqa
            except Exception:
                self._enabled = False
        else:
            # 检查 stdin 是否是 tty
            if not sys.stdin or not sys.stdin.isatty():
                self._enabled = False

    def _posix_enter_raw(self):
        if self._posix_setup_done:
            return
        try:
            import termios, tty  # noqa
            self._orig_termios = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
            self._posix_setup_done = True
        except Exception:
            self._enabled = False

    def _posix_leave_raw(self):
        if self._posix_setup_done and self._orig_termios is not None:
            try:
                import termios  # noqa
                termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._orig_termios)
            except Exception:
                pass
            self._posix_setup_done = False

    def poll_ctrl_t(self) -> bool:
        """
        返回 True 表示检测到 Ctrl+T（ASCII 0x14）
        """
        if not self._enabled:
            if not self._warned:
                self._logger("[Warn] ManualStopper 不可用（当前环境不支持非阻塞键盘输入）；Ctrl+T 手动早停已禁用。")
                self._warned = True
            return False

        if self._platform == "nt":
            import msvcrt
            if msvcrt.kbhit():
                ch = msvcrt.getch()
                # Ctrl+T = 0x14；某些控制台可能返回前置 0/224 的扩展码，再读一次
                if ch in (b'\x00', b'\xe0') and msvcrt.kbhit():
                    ch = msvcrt.getch()
                if ch == b'\x14':
                    return True
            return False
        else:
            # POSIX
            import select
            self._posix_enter_raw()
            try:
                r, _, _ = select.select([sys.stdin], [], [], 0)
                if r:
                    ch = sys.stdin.read(1)
                    if ch and ord(ch) == 0x14:  # Ctrl+T
                        return True
            except Exception:
                # 如果发生错误，不要每步都警告，禁用即可
                self._enabled = False
            return False

    def confirm(self) -> bool:
        """
        阻塞式确认：Y/N
        """
        self._logger("检测到 Ctrl+T：暂停训练。确认早停？输入 Y 确认 / N 继续：")
        try:
            ans = input().strip().lower()
            return ans in ("y", "yes")
        except EOFError:
            return False
        finally:
            if self._platform == "posix":
                self._posix_leave_raw()


# -----------------------------------
# 指标早停/比较器
# -----------------------------------

class MetricTracker:
    def __init__(self, mode: str = "min", min_delta: float = 0.0) -> None:
        assert mode in ("min", "max")
        self.mode = mode
        self.min_delta = float(min_delta)
        self.best: Optional[float] = None

    def is_better(self, current: float) -> bool:
        if self.best is None:
            return True
        if self.mode == "min":
            return (self.best - current) > self.min_delta
        else:  # "max"
            return (current - self.best) > self.min_delta

    def update(self, current: float) -> bool:
        """更新并返回是否刷新 best"""
        if self.is_better(current):
            self.best = current
            return True
        return False


# -----------------------------------
# 统一训练主循环（epoch 或 steps 二选一）
# -----------------------------------

def train_unified(
    *,
    # 数据与模型
    model: torch.nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: Optional[torch.utils.data.DataLoader],
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    device: torch.device,

    # 适配 train_step_core / evaluate - 添加默认值
    train_step_fn: Callable[..., Dict[str, Any]] = train_step_core,
    eval_fn: Callable[..., Tuple[float, Optional[Dict[str, float]], Optional[Dict[str, float]], Optional[List[Any]]]] = evaluate,
    prepare_inputs: Optional[Callable[[Dict[str, Any], torch.device], Dict[str, Any]]] = None,
    compute_loss: Optional[Callable[[Any, Dict[str, Any]], torch.Tensor]] = None,
    compute_metrics: Optional[Callable[[Any, Dict[str, Any]], Dict[str, float]]] = None,

    # 训练时长（只能二选一）
    max_epochs: Optional[int] = None,
    max_steps: Optional[int] = None,

    # 精度、梯度
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    clip_grad_norm: Optional[float] = 1.0,
    grad_accum_steps: int = 1,

    # 日志与进度（外部 console 日志可选；若不提供，则必须提供 log_save_dir）
    logger: Optional[Callable[[str], None]] = None,
    log_interval: int = 100,          # 文本日志（console）步间隔
    ema_alpha: float = 0.1,           # 进度条展示 EMA 的平滑系数（0-1，越大响应越快）
    log_save_dir: Optional[str] = None,  # 若提供，则在该目录下创建“人类友好时间戳”子目录并使用内部 zeqi_train_logger

    # 评估与保存
    eval_interval: Optional[int] = None,  # step 模式下需要；epoch 模式默认每个 epoch 都评估
    checkpoint_dir: Optional[str] = None,
    checkpoint_interval_steps: Optional[int] = None,
    checkpoint_interval_epochs: Optional[int] = None,
    final_save_fn: Optional[Callable[[torch.nn.Module], None]] = None,

    # 早停：自动 & 手动
    early_stopping: Optional[Dict[str, Any]] = None,  # {"metric": "val_loss", "mode": "min"|"max", "patience": int, "min_delta": float}
    enable_manual_stop: bool = True,  # Ctrl+T
) -> None:
    """
    统一训练主循环（支持 epoch 或 step 模式）：
    - 仅允许设置 max_epochs 或 max_steps 之一；
    - 可选 console 日志函数 logger；若不提供，则必须提供 log_save_dir（内部日志保存路径）至少其一。
    - 内部日志系统使用 zeqi_train_logger（JSONL + 按大小滚动）；
    - 训练期间支持 Ctrl+T 触发“手动早停”：暂停->询问确认->Y停止/N继续；
    - 进度条仅显示 EMA step-loss；
    - 评估使用 eval_fn，可返回 avg_loss_dict / outputs 样例；
    - checkpoint：支持 best（按指标）与周期性（步/epoch）；
    - 早停：支持自定义指标（默认 val_loss）、mode(min/max)、patience、min_delta；
    - 梯度累积：由外层维护 step_idx_in_accum 传给 train_step_fn。
    """

    # ------- 模式合法性检查 -------
    use_epoch_mode = (max_epochs is not None) and (max_steps is None)
    use_step_mode  = (max_steps is not None) and (max_epochs is None)
    if not (use_epoch_mode ^ use_step_mode):
        raise ValueError("请只设置 max_epochs 或 max_steps 其中之一。")

    # ------- 外部/内部日志器约束 -------
    if (logger is None) and (log_save_dir is None):
        raise ValueError("必须提供 logger（外部console）或 log_save_dir（内部日志保存路径）至少其一。")

    # console 日志器（用于即时输出）
    console_logger = logger or default_logger

    # 内部训练日志器（可选）
    train_logger_obj: Optional[zeqi_train_logger] = None
    ts_name = None
    if log_save_dir is not None:
        ts_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")  # 人类友好时间戳
        log_root_dir = os.path.abspath(log_save_dir)
        # 以 task_name=时间戳，logger_name 固定为 "train"
        train_logger_obj = zeqi_train_logger(
            logger_name="train",
            log_freq=1,  # 由本循环控制记录频率
            log_root_dir=log_root_dir,
            task_name=ts_name,
            max_file_mb=50,
            thread_safe=True,
            use_file_lock=False,
            resume=False,
            allow_resume_if_done=False,
        )
        # 元数据
        dataset_len: Optional[int] = None
        try:
            if hasattr(train_loader, "dataset") and hasattr(train_loader.dataset, "__len__"):
                dataset_len = len(train_loader.dataset)  # type: ignore
        except Exception:
            dataset_len = None
        train_logger_obj.write_metadata(
            dataset_length=dataset_len,
            total_epochs=(max_epochs if use_epoch_mode else None),
            early_stop=bool(early_stopping),
            device=str(device),
            extra={
                "mode": ("epoch" if use_epoch_mode else "step"),
                "eval_interval": eval_interval,
                "ckpt_dir": checkpoint_dir,
                "ckpt_steps": checkpoint_interval_steps,
                "ckpt_epochs": checkpoint_interval_epochs,
            }
        )

    # ------- 早停器（自动） -------
    es_metric_name = "val_loss"
    es_mode = "min"
    es_patience = 0
    es_min_delta = 0.0
    if early_stopping:
        es_metric_name = early_stopping.get("metric", "val_loss")
        es_mode = early_stopping.get("mode", "min")
        es_patience = int(early_stopping.get("patience", 0))
        es_min_delta = float(early_stopping.get("min_delta", 0.0))
    metric_tracker = MetricTracker(mode=es_mode, min_delta=es_min_delta)
    no_improve_count = 0

    # ------- 手动早停器 -------
    stopper = ManualStopper(logger=console_logger) if enable_manual_stop else None

    # ------- 统一日志头 -------
    _start_msg = (f"[Info] Train start | mode={'epoch' if use_epoch_mode else 'step'} | "
                  f"eval_interval={eval_interval} | ckpt_dir={checkpoint_dir} | "
                  f"ckpt_steps={checkpoint_interval_steps} | ckpt_epochs={checkpoint_interval_epochs} | "
                  f"early_stop={bool(early_stopping)} metric={es_metric_name} mode={es_mode} patience={es_patience} min_delta={es_min_delta}")
    console_logger(_start_msg)
    if train_logger_obj is not None:
        train_logger_obj.log_message("INFO", _start_msg)

    # ------- 进度条与计数器 -------
    global_step = 0
    ema_loss: Optional[float] = None
    accum_idx = 0  # [0 .. grad_accum_steps-1]

    # ------- 辅助函数 -------
    def _should_eval(now_step: int, end_of_epoch: bool) -> bool:
        if use_epoch_mode:
            # epoch 模式：每个 epoch 结束评估
            return end_of_epoch
        else:
            # step 模式：按 eval_interval 评估
            return (eval_interval is not None) and (now_step % eval_interval == 0)

    def _do_eval_and_save(tag: str):
        nonlocal no_improve_count
        if val_loader is None:
            return None

        model.eval()
        try:
            val_loss, val_metrics, val_loss_dict, _ = eval_fn(
                model=model,
                val_loader=val_loader,
                device=device,
                prepare_inputs=prepare_inputs,
                compute_loss=compute_loss,
                compute_metrics=compute_metrics,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                return_outputs=False,
            )
        except Exception as e:
            warnings.warn(f"[Warn] 评估出现异常：{e}")
            return None

        # 选择用于早停/最佳的指标
        if es_metric_name == "val_loss":
            metric_value = float(val_loss)
        else:
            # 先从 metrics 中找，再从 loss_dict 中找
            metric_value = None
            if val_metrics and es_metric_name in val_metrics:
                metric_value = float(val_metrics[es_metric_name])
            elif val_loss_dict and es_metric_name in val_loss_dict:
                metric_value = float(val_loss_dict[es_metric_name])

            if metric_value is None:
                warnings.warn(f"[Warn] 未找到早停指标 {es_metric_name}，回退为 val_loss。")
                metric_value = float(val_loss)

        # 日志输出
        eval_record = {
            "type": "eval",
            "tag": tag,
            "val_loss": val_loss,
            "val_metrics": val_metrics or {},
            "val_loss_dict": val_loss_dict or {},
            "metric_name": es_metric_name,
            "metric_value": metric_value,
            "global_step": global_step
        }
        console_logger(json.dumps(eval_record, ensure_ascii=False))
        if train_logger_obj is not None:
            merged_metrics: Dict[str, Any] = {"val_loss": float(val_loss)}
            if val_metrics:
                merged_metrics.update({k: float(v) for k, v in val_metrics.items()})
            if val_loss_dict:
                # 可能有与 val_metrics 重名的键，这里不覆盖前者
                for k, v in val_loss_dict.items():
                    merged_metrics.setdefault(k, float(v))
            train_logger_obj.log_metrics(
                step=global_step,
                epoch=None,
                metrics=merged_metrics,
                tag=tag,
                metric_name=es_metric_name,
                metric_value=float(metric_value),
            )

        # best & 早停
        improved = metric_tracker.update(metric_value)
        if improved:
            no_improve_count = 0
            if checkpoint_dir:
                path = save_checkpoint(model, optimizer, scheduler, scaler,
                                       tag=tag, best_metric=metric_tracker.best,
                                       ckpt_dir=checkpoint_dir, prefix="best")
                _best_msg = f"[Info] 保存最佳模型：{path}（{es_metric_name}={metric_tracker.best:.6f}）"
                console_logger(_best_msg)
                if train_logger_obj is not None:
                    train_logger_obj.log_message("INFO", _best_msg)
        else:
            no_improve_count += 1
            if es_patience > 0 and no_improve_count > es_patience:
                _es_msg = f"[Info] 触发早停：patience={es_patience}, 指标={es_metric_name}"
                console_logger(_es_msg)
                if train_logger_obj is not None:
                    train_logger_obj.log_message("INFO", _es_msg)
                return "early_stop"

        model.train()
        return None

    # ------- 训练主体 -------
    if use_epoch_mode:
        # 预估总步数仅用于展示，不影响逻辑
        total_steps = max_epochs * max(1, len(train_loader))
        pbar = tqdm(total=total_steps, desc="Training (epoch mode)", leave=True)
        for epoch in range(1, max_epochs + 1):
            model.train()
            epoch_loss_sum = 0.0
            epoch_step_cnt = 0

            for step, raw_batch in enumerate(train_loader, 1):
                # 手动早停检测（非阻塞）
                if stopper and stopper.poll_ctrl_t():
                    if stopper.confirm():
                        console_logger("[Info] 手动早停已确认：停止训练。")
                        if train_logger_obj is not None:
                            train_logger_obj.log_message("INFO", "手动早停已确认：停止训练。")
                        pbar.close()
                        if final_save_fn:
                            console_logger("[Info] 执行最终保存 ...")
                            if train_logger_obj is not None:
                                train_logger_obj.log_message("INFO", "执行最终保存 ...")
                            final_save_fn(model)
                        if train_logger_obj is not None:
                            train_logger_obj.mark_finished()
                        return
                    else:
                        console_logger("[Info] 取消早停，继续训练。")
                        if train_logger_obj is not None:
                            train_logger_obj.log_message("INFO", "取消早停，继续训练。")

                # 单步训练
                ret = train_step_fn(
                    model=model,
                    batch=raw_batch,
                    device=device,
                    optimizer=optimizer,
                    prepare_inputs=prepare_inputs,
                    compute_loss=compute_loss,
                    scaler=scaler,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                    clip_grad_norm=clip_grad_norm,
                    scheduler_step=(scheduler.step if scheduler else None),
                    grad_accum_steps=grad_accum_steps,
                    step_idx_in_accum=accum_idx,
                    # detect_anomaly 默认为 False
                )
                accum_idx = (accum_idx + 1) % grad_accum_steps

                loss_val = float(ret["loss"])
                epoch_loss_sum += loss_val
                epoch_step_cnt += 1
                global_step += 1
                # EMA 更新（仅用于进度条展示）
                ema_loss = loss_val if ema_loss is None else (ema_alpha * loss_val + (1 - ema_alpha) * ema_loss)

                # 进度条只显示 EMA
                pbar.update(1)
                pbar.set_postfix({"ema_loss": f"{ema_loss:.4f}"})

                # 周期性文本日志（console）与内部指标日志
                if (global_step % log_interval) == 0:
                    train_record = {
                        "type": "train",
                        "epoch": epoch,
                        "step_in_epoch": step,
                        "global_step": global_step,
                        "loss": loss_val,
                        "ema_loss": ema_loss,
                        "loss_dict": ret.get("loss_dict") or {},
                        "grad_norm": ret.get("grad_norm"),
                        "lrs": ret.get("lrs"),
                        "stepped": ret.get("stepped"),
                    }
                    console_logger(json.dumps(train_record, ensure_ascii=False))
                    if train_logger_obj is not None:
                        metrics_payload: Dict[str, Any] = {"loss": float(loss_val), "ema_loss": float(ema_loss)}
                        loss_dict = ret.get("loss_dict") or {}
                        for k, v in loss_dict.items():
                            metrics_payload[k] = float(v)
                        train_logger_obj.log_metrics(
                            step=global_step,
                            epoch=epoch,
                            metrics=metrics_payload,
                            grad_norm=ret.get("grad_norm"),
                            lrs=ret.get("lrs"),
                            stepped=ret.get("stepped"),
                        )

                # 周期性 checkpoint（按步）
                if checkpoint_dir and checkpoint_interval_steps and (global_step % checkpoint_interval_steps == 0):
                    path = save_checkpoint(model, optimizer, scheduler, scaler,
                                           tag=f"step_{global_step}", best_metric=metric_tracker.best,
                                           ckpt_dir=checkpoint_dir, prefix="step")
                    _ckpt_msg = f"[Info] 周期性保存（步）: {path}"
                    console_logger(_ckpt_msg)
                    if train_logger_obj is not None:
                        train_logger_obj.log_message("INFO", _ckpt_msg)

            # epoch 结束日志（该 epoch 的平均）
            if epoch_step_cnt > 0:
                _epoch_summary = f"[Info] Epoch {epoch} 完成：avg_train_loss={epoch_loss_sum/epoch_step_cnt:.6f}"
                console_logger(_epoch_summary)
                if train_logger_obj is not None:
                    train_logger_obj.log_message("INFO", _epoch_summary)

            # 周期性 checkpoint（按 epoch）
            if checkpoint_dir and checkpoint_interval_epochs and (epoch % checkpoint_interval_epochs == 0):
                path = save_checkpoint(model, optimizer, scheduler, scaler,
                                       tag=f"epoch_{epoch}", best_metric=metric_tracker.best,
                                       ckpt_dir=checkpoint_dir, prefix="epoch")
                _ckpt_epoch_msg = f"[Info] 周期性保存（epoch）: {path}"
                console_logger(_ckpt_epoch_msg)
                if train_logger_obj is not None:
                    train_logger_obj.log_message("INFO", _ckpt_epoch_msg)

            # 评估 & best / 早停
            end_flag = None
            if _should_eval(global_step, end_of_epoch=True):
                end_flag = _do_eval_and_save(tag=f"epoch_{epoch}")
            if end_flag == "early_stop":
                pbar.close()
                if final_save_fn:
                    console_logger("[Info] 执行最终保存 ...")
                    if train_logger_obj is not None:
                        train_logger_obj.log_message("INFO", "执行最终保存 ...")
                    final_save_fn(model)
                if train_logger_obj is not None:
                    train_logger_obj.mark_finished()
                return

        pbar.close()

    else:
        # step 模式
        assert isinstance(max_steps, int) and max_steps > 0
        pbar = tqdm(total=max_steps, desc="Training (step mode)", leave=True)

        loader_iter = iter(train_loader)
        while global_step < max_steps:
            # 手动早停检测（非阻塞）
            if stopper and stopper.poll_ctrl_t():
                if stopper.confirm():
                    console_logger("[Info] 手动早停已确认：停止训练。")
                    if train_logger_obj is not None:
                        train_logger_obj.log_message("INFO", "手动早停已确认：停止训练。")
                    pbar.close()
                    if final_save_fn:
                        console_logger("[Info] 执行最终保存 ...")
                        if train_logger_obj is not None:
                            train_logger_obj.log_message("INFO", "执行最终保存 ...")
                        final_save_fn(model)
                    if train_logger_obj is not None:
                        train_logger_obj.mark_finished()
                    return
                else:
                    console_logger("[Info] 取消早停，继续训练。")
                    if train_logger_obj is not None:
                        train_logger_obj.log_message("INFO", "取消早停，继续训练。")

            # 取 batch（耗尽则重建迭代器）
            try:
                raw_batch = next(loader_iter)
            except StopIteration:
                loader_iter = iter(train_loader)
                raw_batch = next(loader_iter)

            # 单步训练
            ret = train_step_fn(
                model=model,
                batch=raw_batch,
                device=device,
                optimizer=optimizer,
                prepare_inputs=prepare_inputs,
                compute_loss=compute_loss,
                scaler=scaler,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                clip_grad_norm=clip_grad_norm,
                scheduler_step=(scheduler.step if scheduler else None),
                grad_accum_steps=grad_accum_steps,
                step_idx_in_accum=accum_idx,
            )
            accum_idx = (accum_idx + 1) % grad_accum_steps

            loss_val = float(ret["loss"])
            global_step += 1
            # EMA 更新（仅用于进度条展示）
            ema_loss = loss_val if ema_loss is None else (ema_alpha * loss_val + (1 - ema_alpha) * ema_loss)

            pbar.update(1)
            pbar.set_postfix({"ema_loss": f"{ema_loss:.4f}"})

            # 文本日志（console）与内部指标日志
            if (global_step % log_interval) == 0:
                train_record = {
                    "type": "train",
                    "global_step": global_step,
                    "loss": loss_val,
                    "ema_loss": ema_loss,
                    "loss_dict": ret.get("loss_dict") or {},
                    "grad_norm": ret.get("grad_norm"),
                    "lrs": ret.get("lrs"),
                    "stepped": ret.get("stepped"),
                }
                console_logger(json.dumps(train_record, ensure_ascii=False))
                if train_logger_obj is not None:
                    metrics_payload: Dict[str, Any] = {"loss": float(loss_val), "ema_loss": float(ema_loss)}
                    loss_dict = ret.get("loss_dict") or {}
                    for k, v in loss_dict.items():
                        metrics_payload[k] = float(v)
                    train_logger_obj.log_metrics(
                        step=global_step,
                        epoch=None,
                        metrics=metrics_payload,
                        grad_norm=ret.get("grad_norm"),
                        lrs=ret.get("lrs"),
                        stepped=ret.get("stepped"),
                    )

            # 周期性 checkpoint（按步）
            if checkpoint_dir and checkpoint_interval_steps and (global_step % checkpoint_interval_steps == 0):
                path = save_checkpoint(model, optimizer, scheduler, scaler,
                                       tag=f"step_{global_step}", best_metric=metric_tracker.best,
                                       ckpt_dir=checkpoint_dir, prefix="step")
                _ckpt_msg = f"[Info] 周期性保存（步）: {path}"
                console_logger(_ckpt_msg)
                if train_logger_obj is not None:
                    train_logger_obj.log_message("INFO", _ckpt_msg)

            # 评估 & best / 早停
            end_flag = None
            if _should_eval(global_step, end_of_epoch=False) or global_step == max_steps:
                end_flag = _do_eval_and_save(tag=f"step_{global_step}")
            if end_flag == "early_stop":
                pbar.close()
                if final_save_fn:
                    console_logger("[Info] 执行最终保存 ...")
                    if train_logger_obj is not None:
                        train_logger_obj.log_message("INFO", "执行最终保存 ...")
                    final_save_fn(model)
                if train_logger_obj is not None:
                    train_logger_obj.mark_finished()
                return

        pbar.close()

    # 训练自然结束
    if final_save_fn:
        console_logger("[Info] 训练完成，执行最终保存 ...")
        if train_logger_obj is not None:
            train_logger_obj.log_message("INFO", "训练完成，执行最终保存 ...")
        final_save_fn(model)

    if train_logger_obj is not None:
        train_logger_obj.mark_finished()

