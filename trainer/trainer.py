"""
新版训练器（Trainer）模块
---------------------------------
提供统一训练入口与完整的训练骨架，支持：
- 训练模式：step/epoch 双模式；
- 设备与 AMP：自动设备选择、AMP 自动/逐层策略；
- 梯度策略：累积、裁剪与异常监控；
- 评估与早停：按 step/epoch 验证、配置化早停；
- Checkpoint：保存/恢复、best 权重导出；
- 日志体系：训练日志、异常统一日志（FATAL/WARN）、调试安全网；
- 回调事件：训练各阶段统一分发。

使用示例请参考 demo_trainer_usage.py 与 README.md。
本模块旨在作为“可靠的训练骨架”，在异常情况下尽可能记录信息且不影响主流程。
"""
from __future__ import annotations

import os
import time
import math
from typing import Any, Iterable

try:
    import torch
    from torch import nn
    from torch.optim import Optimizer
except Exception:
    torch = None  # type: ignore
    nn = None  # type: ignore
    Optimizer = None  # type: ignore

from .types import TrainConfig, TrainState
from .checkpoint import CheckpointManager
from .logger_adapter import LoggerAdapter
from .callbacks import Callback
from .manual_stop import ManualStopper
try:
    from trainer_old.lr_lambda import make_lr_lambda  # 统一入口将优先使用此实现
except Exception:
    make_lr_lambda = None  # type: ignore


class Trainer:
    """
    统一训练入口（骨架）：支持 step/epoch 两种模式、AMP、梯度累积、早停、检查点与回调事件。

    使用方式（最小）：
      trainer = Trainer(cfg, model, optimizer, loss_fn, logger, ckpt, callbacks=[...])
      trainer.run(train_loader, val_loader)
    """

    def __init__(
        self,
        cfg: TrainConfig,
        model: Any,
        optimizer: Any,
        loss_fn: Any,
        logger: LoggerAdapter,
        ckpt: CheckpointManager,
        callbacks: list[Callback] | None = None,
        scheduler: Any | None = None,
    ) -> None:
        self.cfg = cfg
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.logger = logger
        self.ckpt = ckpt
        self.callbacks = callbacks or []
        self.scheduler = scheduler
        # Debug 监控配置与记录器
        self.debug_logger: LoggerAdapter | None = None
        # 统一异常记录器（懒创建）
        self.error_logger: LoggerAdapter | None = None
        self._debug_cfg = (self.cfg.debug_monitor or {}) if hasattr(self.cfg, "debug_monitor") else {}
        self._debug_enabled = bool(self._debug_cfg.get("enabled", False))
        self._debug_level = str(self._debug_cfg.get("level", "light")).strip().lower()
        try:
            self._debug_check_freq = int(self._debug_cfg.get("check_freq", 50))
        except Exception:
            self._debug_check_freq = 50
        self._debug_hook_handles: list[Any] = []

        # 设备
        dev = cfg.device or ("cuda" if (torch and torch.cuda.is_available()) else "cpu")
        self.device = torch.device(dev) if torch else dev

        # AMP scaler
        self.scaler = None
        if torch and str(self.device).startswith("cuda") and bool(cfg.use_amp):
            try:
                self.scaler = torch.cuda.amp.GradScaler()
            except Exception:
                self.scaler = None

        # 状态
        self.state = TrainState(
            mode=("step" if cfg.max_steps is not None else "epoch"),
            current_epoch=0,
            global_step=0,
            step_in_epoch=0,
            accum_idx=0,
            device=str(self.device),
        )

        # 手动早停
        self.manual_stop = ManualStopper(cfg.checkpoint_dir or "./checkpoints") if bool(cfg.enable_manual_stop) else None
        # 统一异常的 FATAL 联动停止标记（仅影响停止判断，不修改主日志）
        self._fatal_triggered = False

        # 将模型放到设备
        if torch and isinstance(self.model, nn.Module):
            self.model = self.model.to(self.device)

        # AMP 策略（逐层/自动）
        try:
            if bool(self.cfg.use_amp):
                self._apply_amp_policy()
        except Exception:
            pass

        # 若未显式传入 scheduler，且配置提供了 lr_scheduler，则尝试构建
        if self.scheduler is None and isinstance(self.cfg.lr_scheduler, dict):
            try:
                self.scheduler = self._build_lr_scheduler(self.optimizer)
            except Exception:
                self.scheduler = None

        # 初始化 Debug 记录器与严格模式 forward hooks（不打断训练）
        if self._debug_enabled:
            try:
                self._init_debug_logger()
                if self._debug_level == "strict":
                    self._setup_debug_forward_hooks()
            except Exception:
                # debug 初始化失败不影响主流程
                pass

    # ---- 事件分发 ----
    def _dispatch(self, name: str, *args: Any, **kwargs: Any) -> None:
        """分发回调事件到所有 Callback。
        - name: 回调方法名（如 'on_train_start' 等）
        - args/kwargs: 传递给回调的参数
        内部捕获并记录回调异常，不影响主训练流程。
        """
        for cb in self.callbacks:
            fn = getattr(cb, name, None)
            if callable(fn):
                try:
                    fn(self, *args, **kwargs)
                except Exception as _cb_err:
                    # 回调内部异常不影响主流程，记录并转发到 on_exception
                    try:
                        self._record_exception(_cb_err, stage="callback", where=f"{cb.__class__.__name__}.{name}")
                    except Exception:
                        pass
                    self._dispatch("on_exception", exc=_cb_err)

    # ---- 训练入口 ----
    def run(self, train_loader: Iterable[Any], val_loader: Iterable[Any] | None = None) -> None:
        """训练主入口。
        - train_loader: 训练数据迭代器
        - val_loader: 验证数据迭代器（可选）
        写入元数据、分发开始事件，按模式运行训练；异常会被统一记录并在抛出前转发到 on_exception。
        """
        if torch is None:
            raise RuntimeError("需要安装并在可用环境中运行 PyTorch 才能使用 Trainer")

        # 元数据写入
        self.logger.write_metadata(
            config_snapshot=self.cfg.to_yaml_dict(),
            dataset_length=len(train_loader) if hasattr(train_loader, "__len__") else None,
            device=str(self.device),
            early_stop=bool(self.cfg.early_stopping),
        )
        self._dispatch("on_train_start")
        # debug 元数据（独立日志）
        try:
            if self._debug_enabled and self.debug_logger is not None:
                self.debug_logger.write_metadata(
                    config_snapshot=self.cfg.to_yaml_dict(),
                    dataset_length=len(train_loader) if hasattr(train_loader, "__len__") else None,
                    device=str(self.device),
                    early_stop=False,
                    extra={"note": "debug safety net enabled", "level": self._debug_level,
                           "check_freq": int(self._debug_check_freq)}
                )
        except Exception:
            pass

        try:
            if self.state.mode == "epoch":
                self._run_epoch_mode(train_loader, val_loader)
            else:
                self._run_step_mode(train_loader, val_loader)
        except Exception as e:
            # 统一异常记录
            try:
                self._record_exception(e, stage="run", where="run")
            except Exception:
                pass
            self._dispatch("on_exception", exc=e)
            raise
        finally:
            self.logger.mark_finished()
            self._dispatch("on_train_end")

    # ---- 训练恢复 ----
    def load_checkpoint(
        self,
        *,
        path: str | None = None,
        best: bool = False,
        restore_optimizer: bool = True,
        restore_scheduler: bool = True,
        restore_scaler: bool = True,
        strict: bool = True,
    ) -> dict[str, Any]:
        """加载 checkpoint 并恢复训练状态。
        - 如果 best=True，优先从 best 文件恢复；否则从指定 path 恢复。
        - 返回加载的原始对象字典。
        """
        obj: dict[str, Any]
        if best:
            obj = self.ckpt.load_best() or {}
            if not obj:
                raise FileNotFoundError("未找到 best checkpoint")
        else:
            if not path:
                raise ValueError("需要提供 path 或设置 best=True")
            obj = self.ckpt.load(path)

        # 恢复模型权重
        sd = obj.get("model")
        if sd is not None and torch and isinstance(self.model, nn.Module):
            self.model.load_state_dict(sd, strict=strict)

        # 优化器
        if restore_optimizer and self.optimizer is not None:
            opt_sd = obj.get("optimizer")
            if opt_sd is not None and hasattr(self.optimizer, "load_state_dict"):
                try:
                    self.optimizer.load_state_dict(opt_sd)
                except Exception:
                    pass

        # 调度器
        if restore_scheduler and self.scheduler is not None:
            sch_sd = obj.get("scheduler")
            if sch_sd is not None and hasattr(self.scheduler, "load_state_dict"):
                try:
                    self.scheduler.load_state_dict(sch_sd)
                except Exception:
                    pass

        # AMP scaler
        if restore_scaler and self.scaler is not None:
            sc_sd = obj.get("scaler")
            if sc_sd is not None and hasattr(self.scaler, "load_state_dict"):
                try:
                    self.scaler.load_state_dict(sc_sd)
                except Exception:
                    pass

        # 训练状态
        ts = obj.get("train_state")
        if ts is not None and isinstance(ts, dict):
            try:
                self.state = TrainState.from_dict(ts)
            except Exception:
                pass

        return obj

    # ---- 模式实现 ----
    def _run_epoch_mode(self, train_loader: Iterable[Any], val_loader: Iterable[Any] | None) -> None:
        """按 epoch 模式运行训练循环，并在每个 epoch 结束时进行可选验证、保存与早停检查。"""
        assert self.cfg.max_epochs is not None
        max_epochs = int(self.cfg.max_epochs)
        # 进度展示（可选）
        pbar = None
        try:
            from tqdm.auto import tqdm  # type: ignore
            pbar = tqdm(range(1, max_epochs + 1), desc="train (epoch)")
        except Exception:
            pass
        iter_epochs = range(1, max_epochs + 1) if pbar is None else pbar
        for epoch in iter_epochs:
            self.state.current_epoch = epoch
            self._dispatch("on_epoch_start", epoch=epoch)
            try:
                self._train_one_epoch(train_loader)
            except Exception as _e:
                try:
                    self._record_exception(_e, stage="train_epoch", where="_train_one_epoch")
                except Exception:
                    pass
                raise
            # 验证与早停
            if val_loader is not None:
                try:
                    metrics = self._validate(val_loader)
                except Exception as _e:
                    try:
                        self._record_exception(_e, stage="validate", where="_validate")
                    except Exception:
                        pass
                    raise
                self._dispatch("on_validation_end", tag=f"epoch_{epoch}", metrics=metrics)
                self._maybe_early_stop(metrics)
            # checkpoint 按 epoch
            if self.cfg.checkpoint_interval_epochs and epoch % int(self.cfg.checkpoint_interval_epochs) == 0:
                tag = f"epoch_{epoch}"
                try:
                    path = self._save_checkpoint(tag)
                except Exception as _e:
                    try:
                        self._record_exception(_e, stage="save_ckpt", where="_save_checkpoint", extra={"tag": tag})
                    except Exception:
                        pass
                    raise
                self._dispatch("on_save_checkpoint", tag=tag, path=path)
            if self._should_stop():
                break
        # 关闭进度条
        try:
            if pbar is not None:
                pbar.close()
        except Exception:
            pass

    def _run_step_mode(self, train_loader: Iterable[Any], val_loader: Iterable[Any] | None) -> None:
        """按 step 模式运行训练循环，并在满足 eval_interval 时进行验证、保存与早停检查。"""
        assert self.cfg.max_steps is not None
        max_steps = int(self.cfg.max_steps)
        step_iter = self._step_iterator(train_loader)
        # 进度展示（可选）
        pbar = None
        try:
            from tqdm.auto import tqdm  # type: ignore
            pbar = tqdm(range(1, max_steps + 1), desc="train (step)")
        except Exception:
            pass
        iter_steps = range(1, max_steps + 1) if pbar is None else pbar
        for step in iter_steps:
            batch = next(step_iter)
            try:
                self._train_one_step(batch)
            except Exception as _e:
                try:
                    self._record_exception(_e, stage="train_step", where="_train_one_step")
                except Exception:
                    pass
                raise
            # 验证（若设置 eval_interval）
            if self.cfg.eval_interval and step % int(self.cfg.eval_interval) == 0 and val_loader is not None:
                try:
                    metrics = self._validate(val_loader)
                except Exception as _e:
                    try:
                        self._record_exception(_e, stage="validate", where="_validate")
                    except Exception:
                        pass
                    raise
                self._dispatch("on_validation_end", tag=f"step_{step}", metrics=metrics)
                self._maybe_early_stop(metrics)
            # checkpoint 按 step
            if self.cfg.checkpoint_interval_steps and step % int(self.cfg.checkpoint_interval_steps) == 0:
                tag = f"step_{step}"
                try:
                    path = self._save_checkpoint(tag)
                except Exception as _e:
                    try:
                        self._record_exception(_e, stage="save_ckpt", where="_save_checkpoint", extra={"tag": tag})
                    except Exception:
                        pass
                    raise
                self._dispatch("on_save_checkpoint", tag=tag, path=path)
            if self._should_stop():
                break
        # 关闭进度条
        try:
            if pbar is not None:
                pbar.close()
        except Exception:
            pass

    # ---- 训练与验证细节 ----
    def _train_one_epoch(self, train_loader: Iterable[Any]) -> None:
        """在单个 epoch 内遍历训练集，进行前向/反向、日志与停止判断。"""
        self.model.train()
        accum = max(1, int(self.cfg.grad_accum_steps))
        self.optimizer.zero_grad()
        for i, batch in enumerate(train_loader, start=1):
            self.state.step_in_epoch = i
            loss_val = self._compute_and_backprop(batch, accum)
            # 日志
            self.state.global_step += 1
            if self.state.global_step % int(self.cfg.log_interval) == 0:
                self.logger.log_metrics(step=self.state.global_step, epoch=self.state.current_epoch,
                                        metrics={"loss": float(loss_val)})
            if self._should_stop():
                break

    def _train_one_step(self, batch: Any) -> None:
        """处理一个训练 batch（适用于 step 模式）。"""
        self.model.train()
        accum = max(1, int(self.cfg.grad_accum_steps))
        loss_val = self._compute_and_backprop(batch, accum)
        self.state.global_step += 1
        if self.state.global_step % int(self.cfg.log_interval) == 0:
            self.logger.log_metrics(step=self.state.global_step, metrics={"loss": float(loss_val)})

    def _compute_and_backprop(self, batch: Any, accum: int) -> float:
        """计算损失并进行反向传播与优化步进（包含 AMP 与梯度裁剪）。
        - batch: 一个训练样本批次（通常为 (inputs, targets)）
        - accum: 梯度累积步数
        返回: loss 的标量值（float）
        """
        # 支持 AMP
        if torch and str(self.device).startswith("cuda") and bool(self.cfg.use_amp):
            dtype = self.cfg.amp_dtype or "float16"
            autocast_dtype = torch.float16 if dtype == "float16" else (torch.bfloat16 if dtype == "bfloat16" else torch.float16)
            with torch.cuda.amp.autocast(dtype=autocast_dtype):
                loss = self._forward_loss(batch)
            # Debug: 前向损失检查
            try:
                self._debug_check_forward_loss(loss)
            except Exception:
                pass
            if self.scaler is not None:
                self.scaler.scale(loss / accum).backward()
            else:
                (loss / accum).backward()
        else:
            loss = self._forward_loss(batch)
            # Debug: 前向损失检查
            try:
                self._debug_check_forward_loss(loss)
            except Exception:
                pass
            (loss / accum).backward()

        self.state.accum_idx = (self.state.accum_idx + 1) % accum
        if self.state.accum_idx == 0:
            # 先进行梯度裁剪（如启用），AMP 情况下需要先 unscale
            if torch is not None:
                try:
                    if self.scaler is not None:
                        self.scaler.unscale_(self.optimizer)
                    if self.cfg.clip_grad_norm is not None or self.cfg.clip_grad_value is not None:
                        import torch.nn.utils as nnutils  # type: ignore
                        params = self.model.parameters() if hasattr(self.model, "parameters") else []
                        if self.cfg.clip_grad_norm is not None:
                            norm_type = (self.cfg.clip_grad_norm_type if self.cfg.clip_grad_norm_type is not None else 2.0)
                            try:
                                nnutils.clip_grad_norm_(params, max_norm=float(self.cfg.clip_grad_norm), norm_type=float(norm_type))
                            except Exception:
                                pass
                        if self.cfg.clip_grad_value is not None:
                            try:
                                nnutils.clip_grad_value_(params, clip_value=float(self.cfg.clip_grad_value))
                            except Exception:
                                pass
                except Exception:
                    pass
            # Debug: 反向梯度检查（在裁剪之后、步进之前）
            try:
                self._debug_check_gradients()
            except Exception:
                pass
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            if self.scheduler is not None and hasattr(self.scheduler, "step"):
                try:
                    self.scheduler.step()
                except Exception as _sch_err:
                    try:
                        self._record_exception(_sch_err, stage="lr_scheduler", where="scheduler.step", severity="WARN")
                    except Exception:
                        pass
            # Debug: 参数检查（步进后偶尔检查）
            try:
                self._debug_check_parameters()
            except Exception:
                pass
        return float(loss.detach().cpu().item())

    def _forward_loss(self, batch: Any) -> Any:
        """前向计算并返回损失。
        约定 batch=(x, y)，模型返回 preds，损失函数计算 loss(preds, y)。
        返回: 张量损失值。
        """
        # 假定 batch 为 (inputs, targets)
        x, y = batch
        x = x.to(self.device)
        y = y.to(self.device)
        preds = self.model(x)
        loss = self.loss_fn(preds, y)
        return loss

    def _step_iterator(self, loader: Iterable[Any]):
        """无限迭代器：循环遍历 loader 以供 step 模式使用。"""
        while True:
            for b in loader:
                yield b

    @torch.no_grad()
    def _validate(self, val_loader: Iterable[Any]) -> dict[str, Any]:
        """在验证集上计算平均损失，返回指标字典（例如 {'val_loss': 0.123}）。"""
        self.model.eval()
        total_loss = 0.0
        n = 0
        for batch in val_loader:
            x, y = batch
            x = x.to(self.device)
            y = y.to(self.device)
            preds = self.model(x)
            loss = self.loss_fn(preds, y)
            total_loss += float(loss.detach().cpu().item())
            n += 1
        avg = total_loss / max(1, n)
        try:
            if self._debug_enabled and not math.isfinite(avg):
                # 仅记录，不打断训练
                self._debug_log(f"Validation loss 非有限值：val_avg={avg}")
        except Exception:
            pass
        return {"val_loss": avg}

    # ---- 早停与停止判断 ----
    def _maybe_early_stop(self, metrics: dict[str, Any]) -> None:
        es = self.cfg.early_stopping
        if not es:
            return
        metric_name = es.get("metric", "val_loss")
        mode = es.get("mode", "min")
        patience = int(es.get("patience", 0))
        min_delta = float(es.get("min_delta", 0.0))
        cur = metrics.get(metric_name)
        if cur is None:
            return
        best = self.state.best_metric
        improved = False
        if best is None:
            improved = True
        else:
            if mode == "min":
                improved = cur < best - min_delta
            else:
                improved = cur > best + min_delta
        try:
            self.logger.log_message(
                "INFO",
                f"EarlyStop check: metric={metric_name}, cur={float(cur):.6f}, best={(best if best is not None else 'None')}, "
                f"improved={improved}, mode={mode}, min_delta={min_delta}"
            )
        except Exception:
            pass
        if improved:
            self.state.best_metric = cur
            self.state.no_improve_count = 0
            # 保存 best checkpoint
            tag = f"best_{self.state.mode}_{self.state.global_step if self.state.mode=='step' else self.state.current_epoch}"
            self._save_checkpoint(tag, is_best=True)
        else:
            self.state.no_improve_count += 1
        if patience > 0 and self.state.no_improve_count >= patience:
            self.logger.log_message("INFO", f"Early stopping triggered (metric={metric_name}, patience={patience}).")
            # 使用 stop.flag 作为标志以统一停止入口
            if self.manual_stop is not None:
                try:
                    open(self.manual_stop.flag_path, "w").close()
                except Exception:
                    pass

    # ---- 学习率统一入口 ----
    def _build_lr_scheduler(self, optimizer: Any) -> Any | None:
        """根据 cfg.lr_scheduler 构建学习率调度器。
        支持类型：
          - type='lambda'：使用 trainer_old.lr_lambda.make_lr_lambda 生成 LambdaLR。
            可选键：warmup_ratio、min_factor、mode（'epoch'|'step'|'auto'）。
        """
        if self.cfg.lr_scheduler is None or not isinstance(self.cfg.lr_scheduler, dict) or optimizer is None:
            return None
        if torch is None:
            return None
        typ = str(self.cfg.lr_scheduler.get("type", "")).strip().lower()
        if typ != "lambda" or make_lr_lambda is None:
            return None
        warmup_ratio = float(self.cfg.lr_scheduler.get("warmup_ratio", 0.1))
        min_factor = float(self.cfg.lr_scheduler.get("min_factor", 0.01))
        mode = str(self.cfg.lr_scheduler.get("mode", "auto")).strip().lower()
        # 自动模式：根据当前训练模式选择 total 参数
        if mode == "auto":
            mode = self.state.mode
        if mode == "epoch":
            total_epochs = int(self.cfg.max_epochs or 0)
            lr_lambda = make_lr_lambda(total_epochs=total_epochs, warmup_ratio=warmup_ratio, min_factor=min_factor, mode="epoch")
            try:
                from torch.optim.lr_scheduler import LambdaLR
                return LambdaLR(optimizer, lr_lambda=lr_lambda)
            except Exception as _e:
                try:
                    self._record_exception(_e, stage="lr_scheduler", where="LambdaLR(epoch)", severity="WARN",
                                           extra={"total_epochs": total_epochs, "warmup_ratio": warmup_ratio, "min_factor": min_factor})
                except Exception:
                    pass
                return None
        elif mode == "step":
            total_steps = int(self.cfg.max_steps or 0)
            lr_lambda = make_lr_lambda(total_steps=total_steps, warmup_ratio=warmup_ratio, min_factor=min_factor, mode="step")
            try:
                from torch.optim.lr_scheduler import LambdaLR
                return LambdaLR(optimizer, lr_lambda=lr_lambda)
            except Exception as _e:
                try:
                    self._record_exception(_e, stage="lr_scheduler", where="LambdaLR(step)", severity="WARN",
                                           extra={"total_steps": total_steps, "warmup_ratio": warmup_ratio, "min_factor": min_factor})
                except Exception:
                    pass
                return None
        return None

    def _should_stop(self) -> bool:
        """统一的停止判断：若触发 FATAL 或检测到 stop.flag，则返回 True。"""
        # 若已触发 FATAL，直接停止（不写主日志）
        if getattr(self, "_fatal_triggered", False):
            return True
        if self.manual_stop and self.manual_stop.check():
            self.logger.log_message("INFO", "Manual stop detected (stop.flag). Stopping training.")
            return True
        return False

    # ---- checkpoint ----
    def _save_checkpoint(self, tag: str, is_best: bool = False) -> str:
        """保存一次 checkpoint 并返回路径；当 is_best=True 时同时写出 best 文件。"""
        return self.ckpt.save(
            tag,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            train_state=self.state,
            config=self.cfg,
            is_best=is_best,
            extra={"time": time.time()},
        )

    # ---- AMP 逐层/自动策略 ----
    def _apply_amp_policy(self) -> None:
        """根据 cfg.amp_policy 应用逐层/自动 AMP 策略。
        - type='none': 不做额外处理
        - type='auto': 若 amp_dtype=float16，则针对易损层（BatchNorm/LayerNorm）禁用 autocast（保持 float32）
                       若 amp_dtype=bfloat16，则通常无需禁用（空 blocklist）
        - type='blocklist': 按配置的模块类名列表禁用 autocast
        实现方式：在对应模块的 forward 外包一层 with torch.cuda.amp.autocast(enabled=False)。
        """
        if torch is None or not isinstance(self.model, nn.Module):
            return
        ap = getattr(self.cfg, "amp_policy", None)
        if not isinstance(ap, dict):
            return
        typ = str(ap.get("type", "none")).strip().lower()
        if typ == "none":
            return
        # 选择 blocklist
        blocklist: list[str]
        if typ == "auto":
            dtype = (self.cfg.amp_dtype or "float16").strip().lower()
            if dtype == "float16":
                blocklist = ["BatchNorm1d", "BatchNorm2d", "BatchNorm3d", "LayerNorm"]
            else:
                blocklist = []  # bfloat16 通常不需要禁用
        elif typ == "blocklist":
            bl = ap.get("blocklist") or []
            blocklist = [str(x) for x in bl]
        else:
            blocklist = []
        if not blocklist:
            return
        # 包装 forward
        for m in self.model.modules():
            try:
                cls_name = m.__class__.__name__
                if cls_name in blocklist and not getattr(m, "_amp_wrapped", False):
                    orig_fwd = m.forward

                    def _wrapped_forward(*args: Any, **kwargs: Any):
                        from torch.cuda.amp import autocast as _autocast  # type: ignore
                        with _autocast(enabled=False):
                            # 将输入张量转为 float32，避免半精度与权重 dtype 不一致导致错误
                            def _to_fp32(x: Any) -> Any:
                                try:
                                    import torch as _t
                                    if isinstance(x, _t.Tensor):
                                        return x.float()
                                except Exception:
                                    pass
                                return x
                            new_args = tuple(_to_fp32(a) for a in args)
                            new_kwargs = {k: _to_fp32(v) for k, v in kwargs.items()}
                            return orig_fwd(*new_args, **new_kwargs)

                    m.forward = _wrapped_forward  # type: ignore
                    setattr(m, "_amp_wrapped", True)
            except Exception as _e:
                # 包装失败不影响主流程，但记录到异常日志以便统一排查
                try:
                    self._record_exception(_e, stage="amp_policy", where="_apply_amp_policy", severity="WARN")
                except Exception:
                    pass

    # ---- Debug 安全网：初始化与检查 ----
    def _init_debug_logger(self) -> None:
        """初始化独立的 debug 日志器（安全网），用于记录非致命异常与数值异常提示。"""
        if self.debug_logger is not None:
            return
        # 尽量复用训练日志的 root/task
        root_dir = self.cfg.log_save_dir or "./demo_logs"
        task_name = "debug"
        try:
            base_dir = self.logger.get_log_path()
            task_dir = os.path.dirname(base_dir)
            root_dir = os.path.dirname(task_dir)
            task_name = os.path.basename(task_dir)
        except Exception:
            pass
        debug_dir = os.path.join(root_dir, task_name, "debug")
        resume_flag = os.path.exists(debug_dir)
        self.debug_logger = LoggerAdapter.create(
            logger_name="debug",
            log_freq=max(1, int(self.cfg.log_interval)),
            log_root_dir=root_dir,
            task_name=task_name,
            max_file_mb=5,
            resume=resume_flag,
            allow_resume_if_done=True,
        )

    def _setup_debug_forward_hooks(self) -> None:
        """在严格模式下注册 forward hooks，按频率检查输出张量是否存在非有限值。"""
        if torch is None or not isinstance(self.model, nn.Module):
            return
        # 注册轻量检测的严格钩子：仅在到达步频时执行检查
        def _has_nonfinite_tensor(t: Any) -> bool:
            try:
                import torch as _t
                if isinstance(t, _t.Tensor):
                    return not _t.isfinite(t).all().item()
            except Exception:
                pass
            return False

        def _hook(module: Any, inputs: Any, output: Any):
            try:
                if not self._debug_enabled or self._debug_level != "strict":
                    return
                step = self.state.global_step + 1  # 当前 forward 属于下一个 step
                if self._debug_check_freq > 1 and (step % int(self._debug_check_freq)) != 0:
                    return
                hit = False
                shapes = []
                # 检查输出
                outs = output
                if isinstance(outs, (list, tuple)):
                    for o in outs:
                        if hasattr(o, "shape"):
                            try:
                                shapes.append(tuple(o.shape))
                            except Exception:
                                pass
                        if _has_nonfinite_tensor(o):
                            hit = True
                else:
                    if hasattr(outs, "shape"):
                        try:
                            shapes.append(tuple(outs.shape))
                        except Exception:
                            pass
                    if _has_nonfinite_tensor(outs):
                        hit = True
                if hit:
                    try:
                        cls_name = getattr(module, "__class__", type(module)).__name__
                        msg = f"[strict] forward 非有限值: module={cls_name}, shapes={shapes}, step={step}"
                        self._debug_log(msg)
                    except Exception:
                        pass
            except Exception:
                pass

        try:
            for m in self.model.modules():
                h = m.register_forward_hook(_hook)  # type: ignore
                self._debug_hook_handles.append(h)
        except Exception:
            pass

    # ---- 异常记录器（统一异常记录） ----
    def _init_error_logger(self) -> None:
        """初始化统一异常记录器，用于写入 ERROR/WARN/FATAL 等异常事件。"""
        if self.error_logger is not None:
            return
        # 尽量复用训练日志的 root/task
        root_dir = self.cfg.log_save_dir or "./demo_logs"
        task_name = "error"
        try:
            base_dir = self.logger.get_log_path()
            task_dir = os.path.dirname(base_dir)
            root_dir = os.path.dirname(task_dir)
            task_name = os.path.basename(task_dir)
        except Exception:
            pass
        error_dir = os.path.join(root_dir, task_name, "error")
        resume_flag = os.path.exists(error_dir)
        self.error_logger = LoggerAdapter.create(
            logger_name="error",
            log_freq=max(1, int(self.cfg.log_interval)),
            log_root_dir=root_dir,
            task_name=task_name,
            max_file_mb=5,
            resume=resume_flag,
            allow_resume_if_done=True,
        )

    def _record_exception(self, exc: Exception, *, stage: str, where: str | None = None,
                          severity: str = "ERROR", extra: dict[str, Any] | None = None) -> None:
        """写入统一异常记录，不影响训练流程。"""
        try:
            import traceback as _tb
            tb_txt = "".join(_tb.format_exception(type(exc), exc, exc.__traceback__))
        except Exception:
            tb_txt = None
        try:
            self._init_error_logger()
            if self.error_logger is not None:
                self.error_logger.log_exception(
                    stage=stage,
                    where=where,
                    exc_type=getattr(exc, "__class__", type(exc)).__name__,
                    exc_message=str(exc),
                    traceback_text=tb_txt,
                    severity=severity,
                    step=self.state.global_step,
                    epoch=self.state.current_epoch,
                    extra=extra,
                )
            # FATAL 语义：联动停止动作（不动主日志，仅设置内部标志）
            try:
                if str(severity).strip().upper() == "FATAL":
                    self._fatal_triggered = True
            except Exception:
                pass
        except Exception:
            pass

    def _debug_log(self, message: str) -> None:
        """写入一条 debug 消息到独立 debug 日志。"""
        try:
            if self.debug_logger is not None:
                self.debug_logger.log_message("DEBUG", message)
        except Exception:
            pass

    def _debug_should_check(self, step: int | None = None) -> bool:
        """判断当前步是否达到检查频率，用于控制 debug 检查成本。"""
        if not self._debug_enabled:
            return False
        s = step if step is not None else (self.state.global_step + 1)
        try:
            return (int(self._debug_check_freq) <= 1) or (s % int(self._debug_check_freq) == 0)
        except Exception:
            return False

    def _debug_check_forward_loss(self, loss: Any) -> None:
        """在达到频率时检查前向损失是否为有限值，并记录上下文（如当前 LR）。"""
        if not self._debug_should_check():
            return
        try:
            if torch is not None:
                finite = torch.isfinite(loss).all().item()
                if not finite:
                    # 记录当前 LR 与基本上下文
                    lr = None
                    try:
                        if hasattr(self.optimizer, "param_groups") and self.optimizer.param_groups:
                            lr = float(self.optimizer.param_groups[0].get("lr", None))
                    except Exception:
                        lr = None
                    self._debug_log(f"[forward] loss 非有限值: step={self.state.global_step+1}, lr={lr}")
            else:
                # 退化检查
                v = float(loss)
                if not math.isfinite(v):
                    self._debug_log(f"[forward] loss 非有限值: step={self.state.global_step+1}")
        except Exception:
            pass

    def _debug_check_gradients(self) -> None:
        """在达到频率时检查梯度是否存在非有限值，并记录最大梯度范数。"""
        if not self._debug_should_check(step=self.state.global_step + 1):
            return
        if torch is None or not hasattr(self.model, "parameters"):
            return
        try:
            total = 0
            nonfinite = 0
            max_norm = None
            for p in self.model.parameters():
                if p.grad is None:
                    continue
                total += 1
                g = p.grad
                if not torch.isfinite(g).all().item():
                    nonfinite += 1
                try:
                    nrm = float(torch.norm(g.detach(), p=2).cpu().item())
                    if (max_norm is None) or (nrm > max_norm):
                        max_norm = nrm
                except Exception:
                    pass
            if nonfinite > 0:
                self._debug_log(
                    f"[backward] 梯度存在非有限值: step={self.state.global_step+1}, nonfinite={nonfinite}/{total}, max_grad_norm={max_norm}"
                )
            elif self._debug_level in ("standard", "strict"):
                # 标准/严格模式下也记录一次摘要（低频）
                self._debug_log(
                    f"[backward] 梯度检查: step={self.state.global_step+1}, nonfinite={nonfinite}/{total}, max_grad_norm={max_norm}"
                )
        except Exception:
            pass

    def _debug_check_parameters(self) -> None:
        """在标准/严格模式下，按频率检查参数是否存在非有限值（轻量模式跳过）。"""
        if not self._debug_should_check(step=self.state.global_step + 1):
            return
        if torch is None or not hasattr(self.model, "parameters"):
            return
        if self._debug_level == "light":
            return  # 轻量模式不检查参数，避免额外开销
        try:
            total = 0
            nonfinite = 0
            for p in self.model.parameters():
                total += 1
                if not torch.isfinite(p).all().item():
                    nonfinite += 1
            if nonfinite > 0:
                self._debug_log(f"[param] 参数存在非有限值: step={self.state.global_step+1}, nonfinite={nonfinite}/{total}")
        except Exception:
            pass