# 新版 Trainer（trainer/）使用说明与架构总览

本说明文档面向 f:\\zeqi_trainkit\\trainer 下的新训练器实现，旨在帮助你快速理解其设计、配置项、运行流程、异常与日志体系，以及如何扩展与集成到你的项目。

建议先浏览以下演示脚本：
- demo_trainer_usage.py：端到端运行 Trainer 的示例（step 模式）
- demo_tiny_trainer.py：不使用 Trainer 的最小训练循环示例
- demo_error_logging_usage.py：统一异常日志演示（包含注入错误）

如需了解统一异常日志的字段约定与 FATAL 联动停止语义，请参考 docs/error_logging.md。


## 1. 设计目标与整体架构

新版 Trainer 的目标：
- 统一的训练流程控制，支持 step/epoch 两种模式（两者二选一）。
- 可配置的日志与异常记录体系，含 JSONL 结构化日志、文件滚动与恢复（resume）。
- 统一异常记录（error 日志）与 FATAL 联动停止；主训练日志不受影响。
- 支持早停与手动早停（stop.flag），提供可靠的安全网。
- 可插拔回调（Callback）机制，便于扩展训练事件处理。
- 便捷的 Checkpoint 管理与恢复。

核心组件：
- TrainConfig：训练配置数据类；包含设备、时长、日志频率、早停与调试监控等。
- Trainer：训练流程控制与调度，包含学习率调度、异常记录、回调触发等。
- LoggerAdapter：统一日志适配器，封装 zeqi_train_logger，提供 train 与 error 两类日志。
- CheckpointManager：检查点保存/加载/导出权重。
- ManualStopper：基于文件标志 stop.flag 的手动早停工具。
- Callback：回调基类，定义训练各阶段的事件钩子。


## 2. 快速开始（step 模式示例）

以下代码与 demo_trainer_usage.py 一致，演示最小端到端流程：

```python
from trainer import TrainConfig, confirm_or_write_config, LoggerAdapter, CheckpointManager, Trainer

# 1) 配置（非交互）
cfg = TrainConfig(
    max_steps=60,            # 使用 step 模式（与 max_epochs 互斥）
    device="cuda" if torch.cuda.is_available() else "cpu",
    log_interval=10,
    log_save_dir="./demo_logs",
    checkpoint_dir="./demo_ckpt_trainer",
    eval_interval=20,        # step 模式下的验证频率（单位：step）
    early_stopping={"metric": "val_loss", "mode": "min", "patience": 3, "min_delta": 1e-4},
    interactive_config={"enabled": False, "config_file_dir": ".", "config_file_name": "train_config.yaml"},
)
cfg = confirm_or_write_config(cfg, interactive=False, prefer_existing=False)

# 2) 数据与模型
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
model = ...
loss_fn = ...
optimizer = ...

# 3) 日志与 checkpoint
logger = LoggerAdapter.create(
    logger_name="train",
    log_freq=cfg.log_interval,
    log_root_dir=cfg.log_save_dir or "./demo_logs",
    task_name="trainer_demo",
    max_file_mb=5,
    resume=True,
    allow_resume_if_done=True,
)
ckpt = CheckpointManager(dir_path=cfg.checkpoint_dir or "./demo_ckpt_trainer", prefix="trainer_demo")

# 4) 运行 Trainer
trainer = Trainer(cfg, model, optimizer, loss_fn, logger, ckpt, callbacks=[])
trainer.run(train_loader, val_loader)
```

说明：
- 使用 max_steps 即进入 step 模式（与 max_epochs 二选一）。
- LoggerAdapter 封装 zeqi_train_logger，会在 {log_root_dir}/{task_name}/train 下写 JSONL 日志；异常日志位于 {log_root_dir}/{task_name}/error。
- CheckpointManager 在 {checkpoint_dir} 下保存检查点；可使用 load/load_best/export_weights 等方法进行恢复与导出。


## 3. TrainConfig 配置项详解

训练时长与设备：
- max_epochs: int | None（与 max_steps 互斥）；设为正整数时进入 epoch 模式。
- max_steps: int | None（与 max_epochs 互斥）；设为正整数时进入 step 模式。
- device: str | None；如 "cpu"、"cuda"、"cuda:0"。内部会规范为 torch.device 使用。
- use_amp: bool；是否启用 AMP。
- amp_dtype: "float16" | "bfloat16" | None；AMP 的精度类型。
- amp_policy: dict | None；AMP 策略，支持 {"type": "none" | "auto" | "blocklist", "blocklist": ["BatchNorm2d", ...]}。

优化与梯度：
- grad_accum_steps: int；梯度累积步数，默认 1。
- clip_grad_norm: float | None；按范数裁剪梯度。
- clip_grad_value: float | None；按数值裁剪梯度。
- clip_grad_norm_type: float | None；裁剪范数类型（例如 2.0 或 "inf"）。
- detect_anomaly: bool；是否开启 autograd 异常检测（性能开销较大）。

日志：
- log_interval: int；训练指标的记录/打印步频。
- log_save_dir: str | None；日志根目录，配合 LoggerAdapter 的 task_name 构成最终路径。
- console_logger: Callable[[str], None] | None；可注入自定义控制台打印函数。

评估与保存：
- eval_interval: int | None；step 模式下的验证频率（单位：step）。
- checkpoint_dir: str | None；检查点保存目录。
- checkpoint_interval_steps: int | None；按 step 周期保存。
- checkpoint_interval_epochs: int | None；按 epoch 周期保存。
- final_save_fn: Callable | None；训练结束时的自定义最终保存函数（可选）。

学习率调度（统一入口）：
- lr_scheduler: dict | None；例如 {"type": "lambda", "warmup_ratio": 0.1, "min_factor": 0.01, "mode": "auto"}
  - type: 目前支持 "lambda"
  - warmup_ratio: 预热阶段比例（0-1）。
  - min_factor: 学习率最小因子，避免衰减到 0。
  - mode: "epoch" | "step" | "auto"；决定在何处调用 scheduler.step()。

早停与手动早停：
- early_stopping: dict | None；如 {"metric": "val_loss", "mode": "min", "patience": 3, "min_delta": 1e-4}
- enable_manual_stop: bool；是否启用手动早停（stop.flag）。

异常监控（安全网）：
- debug_monitor: dict | None；如 {"enabled": true, "level": "light" | "standard" | "strict", "check_freq": 50}
  - 开启后会记录独立的 debug 日志（不打断训练）。

配置文件交互：
- interactive_config: dict；默认 {"enabled": True, "config_file_dir": ".", "config_file_name": "train_config.yaml"}
  - 配合 confirm_or_write_config 使用；可选择非交互模式避免 CLI 阻塞。


## 4. 日志体系与路径布局

- 训练主日志（train）：
  - 路径：{log_root_dir}/{task_name}/train
  - 类型：JSONL；包含 log_metrics（训练/验证指标）、log_message（INFO/WARN/ERROR）、metadata。
  - 文件滚动：支持按大小（KB/MB）滚动，滚动时会写入 type=rollover 的记录。
  - 结束标记：mark_finished() 会写入 done.flag；resume=True 时允许清除并继续追加（写入 type=resume 记录）。

- 统一异常日志（error）：
  - 路径：{log_root_dir}/{task_name}/error
  - 类型：JSONL；使用 LoggerAdapter.log_exception 写入，字段说明详见 docs/error_logging.md。
  - FATAL 联动停止：当 severity=FATAL 时，Trainer 内部会置位 _fatal_triggered，并通过 _should_stop() 在下一个安全点停止训练（主日志保持独立）。

- 获取路径：logger.get_log_path()


## 5. 异常记录与停止语义（FATAL / 手动早停）

- 统一异常记录入口：Trainer._record_exception(exc, stage, where, severity)
  - stage：如 "train"、"validation"、"lr_scheduler" 等。
  - where：具体位置或函数名。
  - severity："INFO" | "WARN" | "ERROR" | "FATAL"。

- FATAL：
  - 当 severity=FATAL，被记录到 error 日志，同时置位内部 _fatal_triggered 标志；
  - _should_stop() 会检测该标志并尽快停止训练（在 step/epoch 的安全点）。
  - 设计原则：不修改/污染主日志；异常记录与停止联动仅通过 error 日志与内部标志实现。

- 手动早停：
  - 通过 ManualStopper(checkpoint_dir) 在每个 step/epoch 安全点检查 {checkpoint_dir}/stop.flag。
  - 创建 stop.flag 文件即可触发停止；可使用 ManualStopper.reset() 删除该标志。


## 6. 学习率调度（lr_scheduler）

- 目前支持 "lambda" 调度器（torch.optim.lr_scheduler.LambdaLR）。
- 配置示例：
  - {"type": "lambda", "warmup_ratio": 0.1, "min_factor": 0.01, "mode": "epoch"}
- 失败场景：
  - 若构造/step 调度器失败，Trainer 会记录 WARN 级统一异常（stage="lr_scheduler"），并继续训练（不抛出二次异常）。
- 调度调用位置：
  - mode="epoch"：在每个 epoch 结束时调用 scheduler.step()。
  - mode="step"：在每个 step 结束时调用 scheduler.step()。
  - mode="auto"：Trainer 会根据训练模式自动选择。


## 7. 训练流程与回调事件

- 模式选择：
  - step 模式：根据 max_steps 循环；支持 eval_interval 做验证与保存。
  - epoch 模式：根据 max_epochs 循环；在每个 epoch 内进行训练与验证。

- 回调事件（trainer/callbacks.py）：可按需覆写以下方法：
  - on_train_start(trainer)
  - on_epoch_start(trainer, epoch)
  - on_step_end(trainer, step, logs)
  - on_validation_end(trainer, tag, metrics)
  - on_save_checkpoint(trainer, tag, path)
  - on_exception(trainer, exc)
  - on_train_end(trainer)

- 回调示例：
```python
from trainer.callbacks import Callback

class PrintLossCallback(Callback):
    def on_step_end(self, trainer, step, logs):
        loss = logs.get("loss")
        if loss is not None:
            print(f"[step {step}] loss={loss:.4f}")
```

将实例添加到 Trainer(..., callbacks=[PrintLossCallback()]) 即可生效。


## 8. Checkpoint 管理与恢复

- 保存：Trainer 在指定的周期或条件下调用 CheckpointManager.save(tag, ...)。
- 加载：
  - ckpt.load(tag) / ckpt.load_best()：在外部控制流程中选择合适的检查点进行恢复。
  - 恢复包括模型、优化器、调度器、AMP scaler、训练状态（TrainState）。
- 导出权重：ckpt.export_weights(model, path)
- 最佳实践：
  - 将 checkpoint_dir 设置在持久化存储下；
  - 与日志路径分离，避免混淆；
  - 使用前缀 prefix 区分不同任务。


## 9. AMP 与梯度策略

- use_amp、amp_dtype：按需开启混合精度，选择 float16 或 bfloat16。
- amp_policy：当 type='blocklist' 时可指定不参与 AMP 的模块类名（如 BatchNorm2d、LayerNorm）。
- 梯度裁剪：clip_grad_norm / clip_grad_value / clip_grad_norm_type。
- detect_anomaly：在调试阶段可开启（strict 监控配合），生产环境谨慎使用。


## 10. Debug 监控（安全网）

- debug_monitor：{enabled, level, check_freq}
  - level: light | standard | strict；强度越高检查越频繁、范围越广。
  - check_freq：以 step 间隔为单位执行检查。
- 行为：记录独立的 debug 日志，不打断训练；与统一异常记录互不影响。


## 11. 最佳实践与常见问题

- 设备选择：优先选择 cfg.device；未指定时自动选择可用的 CUDA，否则使用 CPU。
- 日志滚动：
  - 训练日志（train）与异常日志（error）均支持按大小滚动；当日志很大时建议用 max_file_mb 或 max_file_kb 控制滚动阈值。
- 恢复（resume）：
  - LoggerAdapter.create(..., resume=True, allow_resume_if_done=True) 允许在存在 done.flag 的情况下继续写入，并会记录 type=resume。
- FATAL 异常：
  - 当出现不可恢复错误（模型/数据/环境致命），Trainer 会记录 FATAL 并在下一安全点停止；主日志保持独立。
- LR 调度失败：
  - 构造或 step 调用失败时，会写 WARN 到 error 日志并继续；请检查配置（type、warmup_ratio、min_factor、mode）。
- 手动早停：
  - 在 checkpoint_dir 创建 stop.flag 即可触发停止；训练完成后可使用 ManualStopper.reset() 删除。


## 12. 示例脚本与运行

- demo_trainer_usage.py：
  - 运行：`python demo_trainer_usage.py`
  - 说明：使用 Trainer 跑 step 模式，含早停与验证。

- demo_tiny_trainer.py：
  - 运行：`python demo_tiny_trainer.py`
  - 说明：不经 Trainer 的最小训练循环，演示日志与 checkpoint 基础用法。

- demo_error_logging_usage.py：
  - 运行：`python demo_error_logging_usage.py`
  - 说明：演示统一异常日志的捕获与路径定位；包含手动调用 _init_error_logger 的示例。


## 13. 与旧版训练器（trainer_old）差异

- 新版 trainer 聚焦统一异常记录、安全网、回调机制与配置规范化；
- 旧版 trainer_old 保留历史接口与逻辑，不再推荐使用；迁移时请参考本 README 与 docs/error_logging.md。


## 14. 扩展指南

- 回调：继承 Callback 并覆盖需要的事件方法，加入 Trainer(..., callbacks=[...])。
- 自定义 LR 调度：可在 Trainer 初始化后，手动设置 trainer.scheduler 与 trainer.lr_mode（谨慎，建议遵守现有配置入口）。
- 自定义日志：
  - 使用 LoggerAdapter.create 生成不同 logger_name（如 "train"、"validation"）。
  - 按需调用 log_metrics / log_message / log_exception 写入结构化日志。


## 15. 参考文档

- docs/error_logging.md：统一异常记录字段、路径布局、FATAL 语义与性能安全注意事项。
- trainer/callbacks.py：回调 API 定义。
- trainer/manual_stop.py：stop.flag 手动早停工具。
- trainer/types.py：TrainConfig 与配置规范化。
- trainer/checkpoint.py：检查点管理实现。

如有更多问题或需要定制化示例，请反馈你的场景与约束，我将帮助你补充示例与测试用例。

## 16. 与外部配合时的约定（必须遵守的接口与数据约定）

为保证 Trainer 与外部组件（模型、数据、损失、优化器、调度器、日志系统等）稳定协作，请遵守以下约定：

- 数据加载器（train_loader / val_loader）
  - 必须是可重入的可迭代对象（例如 torch.utils.data.DataLoader），不要传入一次性迭代器或生成器。
    - 原因：step 模式内部通过一个无限迭代器 while True: for b in loader: yield b，若传入“已消耗的迭代器”，后续无法继续产生 batch，将在 next(...) 处触发 StopIteration。
  - 默认 batch 结构约定为二元组 (x, y)，两者均为 torch.Tensor 或支持 .to(device) 的对象。
    - 若 batch 更复杂（如字典、包含 mask/ids），请自定义 Trainer._forward_loss 以适配你的输入。

- 模型（model）
  - 强烈建议为 torch.nn.Module，以便：
    - 自动移动到设备（.to(device)）；
    - 进行梯度裁剪（依赖 model.parameters()）；
    - 正确保存/恢复权重（state_dict / load_state_dict）；
    - 在 AMP 策略中按模块类名进行 forward 包装（blocklist/auto）。
  - 若不是 nn.Module，Checkpoint 可能仅保存空权重或无法恢复；AMP 策略、梯度裁剪与调试监控也会退化或跳过。
  - forward 返回值用于损失计算，建议返回张量 preds（形状依具体任务）。

- 损失函数（loss_fn）
  - 接口约定：loss = loss_fn(preds, y)，返回“标量张量”（scalar tensor）。
    - Trainer 会调用 loss.item() 进行日志记录；若返回的不是标量张量（例如形状为 [B]），item() 将失败。
  - 若需要额外输入（如 mask/weights），请改写 _forward_loss 或在模型 forward 中返回所需数据结构再解包。

- 优化器（optimizer）
  - 需要支持 .step()、.zero_grad(set_to_none=True)、.state_dict()/load_state_dict()。
  - param_groups 会用于记录当前 LR 到 debug 日志；建议保留规范的优化器实现。

- 学习率调度器（scheduler）
  - 可由 cfg.lr_scheduler 自动构建（type='lambda'，依赖 trainer_old.make_lr_lambda），或自行传入具备 .step() 与 state_dict 的调度器。
  - mode='epoch' 或 'step' 控制调用位置；mode='auto' 根据当前训练模式自动选择。

- 验证与早停（val_loader & early_stopping）
  - 默认 _validate 返回 {"val_loss": 平均损失}；若使用 early_stopping.metric ≠ 'val_loss'，请重写 Trainer._validate 以返回对应指标（如 'val_acc'）。
  - 改进计算：mode='min' 时使用 cur < best - min_delta；mode='max' 时使用 cur > best + min_delta；patience 生效后，将写 stop.flag 并在统一停止入口生效。

- 日志与路径
  - LoggerAdapter.write_metadata 会尝试读取 train_loader.__len__；建议实现 __len__ 以提供更准确的元数据（样本总数）。
  - logger.get_log_path 用于推导 debug 与 error 日志目录；确保日志根目录可写且可恢复（resume）。

- AMP 与梯度
  - use_amp=True 时启用 autocast 与 GradScaler；amp_dtype 支持 'float16'/'bfloat16'（其他值将被视为 'float16'）。
  - amp_policy='auto' 默认在 BatchNorm/LayerNorm 上禁用 autocast；'blocklist' 可按模块类名自定义屏蔽列表。
  - 梯度裁剪在 unscale 后执行；clip_grad_norm_type 支持字符串别名 'inf'。

- Debug 监控（debug_monitor）
  - 独立 debug 日志，不打断训练；按 check_freq 检查 forward/grad/param 的有限性。
  - level='light' 跳过参数检查；'strict' 注册 forward hooks，仅在频率命中时检查输出。

- 手动早停（ManualStopper）
  - stop.flag 位于 cfg.checkpoint_dir（默认 ./checkpoints）；删除该文件可恢复训练。

- 回调（callbacks）
  - 当前版本会触发：on_train_start、on_epoch_start、on_validation_end、on_save_checkpoint、on_exception、on_train_end。
  - 注意：未内置触发 on_step_end；如需该事件，请自定义训练循环或扩展 Trainer。

- Checkpoint（CheckpointManager）
  - 保存内容：model/optimizer/scheduler/scaler/train_state/config/extra；is_best=True 时额外写 {prefix}_best.pt。
  - 恢复：仅在 model 为 nn.Module 时自动调用 load_state_dict；非 nn.Module 模型权重不会自动恢复。

- 设备与数据类型
  - device 未设置时自动选择 'cuda'（可用时）或 'cpu'；'cuda' 会规范化为 'cuda:0'。
  - batch 中 x/y 默认为张量，Trainer 会调用 .to(device)；若非张量，请自定义 _forward_loss 进行处理。

- detect_anomaly（预留项）
  - TrainConfig.detect_anomaly 当前 Trainer 未启用 torch.autograd.detect_anomaly；如需使用请在外部自行开启或扩展 Trainer。

- 兼容性与扩展建议
  - 若需多输出/多目标损失、复合指标早停、非标准 batch 结构，请继承 Trainer 并重写 _forward_loss/_validate 等方法，以满足你的任务需求。