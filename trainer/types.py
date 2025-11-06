"""
训练配置与状态类型定义模块
---------------------------
定义训练的配置（TrainConfig）与状态（TrainState），以及若干规范化工具函数：
- 统一配置的序列化/反序列化；
- 合法性校验与规范化；
- 状态的序列化与一致性处理。
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any, Callable
import os


def _norm_path(p: str | None) -> str | None:
    """规范化文件路径；异常时回退原值。
    - p: 原始路径字符串或 None
    返回: 规范化后的路径或 None
    """
    if p is None:
        return None
    try:
        return os.path.normpath(p)
    except Exception:
        return p


def _canon_device(dev: str | None) -> str | None:
    """规范化设备字符串：将 'cuda' 归一为 'cuda:0'，其余保持小写去空格。"""
    if dev is None:
        return None
    s = str(dev).strip().lower()
    if s == "cuda":
        return "cuda:0"
    return s


def _canon_amp_dtype(dtype: str | None) -> str | None:
    """规范化 AMP 精度枚举，支持别名：fp16/half -> float16，bf16 -> bfloat16。"""
    if dtype is None:
        return None
    s = str(dtype).strip().lower()
    aliases = {
        "fp16": "float16",
        "half": "float16",
        "bf16": "bfloat16",
    }
    return aliases.get(s, s)


def _canon_early_stopping(es: dict[str, Any] | None) -> dict[str, Any] | None:
    """规范化早停配置，并填充默认值：
    - 单指标：metric 默认 "val_loss"
    - 模式：mode 默认 "min"，允许 "min" / "max"
    - 耐心与阈值：patience 默认 0，min_delta 默认 0.0
    """
    if es is None:
        return None
    out: dict[str, Any] = {}
    for k, v in es.items():
        out[k] = v
    # metric
    metric = out.get("metric")
    if not isinstance(metric, str) or not metric.strip():
        out["metric"] = "val_loss"
    else:
        out["metric"] = metric.strip()
    # mode
    mode = out.get("mode")
    if isinstance(mode, str):
        mode = mode.strip().lower()
    if mode not in ("min", "max"):
        mode = "min"
    out["mode"] = mode
    # patience & min_delta
    try:
        out["patience"] = int(out.get("patience", 0))
    except Exception:
        out["patience"] = 0
    try:
        out["min_delta"] = float(out.get("min_delta", 0.0))
    except Exception:
        out["min_delta"] = 0.0
    return out


def _canon_amp_policy(p: dict[str, Any] | None) -> dict[str, Any] | None:
    """规范化 AMP 策略配置。
    字段：
      - type: 'none' | 'auto' | 'blocklist'
      - blocklist: List[str]，当 type='blocklist' 时有效；按模块类名匹配，如 'BatchNorm2d', 'LayerNorm'
    """
    if p is None:
        return None
    out: dict[str, Any] = {}
    for k, v in p.items():
        out[k] = v
    typ = str(out.get("type", "none")).strip().lower()
    if typ not in ("none", "auto", "blocklist"):
        typ = "none"
    out["type"] = typ
    bl = out.get("blocklist")
    if typ == "blocklist":
        if isinstance(bl, (list, tuple)):
            out["blocklist"] = [str(x) for x in bl]
        else:
            out["blocklist"] = []
    else:
        out["blocklist"] = []
    return out


def _canon_debug_monitor(dm: dict[str, Any] | None) -> dict[str, Any] | None:
    """规范化调试/异常监控配置。
    字段：
      - enabled: bool，是否启用
      - level: 'light' | 'standard' | 'strict'，监控强度分级
      - check_freq: int，执行检查的步频（step 间隔）
    """
    if dm is None:
        return None
    out: dict[str, Any] = {}
    for k, v in dm.items():
        out[k] = v
    # enabled
    out["enabled"] = bool(out.get("enabled", False))
    # level
    lvl = str(out.get("level", "light")).strip().lower()
    if lvl not in ("light", "standard", "strict"):
        lvl = "light"
    out["level"] = lvl
    # check_freq
    try:
        cf = int(out.get("check_freq", 50))
        if cf <= 0:
            cf = 50
    except Exception:
        cf = 50
    out["check_freq"] = cf
    return out


@dataclass
class TrainConfig:
    """训练配置数据类，涵盖设备、AMP、优化器与梯度策略、日志、评估/保存、早停与调试监控等。

    可通过 to_yaml_dict()/from_yaml_dict() 在 YAML 间进行序列化/反序列化，_canonicalize_inplace() 负责规范化字段。
    调用 validate() 进行约束校验。
    """
    # 训练时长与设备
    max_epochs: int | None = None
    max_steps: int | None = None
    device: str | None = None
    use_amp: bool = False
    amp_dtype: str | None = None  # 存储为字符串枚举："float16" / "bfloat16"
    amp_policy: dict[str, Any] | None = None  # 例如 {"type": "auto"} 或 {"type": "blocklist", "blocklist": ["BatchNorm2d", "LayerNorm"]}

    # 优化与梯度
    grad_accum_steps: int = 1
    clip_grad_norm: float | None = None
    clip_grad_value: float | None = None
    clip_grad_norm_type: float | None = None  # 例如 2.0 或 inf（在规范化阶段支持字符串 "inf" 映射为 float('inf')）
    detect_anomaly: bool = False

    # 日志
    log_interval: int = 100
    log_save_dir: str | None = None
    console_logger: Callable[[str], None] | None = field(default=None, repr=False, compare=False)

    # 评估与保存
    eval_interval: int | None = None  # step 模式
    checkpoint_dir: str | None = None
    checkpoint_interval_steps: int | None = None
    checkpoint_interval_epochs: int | None = None
    final_save_fn: Callable[..., Any] | None = field(default=None, repr=False, compare=False)

    # 学习率调度（统一入口）
    lr_scheduler: dict[str, Any] | None = None  # 例如 {"type": "lambda", "warmup_ratio": 0.1, "min_factor": 0.01, "mode": "auto"}

    # 早停与手动早停
    early_stopping: dict[str, Any] | None = None
    enable_manual_stop: bool = True

    # 异常监控（安全网，独立 debug 日志，不打断训练）
    debug_monitor: dict[str, Any] | None = None

    # 配置文件交互
    interactive_config: dict[str, Any] = field(default_factory=lambda: {
        "enabled": True,
        "config_file_dir": ".",
        "config_file_name": "train_config.yaml",
    })

    def validate(self) -> None:
        """校验配置合法性，非法时抛出 ValueError 并包含所有错误项。"""
        errs = []
        # 互斥约束
        if (self.max_epochs is None) == (self.max_steps is None):
            errs.append("max_epochs 与 max_steps 必须二选一（一个为正整数，另一个为 None）")
        if self.max_epochs is not None and self.max_epochs <= 0:
            errs.append("max_epochs 必须为正整数")
        if self.max_steps is not None and self.max_steps <= 0:
            errs.append("max_steps 必须为正整数")
        if self.grad_accum_steps <= 0:
            errs.append("grad_accum_steps 必须为正整数")
        if self.clip_grad_norm is not None and self.clip_grad_norm <= 0:
            errs.append("clip_grad_norm 必须为正数，或设为 None 关闭")
        if self.clip_grad_value is not None and self.clip_grad_value <= 0:
            errs.append("clip_grad_value 必须为正数，或设为 None 关闭")
        if self.clip_grad_norm_type is not None and float(self.clip_grad_norm_type) <= 0:
            errs.append("clip_grad_norm_type 必须为正数，或设为 None 使用默认 2.0")
        if self.log_interval <= 0:
            errs.append("log_interval 必须为正整数")
        # 路径建议（非强制）
        # 早停校验
        if self.early_stopping is not None:
            es = self.early_stopping
            if not isinstance(es, dict):
                errs.append("early_stopping 必须为字典")
            else:
                metric = es.get("metric")
                mode = es.get("mode")
                patience = es.get("patience")
                min_delta = es.get("min_delta")
                if not metric or not isinstance(metric, str):
                    errs.append("early_stopping.metric 必须为非空字符串")
                if mode not in ("min", "max"):
                    errs.append("early_stopping.mode 必须为 'min' 或 'max'")
                if patience is None or int(patience) < 0:
                    errs.append("early_stopping.patience 必须为 >= 0 的整数")
                if min_delta is None or float(min_delta) < 0:
                    errs.append("early_stopping.min_delta 必须为 >= 0 的浮点数")
        # AMP 策略校验（可选）
        if self.use_amp and self.amp_policy is not None:
            ap = self.amp_policy
            if not isinstance(ap, dict):
                errs.append("amp_policy 必须为字典，或设为 None")
            else:
                typ = str(ap.get("type", "none")).strip().lower()
                if typ not in ("none", "auto", "blocklist"):
                    errs.append("amp_policy.type 仅支持 'none' | 'auto' | 'blocklist'")
                if typ == "blocklist":
                    bl = ap.get("blocklist")
                    if bl is not None and not isinstance(bl, (list, tuple)):
                        errs.append("amp_policy.blocklist 必须为字符串列表")
        # debug_monitor 校验（可选）
        if self.debug_monitor is not None:
            dm = self.debug_monitor
            if not isinstance(dm, dict):
                errs.append("debug_monitor 必须为字典，或设为 None")
            else:
                lvl = str(dm.get("level", "light")).strip().lower()
                if lvl not in ("light", "standard", "strict"):
                    errs.append("debug_monitor.level 仅支持 'light' | 'standard' | 'strict'")
                try:
                    cf = int(dm.get("check_freq", 50))
                    if cf <= 0:
                        errs.append("debug_monitor.check_freq 必须为正整数")
                except Exception:
                    errs.append("debug_monitor.check_freq 必须为正整数")
        if errs:
            raise ValueError("配置校验失败：\n- " + "\n- ".join(errs))

    def to_yaml_dict(self) -> dict[str, Any]:
        """序列化为 YAML 友好的字典（包含训练所需的全部可配置字段）。"""
        d = {
            "max_epochs": self.max_epochs,
            "max_steps": self.max_steps,
            "device": self.device,
            "use_amp": bool(self.use_amp),
            "amp_dtype": self.amp_dtype,
            "grad_accum_steps": self.grad_accum_steps,
            "clip_grad_norm": self.clip_grad_norm,
            "detect_anomaly": bool(self.detect_anomaly),
            "log_interval": self.log_interval,
            "log_save_dir": self.log_save_dir,
            "eval_interval": self.eval_interval,
            "checkpoint_dir": self.checkpoint_dir,
            "checkpoint_interval_steps": self.checkpoint_interval_steps,
            "checkpoint_interval_epochs": self.checkpoint_interval_epochs,
            "early_stopping": self.early_stopping,
            "lr_scheduler": self.lr_scheduler,
            "amp_policy": self.amp_policy,
            "clip_grad_value": self.clip_grad_value,
            "clip_grad_norm_type": self.clip_grad_norm_type,
            "enable_manual_stop": bool(self.enable_manual_stop),
            "debug_monitor": self.debug_monitor,
            "interactive_config": {
                "enabled": bool(self.interactive_config.get("enabled", True)),
                "config_file_dir": self.interactive_config.get("config_file_dir", "."),
                "config_file_name": self.interactive_config.get("config_file_name", "train_config.yaml"),
            },
        }
        return d

    @staticmethod
    def from_yaml_dict(d: dict[str, Any]) -> TrainConfig:
        """从 YAML 字典反序列化为 TrainConfig，并进行规范化与校验。"""
        cfg = TrainConfig()
        # 简单合并（提供默认）
        for k in cfg.to_yaml_dict().keys():
            if k in d:
                setattr(cfg, k if k != "interactive_config" else k, d[k])
        # 特殊处理 interactive_config
        if "interactive_config" in d and isinstance(d["interactive_config"], dict):
            cfg.interactive_config.update(d["interactive_config"])  # 合并默认
        # 规范化
        cfg._canonicalize_inplace()
        # 校验
        cfg.validate()
        return cfg

    def _canonicalize_inplace(self) -> None:
        """就地规范化配置字段：路径、枚举、数值类型转换与别名展开。"""
        self.device = _canon_device(self.device)
        self.amp_dtype = _canon_amp_dtype(self.amp_dtype)
        self.log_save_dir = _norm_path(self.log_save_dir)
        self.checkpoint_dir = _norm_path(self.checkpoint_dir)
        # interactive_config 也规范化路径
        if isinstance(self.interactive_config, dict):
            if "config_file_dir" in self.interactive_config:
                self.interactive_config["config_file_dir"] = _norm_path(self.interactive_config.get("config_file_dir"))

        # 类型归一
        if self.max_epochs is not None:
            self.max_epochs = int(self.max_epochs)
        if self.max_steps is not None:
            self.max_steps = int(self.max_steps)
        self.grad_accum_steps = int(self.grad_accum_steps)
        if self.clip_grad_norm is not None:
            self.clip_grad_norm = float(self.clip_grad_norm)
        if self.clip_grad_value is not None:
            self.clip_grad_value = float(self.clip_grad_value)
        if self.clip_grad_norm_type is not None:
            # 支持 'inf' 字符串映射
            if isinstance(self.clip_grad_norm_type, str) and self.clip_grad_norm_type.strip().lower() == "inf":
                self.clip_grad_norm_type = float("inf")
            else:
                self.clip_grad_norm_type = float(self.clip_grad_norm_type)
        self.log_interval = int(self.log_interval)
        if self.eval_interval is not None:
            self.eval_interval = int(self.eval_interval)
        if self.checkpoint_interval_steps is not None:
            self.checkpoint_interval_steps = int(self.checkpoint_interval_steps)
        if self.checkpoint_interval_epochs is not None:
            self.checkpoint_interval_epochs = int(self.checkpoint_interval_epochs)
        self.early_stopping = _canon_early_stopping(self.early_stopping)
        self.amp_policy = _canon_amp_policy(self.amp_policy)
        self.debug_monitor = _canon_debug_monitor(self.debug_monitor)
        # lr_scheduler 简单保留原样（在 Trainer 内部进行细化处理），但确保为 dict 或 None
        if self.lr_scheduler is not None and not isinstance(self.lr_scheduler, dict):
            # 容错：若传入非 dict，直接置为 None
            self.lr_scheduler = None

    def to_canonical_dict(self) -> dict[str, Any]:
        """用于比较一致性的规范化字典（仅包含 YAML 字段）。"""
        # 确保最新规范化
        self._canonicalize_inplace()
        d = self.to_yaml_dict()
        # 补齐 None 缺省等价处理
        if d.get("max_epochs") is None and d.get("max_steps") is None:
            # 不合法但交由 validate 捕获；这里不主动修复
            pass
        return d


@dataclass
class TrainState:
    """训练状态数据类，记录当前模式、轮/步进、梯度累计、最优指标、EMA 等运行信息。"""
    mode: str = "epoch"  # 或 "step"
    current_epoch: int = 0
    global_step: int = 0
    step_in_epoch: int = 0
    accum_idx: int = 0
    best_metric: float | None = None
    no_improve_count: int = 0
    ema_loss: float | None = None
    last_eval_tag: str | None = None
    device: str | None = None
    runtime_info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """序列化为原生字典，便于保存到 checkpoint。"""
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> TrainState:
        """从字典反序列化为 TrainState，并进行基础类型归一化。"""
        ts = TrainState()
        for k in ts.to_dict().keys():
            if k in d:
                setattr(ts, k, d[k])
        # 归一化基本类型
        ts.current_epoch = int(ts.current_epoch)
        ts.global_step = int(ts.global_step)
        ts.step_in_epoch = int(ts.step_in_epoch)
        ts.accum_idx = int(ts.accum_idx)
        ts.device = _canon_device(ts.device)
        return ts