import os
import re
import json
import time
import threading
from datetime import datetime
from typing import Optional, Dict, Any

try:
    from PIL import Image
except Exception:
    Image = None

# 尝试提供跨进程文件锁（Linux/Unix 优先），Windows 做最小兼容
def _acquire_file_lock(fd):
    try:
        import fcntl  # type: ignore
        fcntl.flock(fd, fcntl.LOCK_EX)
        return True
    except Exception:
        return False


def _release_file_lock(fd):
    try:
        import fcntl  # type: ignore
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True
    except Exception:
        return False


class zeqi_train_logger:
    """
    单机训练日志记录器（JSONL 流式 + 按大小滚动 + 线程安全 + 恢复训练）。

    主要特性：
      - 两个独立记录器（如 train_logger / val_logger）分别实例化本类；不使用 mode 字段。
      - write_metadata 与 log_metrics 支持 **kwargs（见方法注释）。
      - 按大小滚动文件：通过 max_file_kb 或 max_file_mb 二选一设置上限，达到阈值自动增加递增整数编号。
      - 线程安全：可启用线程锁（默认开启），可选尝试文件锁（跨进程，Unix 有效）。
      - 恢复训练：resume 模式可接管已存在目录，检查 done.flag、修复尾部损坏行、衔接到最后一个 jsonl 文件继续记录。

    目录结构：
      {log_root_dir}/{task_name}/{logger_name}/
        ├── {logger_name}_1.jsonl
        ├── {logger_name}_2.jsonl
        ├── images/
        └── done.flag  # 调用 mark_finished() 时写入；resume 时可删除或保留（见 allow_resume_if_done）

    使用示例：
      # 新训练
      train_logger = zeqi_train_logger(
          logger_name="train_logger",
          log_freq=10,
          log_root_dir="./logs",
          task_name="ocr_task_rafe",
          max_file_mb=50,
      )
      train_logger.write_metadata(dataset_length=1000, total_epochs=100, device="cuda:0", early_stop=True,
                                  note="exp-v3")

      # 恢复训练
      train_logger = zeqi_train_logger(
          logger_name="train_logger",
          log_freq=10,
          log_root_dir="./logs",
          task_name="ocr_task_rafe",
          max_file_mb=50,
          resume=True,
          allow_resume_if_done=False,  # 若 True 且存在 done.flag，将删除后继续
      )
      train_logger.log_message("INFO", "resume ok")
    """

    _SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_\-]+$")

    def __init__(
        self,
        logger_name: str,
        log_freq: int,
        log_root_dir: str,
        task_name: str,
        *,
        max_file_kb: Optional[int] = None,
        max_file_mb: Optional[int] = None,
        # 线程/进程安全
        thread_safe: bool = True,
        use_file_lock: bool = False,
        # 恢复训练
        resume: bool = False,
        allow_resume_if_done: bool = False,
        truncate_on_corruption: bool = True,
    ) -> None:
        # ---- 参数校验 ----
        if not self._SAFE_NAME_RE.match(logger_name):
            raise ValueError(f"logger_name 非法：{logger_name}（仅允许字母/数字/下划线/连字符）")
        if not self._SAFE_NAME_RE.match(task_name):
            raise ValueError(f"task_name 非法：{task_name}（仅允许字母/数字/下划线/连字符）")
        if log_freq is None or log_freq <= 0:
            raise ValueError("log_freq 必须为正整数")

        # 大小上限：KB 与 MB 有且只能有一个
        if (max_file_kb is None) == (max_file_mb is None):
            raise ValueError("必须且只能传递一个大小上限参数：max_file_kb 或 max_file_mb")
        if max_file_kb is not None and max_file_kb <= 0:
            raise ValueError("max_file_kb 必须为正整数")
        if max_file_mb is not None and max_file_mb <= 0:
            raise ValueError("max_file_mb 必须为正整数")

        # ---- 保存属性 ----
        self.logger_name = logger_name
        self.log_freq = int(log_freq)
        self.log_root_dir = os.path.abspath(log_root_dir)
        self.task_name = task_name
        self.base_dir = os.path.join(self.log_root_dir, self.task_name, self.logger_name)

        # 文件大小阈值（字节）
        self.max_bytes = (int(max_file_kb) * 1024) if max_file_kb is not None else (int(max_file_mb) * 1024 * 1024)

        # 锁设置
        self._tlock = threading.RLock() if thread_safe else None
        self._use_file_lock = bool(use_file_lock)
        self._lockfile_fd = None  # type: ignore

        # ---- 目录与恢复逻辑 ----
        os.makedirs(self.log_root_dir, exist_ok=True)
        task_dir = os.path.join(self.log_root_dir, self.task_name)
        os.makedirs(task_dir, exist_ok=True)

        if resume:
            if not os.path.exists(self.base_dir):
                raise FileNotFoundError(f"resume=True 但日志目录不存在：{self.base_dir}")
            # 处理 done.flag
            flag_path = os.path.join(self.base_dir, "done.flag")
            if os.path.exists(flag_path):
                if allow_resume_if_done:
                    # 删除 done 标志，继续写
                    try:
                        os.remove(flag_path)
                    except Exception:
                        pass
                else:
                    raise RuntimeError("检测到 done.flag，若要继续请设置 allow_resume_if_done=True 或清理后重试。")

            # 接管已有文件：找到最大编号
            self.file_index = self._discover_last_index()
            if self.file_index == 0:
                # 目录存在但没有日志文件，重置从 1 开始
                self.file_index = 1
            self.current_log_file = self._index_to_file(self.file_index)

            # 若最后文件损坏尾行，修复（截断到最后一个合法 JSONL 行）
            if truncate_on_corruption and os.path.exists(self.current_log_file):
                self._truncate_to_last_valid_jsonl(self.current_log_file)

            # 若最后文件已达上限，则滚动到下一个
            if os.path.exists(self.current_log_file) and (os.path.getsize(self.current_log_file) >= self.max_bytes):
                self.file_index += 1
                self.current_log_file = self._index_to_file(self.file_index)
                with open(self.current_log_file, "a", encoding="utf-8"):
                    pass

            # 写一条 resume 记录
            self._write_jsonl({
                "type": "resume",
                "time": self._human_time(),
                "timestamp": time.time(),
                "from_file": os.path.basename(self.current_log_file),
            })
        else:
            if os.path.exists(self.base_dir):
                raise FileExistsError(
                    f"日志目录已存在：{self.base_dir}。可能存在覆盖风险，请更换 logger_name 或清理后重试。"
                )
            os.makedirs(self.base_dir, exist_ok=False)
            self.file_index = 1
            self.current_log_file = self._index_to_file(self.file_index)
            with open(self.current_log_file, "a", encoding="utf-8"):
                pass

        # 懒创建图片目录
        self.images_dir = os.path.join(self.base_dir, "images")

        # 若启用文件锁，打开锁文件
        if self._use_file_lock:
            lock_path = os.path.join(self.base_dir, f".{self.logger_name}.lock")
            self._lockfile_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT)

    # ============== 对外方法 ==============

    def write_metadata(self, *,
                       dataset_length: Optional[int] = None,
                       total_epochs: Optional[int] = None,
                       early_stop: Optional[bool] = None,
                       device: Optional[str] = None,
                       hyper_params: Optional[Dict[str, Any]] = None,
                       extra: Optional[Dict[str, Any]] = None,
                       **kwargs: Any) -> None:
        """
        写入一次性训练元数据记录。

        用途：
        - 建议在实例化后尽快调用，使元数据尽量靠近日志文件开头，便于后续读取与可视化工具解析。
        - 若当前 jsonl 文件已非空（无法回写首行），本条将作为普通记录追加并添加字段 not_first=True。

        参数：
        - dataset_length: 数据集样本总数（可选）。
        - total_epochs: 计划训练轮数（可选）。
        - early_stop: 是否启用早停策略（可选）。
        - device: 当前训练设备信息，如 "cuda:0"、"cpu"（可选）。
        - hyper_params: 超参数字典（可选）。例如 {"lr": 1e-4, "batch_size": 32}。
        - extra: 额外信息字典（可选）。
        - **kwargs: 其它任意额外键值；会与 extra 合并后写入到记录的 "extra" 字段，若键重名则以 kwargs 覆盖。

        线程/文件安全：
        - 内部使用线程锁（可配置）与可选文件锁保护写入的原子性；必要时会先进行日志滚动（按大小切分）。

        写入的 JSONL 示例（字段随入参而变）：
        {"type":"metadata","logger_name":"...","task_name":"...","created_at":"YYYY-MM-DD HH:MM:SS","created_ts":<float>, ...}

        返回：
        - None
        """
        record: Dict[str, Any] = {
            "type": "metadata",
            "logger_name": self.logger_name,
            "task_name": self.task_name,
            "created_at": self._human_time(),
            "created_ts": time.time(),
            "dataset_length": dataset_length,
            "total_epochs": total_epochs,
            "early_stop": early_stop,
            "device": device,
            "hyper_params": hyper_params or {},
        }
        merged_extra: Dict[str, Any] = {}
        if extra:
            merged_extra.update(extra)
        if kwargs:
            merged_extra.update(kwargs)
        if merged_extra:
            record["extra"] = merged_extra

        if self._file_size(self.current_log_file) > 0:
            record["not_first"] = True
        self._write_jsonl(record)

    def log_metrics(self, *,
                    step: Optional[int] = None,
                    epoch: Optional[int] = None,
                    metrics: Optional[Dict[str, Any]] = None,
                    **kwargs: Any) -> None:
        """
        记录训练过程中的指标（例如 loss、accuracy、lr 等）。

        采样规则：
        - 若传入 step，则仅当 step % log_freq == 0 时才会写入；否则直接返回不写入（用于降低 IO 频率）。
        - 如果未提供 step，则不进行采样限制，直接写入。

        参数：
        - step: 当前全局步数（可选）。
        - epoch: 当前轮次（可选）。
        - metrics: 指标字典（可选），例如 {"loss": 0.123, "acc": 0.98}。
        - **kwargs: 任何额外键值，将与 metrics 合并后统一写入到记录的 "metrics" 字段（kwargs 会覆盖同名键）。

        其它说明：
        - 记录中会自动补充 time（人类可读）与 timestamp（秒级浮点）字段。
        - 写入前会自动检测是否需要滚动到新文件（按大小）。

        返回：
        - None
        """
        if step is not None and step % self.log_freq != 0:
            return

        metrics_map: Dict[str, Any] = {}
        if metrics:
            metrics_map.update(metrics)
        if kwargs:
            metrics_map.update(kwargs)

        record = {
            "type": "metrics",
            "step": step,
            "epoch": epoch,
            "timestamp": time.time(),
            "time": self._human_time(),
            "metrics": metrics_map,
        }
        self._write_jsonl(record)

    def log_message(self, level: str, message: str) -> None:
        """
        写入一条通用消息记录。

        参数：
        - level: 消息级别/类型（自由字符串），例如 "INFO"、"WARN"、"ERROR"、"DEBUG"、"IMAGE"、"DONE" 等。
        - message: 文本内容。

        行为：
        - 会自动补充 time（人类可读）与 timestamp（秒级浮点）字段。
        - 写入前会自动检测是否需要滚动到新文件（按大小）。

        典型用途：
        - 记录训练过程中的事件、告警或错误信息；
        - save_image() 与 mark_finished() 内部也会使用本方法记录对应事件。

        返回：
        - None
        """
        record = {
            "type": "message",
            "level": str(level),
            "message": str(message),
            "timestamp": time.time(),
            "time": self._human_time(),
        }
        self._write_jsonl(record)

    def log_exception(self, *,
                      stage: Optional[str] = None,
                      where: Optional[str] = None,
                      exc_type: Optional[str] = None,
                      exc_message: Optional[str] = None,
                      traceback_text: Optional[str] = None,
                      severity: str = "ERROR",
                      step: Optional[int] = None,
                      epoch: Optional[int] = None,
                      extra: Optional[Dict[str, Any]] = None) -> None:
        """
        记录一条结构化的异常信息（统一异常记录）。

        字段说明：
        - stage: 异常发生阶段（如 'run'、'train_step'、'train_epoch'、'validate'、'save_ckpt'、'callback' 等）。
        - where: 更细粒度的位置或方法名（可选）。
        - exc_type: 异常类型名称（例如 'ValueError'）。
        - exc_message: 异常的消息文本。
        - traceback_text: 完整堆栈的文本（可选，建议保留便于定位）。
        - severity: 严重级别（默认 'ERROR'，也可用 'WARN' / 'INFO' 等）。
        - step/epoch: 发生时的训练步/轮（可选）。
        - extra: 其他附加上下文字段（可选）。

        输出 JSONL 示例：
        {"type":"exception","level":"ERROR","stage":"train_step","where":"_train_one_step","exc":{"type":"ValueError","message":"..."},"traceback":"...","step":12,"epoch":1,"timestamp":...,"time":"..."}
        """
        record: Dict[str, Any] = {
            "type": "exception",
            "level": str(severity),
            "stage": stage,
            "where": where,
            "step": step,
            "epoch": epoch,
            "timestamp": time.time(),
            "time": self._human_time(),
            "exc": {
                "type": exc_type,
                "message": exc_message,
            },
        }
        if traceback_text:
            record["traceback"] = traceback_text
        if extra:
            record["extra"] = dict(extra)
        self._write_jsonl(record)

    def save_image(self, img: Any, name: str) -> str:
        """
        保存一张图片到 images/ 子目录，并记录一条 "IMAGE" 消息。

        支持的输入类型：
        - PIL.Image.Image
        - numpy.ndarray：支持 HWC 或 CHW；若为 CHW 且 C 为 1 或 3，则会自动转为 HWC。
        - torch.Tensor：将被转为 numpy.ndarray 后复用相同逻辑。

        归一化与通道处理规则：
        - 若非 uint8，会根据数据范围归一化到 [0, 255] 后转为 uint8；
          · 若最小/最大值在 [0,1] 内，按乘 255 处理；
          · 若在 [0,255] 内直接使用；
          · 其它情况做 min-max 归一化；
        - 单通道会扩展为 3 通道；超过 3 通道会截取前 3 通道。

        文件名与后缀：
        - name 可带或不带扩展名；若不带扩展名，默认使用 ".png"。
        - 实际保存路径为 {base_dir}/images/{name}。

        并发与副作用：
        - 若 images/ 目录不存在会自动创建；
        - 保存成功后会写入一条 level="IMAGE" 的消息，message 为相对 base_dir 的图片路径。

        参数：
        - img: 支持的图像对象。
        - name: 保存文件名（可包含子路径，但建议只使用安全字符）。

        返回：
        - 图片保存的绝对路径（str）。

        异常：
        - ValueError: 不支持的图像类型，或运行环境未安装 Pillow（PIL）。
        """
        pil_img = self._to_pil(img)
        if pil_img is None:
            raise ValueError("不支持的图像类型：需要 PIL.Image、numpy.ndarray 或 torch.Tensor")

        # 计算保存路径与扩展名
        rel_name = str(name).strip()
        root, ext = os.path.splitext(rel_name)
        if ext == "":
            rel_name = rel_name + ".png"
        abs_path = os.path.join(self.images_dir, rel_name)
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)

        with self._lock_ctx():
            pil_img.save(abs_path)
            self.log_message("IMAGE", f"Saved image: {os.path.relpath(abs_path, self.base_dir)}")
        return abs_path

    def get_log_path(self) -> str:
        """
        获取当前记录器的日志根目录（该记录器所属的目录）。

        目录结构示例：
        {log_root_dir}/{task_name}/{logger_name}/

        返回：
        - 绝对路径字符串，例如 ".../logs/ocr_task/train_logger"。
        """
        return self.base_dir

    def mark_finished(self) -> None:
        """
        标记训练结束：在日志目录写入 done.flag，并追加一条 "DONE" 消息。

        行为：
        - 在 {base_dir}/done.flag 写入一行人类可读时间（YYYY-MM-DD HH:MM:SS）。
        - 追加一条 level="DONE" 的消息，便于后续分析工具识别训练完成时刻。

        与恢复训练（resume）的关系：
        - 若后续以 resume=True 重新构造记录器：
          · allow_resume_if_done=False（默认）：检测到 done.flag 会抛出异常，避免误续写；
          · allow_resume_if_done=True：会删除 done.flag 后继续写入。

        并发安全：
        - 写入 done.flag 与附带日志记录都在锁保护下执行，避免并发竞态。

        返回：
        - None
        """
        flag_path = os.path.join(self.base_dir, "done.flag")
        with self._lock_ctx():
            with open(flag_path, "w", encoding="utf-8") as f:
                f.write(self._human_time() + "\n")
        self.log_message("DONE", "Training finished. done.flag written.")

    # ============== 内部工具 ==============

    def _index_to_file(self, idx: int) -> str:
        return os.path.join(self.base_dir, f"{self.logger_name}_{idx}.jsonl")

    def _human_time(self) -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _file_size(self, path: str) -> int:
        try:
            return os.path.getsize(path)
        except FileNotFoundError:
            return 0

    def _discover_last_index(self) -> int:
        max_idx = 0
        prefix = f"{self.logger_name}_"
        for name in os.listdir(self.base_dir):
            if not name.startswith(prefix) or not name.endswith(".jsonl"):
                continue
            mid = name[len(prefix):-6]  # 去掉前缀和 .jsonl
            if mid.isdigit():
                max_idx = max(max_idx, int(mid))
        return max_idx

    def _truncate_to_last_valid_jsonl(self, path: str) -> None:
        """若文件尾部存在不完整/损坏的 JSON 行，截断到最后一个可解析行。"""
        try:
            with open(path, "rb") as f:
                data = f.read()
            # 按行切分（保留换行）
            lines = data.split(b"\n")
            # 若文件以换行结尾，最后一个元素是 b""（无内容），可忽略
            last_valid_end = 0
            offset = 0
            for i, raw in enumerate(lines):
                if i == len(lines) - 1 and raw == b"":
                    break
                line = raw.decode("utf-8", errors="strict")
                try:
                    json.loads(line)
                    last_valid_end = offset + len(raw) + 1  # 包含换行
                except Exception:
                    break
                offset += len(raw) + 1
            # 截断
            with open(path, "rb+") as f:
                f.truncate(last_valid_end)
        except Exception:
            # 若失败，不做处理（尽量不影响后续写入）
            pass

    class _LockCtx:
        def __init__(self, outer: 'zeqi_train_logger'):
            self.outer = outer
        def __enter__(self):
            if self.outer._tlock:
                self.outer._tlock.acquire()
            if self.outer._use_file_lock and self.outer._lockfile_fd is not None:
                _acquire_file_lock(self.outer._lockfile_fd)
            return self
        def __exit__(self, exc_type, exc, tb):
            if self.outer._use_file_lock and self.outer._lockfile_fd is not None:
                _release_file_lock(self.outer._lockfile_fd)
            if self.outer._tlock:
                self.outer._tlock.release()

    def _lock_ctx(self):
        return zeqi_train_logger._LockCtx(self)

    def _rollover_if_needed(self, next_record_len_bytes: int) -> None:
        cur = self.current_log_file
        if self._file_size(cur) + next_record_len_bytes > self.max_bytes:
            self.file_index += 1
            self.current_log_file = self._index_to_file(self.file_index)
            with open(self.current_log_file, "a", encoding="utf-8"):
                pass
            self._write_jsonl({
                "type": "rollover",
                "time": self._human_time(),
                "timestamp": time.time(),
                "new_file": os.path.basename(self.current_log_file),
                "max_bytes": self.max_bytes,
            }, bypass_roll_check=True)

    def _write_jsonl(self, obj: Dict[str, Any], *, bypass_roll_check: bool = False) -> None:
        line = json.dumps(obj, ensure_ascii=False)
        payload = (line + "\n").encode("utf-8")
        with self._lock_ctx():
            if not bypass_roll_check:
                self._rollover_if_needed(len(payload))
            with open(self.current_log_file, "ab") as f:
                f.write(payload)

    def _to_pil(self, img: Any):
        if Image is not None and isinstance(img, Image.Image):
            return img
        try:
            import numpy as np
            if isinstance(img, np.ndarray):
                arr = img
                if arr.ndim == 3 and arr.shape[0] in (1, 3):
                    arr = arr.transpose(1, 2, 0)
                arr = self._normalize_array_for_image(arr)
                if Image is None:
                    raise ValueError("未安装 Pillow，无法保存图片。")
                return Image.fromarray(arr)
        except Exception:
            pass
        try:
            import torch
            if isinstance(img, torch.Tensor):
                arr = img.detach().cpu().numpy()
                return self._to_pil(arr)
        except Exception:
            pass
        return None

    def _normalize_array_for_image(self, arr):
        import numpy as np
        if arr.dtype == np.uint8:
            out = arr
        else:
            a_min, a_max = float(arr.min()), float(arr.max())
            if a_max <= 1.0 and a_min >= 0.0:
                out = (arr * 255.0).round()
            elif a_max <= 255.0 and a_min >= 0.0:
                out = arr
            else:
                if a_max == a_min:
                    out = np.zeros_like(arr)
                else:
                    out = (arr - a_min) / (a_max - a_min) * 255.0
            out = out.clip(0, 255).astype(np.uint8)
        if out.ndim == 2:
            out = out[:, :, None]
        if out.shape[2] == 1:
            out = out.repeat(3, axis=2)
        elif out.shape[2] > 3:
            out = out[:, :, :3]
        return out
