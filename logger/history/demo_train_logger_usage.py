"""
Demo: 常用训练日志用法（单机，两个独立记录器：train/val）

依赖：
  - zeqi_train_logger_v3.py 中的 `zeqi_train_logger` 类（与本 demo 同目录时可直接导入）
  - 可选：pandas、matplotlib 用于快速可视化

注意：
  - 请只在主训练进程里使用 logger；不要在 DataLoader 的 worker 中写日志。
  - 如需“断点续训”式接管既有日志目录，设置 CONFIG["resume"]=True。
"""

import os
import time
from datetime import datetime

# 如果文件同目录：
from .zeqi_train_logger import zeqi_train_logger

# ------------------------ 可编辑的最小配置 ------------------------
CONFIG = {
    "task_name": "ocr_task_rafe",
    "log_root_dir": "./logs",
    "train_logger_name": "train_logger",
    "val_logger_name": "val_logger",
    "log_freq": 10,               # 每多少 step 记录一次
    "max_file_mb": 5,            # 日志单文件上限（MB）；与 max_file_kb 二选一
    # 断点恢复：如要接管既有目录，将 resume 设 True；若目录中已有 done.flag，需 allow_resume_if_done=True 才允许继续
    "resume": False,
    "allow_resume_if_done": False,
}

# ------------------------ 伪训练循环（可替换为真实训练） ------------------------
def fake_train_loop(epochs: int = 3, steps_per_epoch: int = 120):
    cfg = CONFIG

    # 1) 实例化两个独立记录器（train / val）
    train_logger = zeqi_train_logger(
        logger_name=cfg["train_logger_name"],
        log_freq=cfg["log_freq"],
        log_root_dir=cfg["log_root_dir"],
        task_name=cfg["task_name"],
        max_file_mb=cfg["max_file_mb"],
        resume=cfg["resume"],
        allow_resume_if_done=cfg["allow_resume_if_done"],
    )

    val_logger = zeqi_train_logger(
        logger_name=cfg["val_logger_name"],
        log_freq=1,  # 验证通常按 epoch 记录，这里设置为 1，直接写入
        log_root_dir=cfg["log_root_dir"],
        task_name=cfg["task_name"],
        max_file_mb=cfg["max_file_mb"],
        resume=cfg["resume"],
        allow_resume_if_done=cfg["allow_resume_if_done"],
    )

    # 2) 写入元信息（建议尽早调用）。支持 kwargs 合并到 extra。
    dataset_len = 10_000
    hyper = {"lr": 2e-4, "batch_size": 8, "optimizer": "AdamW"}

    train_logger.write_metadata(
        dataset_length=dataset_len,
        total_epochs=epochs,
        device="cuda:0",
        early_stop=True,
        hyper_params=hyper,
        note="train-metadata-demo",  # 额外信息
        seed=42,
    )
    val_logger.write_metadata(
        dataset_length=dataset_len,
        total_epochs=epochs,
        device="cuda:0",
        hyper_params=hyper,
        note="val-metadata-demo",
    )

    # 3) 训练/验证循环（演示：用简单函数模拟 loss 与 lr 变化）
    global_step = 0
    for epoch in range(1, epochs + 1):
        train_logger.log_message("INFO", f"Epoch {epoch} started")

        for step in range(1, steps_per_epoch + 1):
            global_step += 1
            # 模拟数值（替换为真实计算）
            loss = max(0.05, 1.5 * (0.98 ** global_step))
            lr = max(1e-6, hyper["lr"] * (0.999 ** global_step))
            it_time = 0.02  # 每 step 时间（秒）

            # 仅在 step 可被 log_freq 整除时写入（内部会自动判断）
            train_logger.log_metrics(
                step=global_step,
                epoch=epoch,
                metrics={"loss": loss},
                lr=lr,                # kwargs 自动并入 metrics
                iter_time_s=it_time,
            )

            # 可选：在特定时机记录一条消息
            if step == 1:
                train_logger.log_message("DEBUG", f"warmup done at step={global_step}")

            # 可选：在首次 epoch 保存一张示例图（真实场景可保存可视化结果）
            if epoch == 1 and step == cfg["log_freq"]:
                import numpy as np
                demo_img = (np.random.rand(256, 256, 3) * 255).astype("uint8")
                train_logger.save_image(demo_img, f"epoch{epoch}_step{global_step}_preview.png")

            # 这里可以 sleep 模拟耗时；真实训练不需要
            # time.sleep(0.001)

        # —— 验证阶段（按 epoch 聚合后写一次）——
        # 模拟 val 指标
        val_loss = max(0.04, loss * 0.9)
        val_acc = min(0.99, 0.5 + 0.5 * (1 - loss))
        val_logger.log_metrics(
            epoch=epoch,
            metrics={"val_loss": val_loss, "val_acc": val_acc},
        )
        val_logger.log_message("INFO", f"Epoch {epoch} validation finished")

    # 4) 训练完成：写入 done.flag
    train_logger.mark_finished()
    val_logger.mark_finished()

    print("训练日志保存目录：", train_logger.get_log_path())


# ------------------------ 快速可视化（可选） ------------------------
def quick_plot(jsonl_path: str, y_keys=("metrics.loss",), x_key="step"):
    """使用 pandas + matplotlib 快速画曲线。
    y_keys: 支持传入多个列名（例如 ("metrics.loss", "metrics.lr")）。
    """
    try:
        import pandas as pd
        import matplotlib.pyplot as plt
    except Exception as e:
        print("需要安装 pandas 与 matplotlib 才能使用 quick_plot：", e)
        return

    # 读取 JSONL 并标准化为扁平列
    df_raw = pd.read_json(jsonl_path, lines=True)
    # 只取 metrics 行
    df_m = df_raw[df_raw["type"] == "metrics"].copy()
    if df_m.empty:
        print("没有可绘制的 metrics 记录。")
        return
    # 展开 metrics 字段
    met = pd.json_normalize(df_m["metrics"])
    df = pd.concat([df_m.drop(columns=["metrics"]).reset_index(drop=True), met.reset_index(drop=True)], axis=1)

    # 画图
    for y in y_keys:
        if y in df.columns:
            plt.plot(df[x_key], df[y], label=y)
        else:
            print(f"列不存在：{y}")
    plt.xlabel(x_key)
    plt.legend()
    plt.title(os.path.basename(jsonl_path))
    plt.show()


if __name__ == "__main__":
    # 运行演示
    fake_train_loop(epochs=3, steps_per_epoch=60)

    # 可视化示例：
    # quick_plot("./logs/ocr_task_rafe/train_logger/train_logger_1.jsonl", y_keys=("loss", "lr"))
