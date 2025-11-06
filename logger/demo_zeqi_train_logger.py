#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
zeqi_train_logger 使用演示

本文件演示了如何使用 zeqi_train_logger 进行训练日志记录，包括：
1. 基本使用（新训练）
2. 恢复训练
3. 记录训练指标
4. 保存图片
5. 多个记录器同时使用
"""

import os
import time
import numpy as np
from zeqi_train_logger import zeqi_train_logger


def demo_basic_usage():
    """
    演示基本使用：新训练场景
    """
    print("=== 演示1: 基本使用（新训练） ===")
    
    # 创建训练日志记录器
    train_logger = zeqi_train_logger(
        logger_name="train_logger",
        log_freq=10,  # 每10步记录一次
        log_root_dir="./demo_logs",
        task_name="ocr_task_demo",
        max_file_mb=1,  # 1MB滚动一次文件
        thread_safe=True,
        use_file_lock=False  # Windows下建议False
    )
    
    # 写入元数据（建议首次调用）
    train_logger.write_metadata(
        dataset_length=1000,
        total_epochs=50,
        device="cuda:0",
        early_stop=True,
        hyper_params={
            "learning_rate": 0.001,
            "batch_size": 32,
            "optimizer": "Adam"
        },
        note="实验版本v1.0",
        author="张三"
    )
    
    # 模拟训练过程
    for epoch in range(3):
        train_logger.log_message("INFO", f"开始第 {epoch+1} 轮训练")
        
        for step in range(25):  # 模拟25步
            global_step = epoch * 25 + step
            
            # 模拟训练指标
            loss = 2.0 * np.exp(-global_step * 0.01) + 0.1 * np.random.random()
            accuracy = min(0.95, 0.5 + global_step * 0.005 + 0.05 * np.random.random())
            
            # 记录指标（只有满足log_freq的步骤才会记录）
            train_logger.log_metrics(
                step=global_step,
                epoch=epoch + 1,
                metrics={
                    "loss": loss,
                    "accuracy": accuracy
                },
                # 也可以直接传递额外指标
                learning_rate=0.001 * (0.9 ** epoch),
                batch_time=0.5 + 0.1 * np.random.random()
            )
            
            time.sleep(0.01)  # 模拟训练时间
        
        train_logger.log_message("INFO", f"第 {epoch+1} 轮训练完成")
    
    # 保存一张示例图片
    demo_image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    train_logger.save_image(demo_image, "training_sample.png")
    
    # 标记训练完成
    train_logger.mark_finished()
    
    print(f"训练日志保存在: {train_logger.get_log_path()}")
    print()


def demo_resume_training():
    """
    演示恢复训练
    """
    print("=== 演示2: 恢复训练 ===")
    
    try:
        # 尝试恢复训练（如果之前的演示已经标记完成，这里会失败）
        train_logger = zeqi_train_logger(
            logger_name="train_logger",
            log_freq=10,
            log_root_dir="./demo_logs",
            task_name="ocr_task_demo",
            max_file_mb=1,
            resume=True,
            allow_resume_if_done=True  # 允许恢复已完成的训练
        )
        
        train_logger.log_message("INFO", "成功恢复训练")
        
        # 继续训练几步
        for step in range(5):
            train_logger.log_metrics(
                step=100 + step,
                epoch=4,
                loss=0.05 + 0.01 * np.random.random(),
                accuracy=0.95 + 0.02 * np.random.random()
            )
        
        train_logger.log_message("INFO", "恢复训练演示完成")
        print("恢复训练成功")
        
    except Exception as e:
        print(f"恢复训练失败（这是正常的，如果是首次运行）: {e}")
    
    print()


def demo_multiple_loggers():
    """
    演示多个记录器同时使用（训练+验证）
    """
    print("=== 演示3: 多个记录器同时使用 ===")
    
    # 创建训练记录器
    train_logger = zeqi_train_logger(
        logger_name="train",
        log_freq=5,
        log_root_dir="./demo_logs",
        task_name="multi_logger_demo",
        max_file_kb=500
    )
    
    # 创建验证记录器
    val_logger = zeqi_train_logger(
        logger_name="validation",
        log_freq=1,  # 验证每步都记录
        log_root_dir="./demo_logs",
        task_name="multi_logger_demo",
        max_file_kb=500
    )
    
    # 写入各自的元数据
    train_logger.write_metadata(
        dataset_length=800,
        total_epochs=10,
        split="train"
    )
    
    val_logger.write_metadata(
        dataset_length=200,
        total_epochs=10,
        split="validation"
    )
    
    # 模拟训练和验证过程
    for epoch in range(2):
        # 训练阶段
        train_logger.log_message("INFO", f"开始训练 epoch {epoch+1}")
        for step in range(10):
            train_logger.log_metrics(
                step=step,
                epoch=epoch+1,
                train_loss=1.0 * np.exp(-step * 0.1),
                train_acc=0.6 + step * 0.03
            )
        
        # 验证阶段
        val_logger.log_message("INFO", f"开始验证 epoch {epoch+1}")
        val_loss = 0.8 + 0.1 * np.random.random()
        val_acc = 0.75 + 0.05 * np.random.random()
        
        val_logger.log_metrics(
            step=epoch,
            epoch=epoch+1,
            val_loss=val_loss,
            val_acc=val_acc
        )
        
        # 保存验证图片
        if epoch == 1:
            val_image = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
            val_logger.save_image(val_image, f"val_epoch_{epoch+1}.png")
    
    # 标记完成
    train_logger.mark_finished()
    val_logger.mark_finished()
    
    print(f"训练日志: {train_logger.get_log_path()}")
    print(f"验证日志: {val_logger.get_log_path()}")
    print()


def demo_error_handling():
    """
    演示错误处理和边界情况
    """
    print("=== 演示4: 错误处理 ===")
    
    # 1. 非法名称
    try:
        bad_logger = zeqi_train_logger(
            logger_name="bad-name!",  # 包含非法字符
            log_freq=1,
            log_root_dir="./demo_logs",
            task_name="error_demo",
            max_file_mb=1
        )
    except ValueError as e:
        print(f"捕获到预期错误: {e}")
    
    # 2. 重复创建（非resume模式）
    try:
        logger1 = zeqi_train_logger(
            logger_name="duplicate_test",
            log_freq=1,
            log_root_dir="./demo_logs",
            task_name="error_demo",
            max_file_mb=1
        )
        logger1.log_message("INFO", "第一个记录器")
        
        # 尝试创建同名记录器（应该失败）
        logger2 = zeqi_train_logger(
            logger_name="duplicate_test",
            log_freq=1,
            log_root_dir="./demo_logs",
            task_name="error_demo",
            max_file_mb=1
        )
    except FileExistsError as e:
        print(f"捕获到预期错误: {e}")
    
    print()


def demo_image_formats():
    """
    演示不同图片格式的保存
    """
    print("=== 演示5: 图片格式支持 ===")
    
    logger = zeqi_train_logger(
        logger_name="image_demo",
        log_freq=1,
        log_root_dir="./demo_logs",
        task_name="image_test",
        max_file_mb=1
    )
    
    # 1. NumPy数组 (HWC格式)
    rgb_image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    logger.save_image(rgb_image, "numpy_rgb.png")
    
    # 2. NumPy数组 (CHW格式)
    chw_image = np.random.randint(0, 255, (3, 64, 64), dtype=np.uint8)
    logger.save_image(chw_image, "numpy_chw.png")
    
    # 3. 灰度图
    gray_image = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
    logger.save_image(gray_image, "numpy_gray.png")
    
    # 4. 浮点数组（0-1范围）
    float_image = np.random.random((64, 64, 3)).astype(np.float32)
    logger.save_image(float_image, "numpy_float.png")
    
    logger.log_message("INFO", "图片保存演示完成")
    logger.mark_finished()
    
    print(f"图片保存在: {logger.get_log_path()}/images/")
    print()


def main():
    """
    主函数：运行所有演示
    """
    print("zeqi_train_logger 使用演示")
    print("=" * 50)
    
    # 清理之前的演示日志（可选）
    import shutil
    if os.path.exists("./demo_logs"):
        try:
            shutil.rmtree("./demo_logs")
            print("清理了之前的演示日志")
        except:
            pass
    
    # 运行各个演示
    demo_basic_usage()
    demo_resume_training()
    demo_multiple_loggers()
    demo_error_handling()
    demo_image_formats()
    
    print("所有演示完成！")
    print("\n查看生成的日志文件:")
    print("- ./demo_logs/ 目录包含所有演示的日志")
    print("- 每个任务有独立的子目录")
    print("- JSONL文件可以用文本编辑器查看")
    print("- images/ 目录包含保存的图片")


if __name__ == "__main__":
    main()