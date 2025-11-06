from torch.optim.lr_scheduler import LambdaLR
import math

def make_lr_lambda(
    total_epochs: int = None,
    total_steps: int = None,
    warmup_ratio: float = 0.1,
    min_factor: float = 0.01,
    mode: str = "epoch"
):
    """
    通用学习率调度函数生成器。
    
    Args:
        total_epochs (int): 总训练 epoch 数，mode="epoch" 时必须设置。
        total_steps (int): 总训练 step 数，mode="step" 时必须设置。
        warmup_ratio (float): 预热阶段比例，0~1，前 warmup_ratio 的时间里学习率线性升高。
        min_factor (float): 学习率衰减到的最低比例，比如 0.01 表示最低 1%。
        mode (str): "epoch" 表示按 epoch 调度，"step" 表示按 step 调度。
    
    Returns:
        lr_lambda (callable): 可传给 LambdaLR 的函数。
    """
    
    assert mode in ("epoch", "step"), f"mode 必须是 'epoch' 或 'step'，当前: {mode}"
    
    if mode == "epoch":
        assert total_epochs is not None and total_epochs > 0, "mode=epoch 时必须提供正整数 total_epochs"
        warmup_epochs = max(1, int(total_epochs * warmup_ratio))
        
        def lr_lambda(current_epoch: int):
            if current_epoch < 0:
                return 1.0  # 防御性：负数 epoch 返回初始 lr
            if current_epoch < warmup_epochs:
                # 线性 warmup
                return float(current_epoch + 1) / warmup_epochs
            # 余弦退火 (cosine decay)
            progress = (current_epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
            return max(min_factor, 0.5 * (1.0 + math.cos(math.pi * progress)))
    
        return lr_lambda
    
    elif mode == "step":
        assert total_steps is not None and total_steps > 0, "mode=step 时必须提供正整数 total_steps"
        warmup_steps = max(1, int(total_steps * warmup_ratio))
        
        def lr_lambda(current_step: int):
            if current_step < 0:
                return 1.0  # 防御性：负数 step 返回初始 lr
            if current_step < warmup_steps:
                # 线性 warmup
                return float(current_step + 1) / warmup_steps
            # 多项式衰减 (polynomial decay)
            progress = (current_step - warmup_steps) / max(1, total_steps - warmup_steps)
            return max(min_factor, (1 - progress) ** 2)
        
        return lr_lambda



if __name__ == "__main__":
    """使用说明"""
    import torch

    
    model = torch.nn.Linear(10, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # 按 epoch 调度
    lr_lambda_epoch = make_lr_lambda(total_epochs=50, mode="epoch")
    scheduler_epoch = LambdaLR(optimizer, lr_lambda=lr_lambda_epoch)

    # 按 step 调度
    total_steps = 10000
    lr_lambda_step = make_lr_lambda(total_steps=total_steps, mode="step")
    scheduler_step = LambdaLR(optimizer, lr_lambda=lr_lambda_step)