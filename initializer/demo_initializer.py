# -*- coding: utf-8 -*-
"""
一个最小可运行 Demo，展示 initializer.py 的用法：
1) 构建模型
2) （可选）加载部分权重
3) 调用 initialize_layers 执行选择性初始化
4) 开始训练（此处只跑一个小的 mock step）

首次运行会生成 layer_init_spec.json（根默认 false，子节点默认 null=继承），
请在文件里把需要初始化的层的 "init": true，然后回到终端按 Enter 继续。
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim

from initializer import initialize_layers  # 确保 initializer.py 与本文件同目录

# ====== 可在顶部直接改参数（不使用 argparse）======
ENABLE_INITIALIZER = True           # False = 跳过，True = 按 JSON 选择性初始化
JSON_PATH = "layer_init_spec.json"  # 初始化选择文件
COUNTDOWN = 5                       # 倒计时确认（秒）
LOG_DIR = "./init_logs"             # 统计与明细日志目录（可为 None）
RESPECT_REQUIRES_GRAD = False       # True=跳过 requires_grad=False 的参数
SEED = 123                          # 设为 None 则不改种子
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ====== 一个小模型：含 Conv / BN / Embedding / Linear，覆盖常见初始化分支 =======
class ToyCNN(nn.Module):
    def __init__(self, in_ch=3, dim=32, num_classes=10, emb_vocab=16, emb_dim=8):
        super().__init__()
        self.stem = nn.Conv2d(in_ch, dim, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(dim)
        self.block = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.ReLU(),
        )
        self.gn = nn.GroupNorm(4, dim)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.emb = nn.Embedding(emb_vocab, emb_dim, padding_idx=0)
        self.classifier = nn.Linear(dim + emb_dim, num_classes)

    def forward(self, x, idx):
        x = self.stem(x)
        x = self.bn1(x)
        x = self.block(x)
        x = self.gn(x)
        x = self.pool(x).flatten(1)          # [B, dim]
        e = self.emb(idx)                    # [B, emb_dim]
        z = torch.cat([x, e], dim=1)         # [B, dim+emb_dim]
        return self.classifier(z)

def main():
    # 1) 构建模型 & 放到目标设备
    model = ToyCNN().to(DEVICE)

    # 2) （可选）加载部分权重示例
    #    假设你有个旧 checkpoint 只包含 stem/bn1 的权重：
    # ckpt = {"stem.weight": ..., "stem.bias": ..., "bn1.weight": ..., "bn1.bias": ..., "bn1.running_mean": ..., ...}
    # missing, unexpected = model.load_state_dict(ckpt, strict=False)
    # print("missing:", missing)          # 这里的 missing 通常是 block/gn/emb/classifier 等
    # print("unexpected:", unexpected)

    # 3) 选择性初始化：首次运行会生成 JSON，编辑后回车继续
    #    -- 建议在 model.to(DEVICE) 之后调用，这样初始化直接发生在目标设备上
    initialize_layers(
        model,
        enable=ENABLE_INITIALIZER,
        json_path=JSON_PATH,
        countdown=COUNTDOWN,
        log_dir=LOG_DIR,
        respect_requires_grad=RESPECT_REQUIRES_GRAD,
        seed=SEED,
    )

    # 4) 进入训练（这里只做一个 mock step，表明训练可以无缝继续）
    model.train()
    optim_ = optim.AdamW(model.parameters(), lr=1e-3)

    # dummy batch
    B = 4
    x = torch.randn(B, 3, 32, 32, device=DEVICE)
    idx = torch.randint(0, 16, (B,), device=DEVICE)  # 对应 Embedding
    y = torch.randint(0, 10, (B,), device=DEVICE)

    logits = model(x, idx)
    loss = nn.CrossEntropyLoss()(logits, y)
    loss.backward()
    optim_.step()
    optim_.zero_grad(set_to_none=True)

    print("训练继续，loss=", float(loss.item()))

if __name__ == "__main__":
    main()
