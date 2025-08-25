import matplotlib.pyplot as plt
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
import torch

# 假设一个简单模型
model = torch.nn.Linear(10, 1)

# 参数设定
max_lr = 1e-3
div_factor = 25
epochs = 50
steps_per_epoch = 2000  # 你的实际 steps_per_epoch
pct_start = 0.1
total_steps = steps_per_epoch * epochs

# 优化器
optimizer = AdamW(model.parameters(), lr=max_lr/div_factor, betas=(0.9, 0.98), weight_decay=1e-4)

# 学习率调度器
scheduler = OneCycleLR(
    optimizer,
    max_lr=max_lr,
    steps_per_epoch=steps_per_epoch,
    epochs=epochs,
    pct_start=pct_start,
    anneal_strategy='cos',
    div_factor=div_factor
)

# 记录学习率
lrs = []
for epoch in range(epochs):
    for _ in range(steps_per_epoch):
        scheduler.step()
    lrs.append(optimizer.param_groups[0]['lr'])

# 可视化
plt.figure(figsize=(10, 4))
plt.plot(lrs)
plt.title(f'OneCycleLR Schedule (max_lr={max_lr}, div_factor={div_factor})')
plt.xlabel('Epoch')
plt.ylabel('Learning Rate')
plt.grid(True)
plt.tight_layout()

# 保存为图像，不显示
plt.savefig("lr_schedule.png", dpi=300, bbox_inches='tight')