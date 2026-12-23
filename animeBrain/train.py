import json
from pathlib import Path

import torch
import torch.nn as nn

from torch.optim import AdamW
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from huggingface_hub import hf_hub_download

from imgutils.data import load_image
from imgutils.preprocess import (
    create_torchvision_transforms
)

from tqdm import tqdm

from model import AnimeBrain

# ==========================
# 1. 训练配置
# ==========================
REPO_ID = Path("../models/mobilenetv4_conv_aa_large.dbv4-full/")
BATCH_SIZE = 4
EPOCHS =10
LEARNING_RATE = 1e-3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

Path("checkpoints").mkdir(exist_ok=True)

torch.manual_seed(42)
# ==========================
# 2. 图像预处理
# ==========================
config_path= REPO_ID / "preprocess.json"
with open(config_path,"r") as f:
    preprocess_config = json.load(f)
transform = create_torchvision_transforms(
    preprocess_config["test"]
)

# ==========================
# 3. 加载数据集
# ==========================
def rgb_loader(path):
    return load_image(
        path,
        mode = "RGB",
        force_background = "white"
    )
train_dataset = ImageFolder(
    root = "../dataset/anime/train",
    transform = transform,
    loader = rgb_loader
)
val_dataset = ImageFolder(
    root = "../dataset/anime/val",
    transform = transform,
    loader= rgb_loader
)
assert (
    train_dataset.class_to_idx
    == val_dataset.class_to_idx
)
train_loader = DataLoader(
    train_dataset,
    batch_size = BATCH_SIZE,
    shuffle = True,
    num_workers = 0,
    pin_memory = DEVICE.type == "cuda"
)
val_loader = DataLoader(
    val_dataset,
    batch_size = BATCH_SIZE,
    shuffle = True,
    num_workers = 0,
    pin_memory = DEVICE.type == "cuda"
)
# ==========================
# 4. 构建模型
# ==========================
model = AnimeBrain(
    num_characters = len(train_dataset.classes)
)
model = model.to(DEVICE)
# 冻结backbone
for param in model.backbone.parameters():
    param.requires_grad = False
# ==========================
# 5. 损失函数与优化器
# ==========================
criterion = nn.CrossEntropyLoss()
optimizer = AdamW(
    model.character_head.parameters(),
    lr = LEARNING_RATE,
    weight_decay = 1e-4
)
# ==========================
# 6. 单轮训练
# ==========================
def train_one_epoch():
    model.train()
    # 冻结backbone的BatchNorm等状态
    model.backbone.eval()
    total_loss = 0
    correct = 0
    total = 0
    for images,labels in tqdm(train_loader):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        # 清除上一次的梯度
        optimizer.zero_grad()
        # 前向传播
        logits = model(images)
        # 计算损失
        loss = criterion(logits,labels)
        # 反向传播
        loss.backward()
        # 更新参数
        optimizer.step()
        # 统计训练结果
        total_loss += loss.item() * labels.size(0)
        predictions = logits.argmax(dim=1)
        correct += (
            predictions == labels
        ).sum().item()
        total += labels.size(0)
    return total_loss / total,correct / total
# ==========================
# 7. 模型验证
# ==========================
@torch.no_grad()
def validate():
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    for images,labels in val_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        logits = model(images)
        loss = criterion(logits,labels)
        total_loss += loss.item() * labels.size(0)
        predictions = logits.argmax(dim=1)
        correct += (
            predictions == labels
        ).sum().item()
        total += labels.size(0)
    return total_loss / total,correct / total
# ==========================
# 8. 完整训练循环
# ==========================
best_accuracy = -1.0
best_loss = float("inf")
for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch()
    val_loss,val_acc = validate()
    print(
        f"Epoch {epoch+1}/{EPOCHS} | "
        f"Train Loss:{train_loss:.4f} | "
        f"Train Acc:{train_acc:.2%} | "
        f"Val Loss:{val_loss:.4f} | "
        f"Val Acc:{val_acc:.2%}"
    )
    if val_acc > best_accuracy or (val_acc==best_accuracy and val_loss < best_loss):
        best_accuracy = val_acc
        best_loss = val_loss
        torch.save({
            "model_state_dict":model.state_dict(),
            "optimizer_state_dict":optimizer.state_dict(),
            "class_to_idx":train_dataset.class_to_idx,
            "num_classes":len(train_dataset.classes),
            "base_model":(
                "animetimm/"
                "mobilenetv4_conv_aa_large.dbv4-full"
            ),
            "preprocess":preprocess_config["test"],
            "epoch":epoch + 1,
            "val_accuracy":val_acc,
            "val_loss":val_loss,
        },"checkpoints/best.pth")
        print("Saved best model")