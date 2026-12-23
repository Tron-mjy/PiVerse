# ==========================
# 1. 导入库与选择计算设备
# ==========================

import torch
import torch.nn as nn
from imgutils.data import load_image
from imgutils.preprocess import (
    create_torchvision_transforms
)
from model import AnimeBrain
from pathlib import Path

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "cpu"
)
# ==========================
# 2. 加载Checkpoint
# ==========================
checkpoint = torch.load(
    "checkpoints/best.pth",
    map_location = DEVICE,      # 将tensor放到device
    weights_only = True         # 使用受限制的反序列化方式
)

# 查看检查点包含的字段
# 仅打印数据类型，避免输出模型权重
for key,value in checkpoint.items():
    print(key,type(value))
class_to_idx = checkpoint["class_to_idx"]
num_classes = len(class_to_idx)
print("角色编号",class_to_idx)
print("类别数量",num_classes)
print("保存伦茨",checkpoint["epoch"])
print("验证准确率",checkpoint["val_accuracy"])
print("预处理配置",checkpoint["preprocess"])

# ==========================
# 3. 构建网络并恢复权重
# ==========================
# 创造和训练相同的网络结构
model = AnimeBrain(
    num_characters = num_classes,
    pretrained = False,             # 稍后恢复完整参数模型
)
# 将训练好的权重写入模型
model.load_state_dict(
    checkpoint["model_state_dict"]
)
model = model.to(DEVICE)
model.eval()
print("角色分类头",model.character_head)
print("权重形状",model.character_head.weight.shape)
# ==========================
# 4. 读取和预处理图片
# ==========================
transform = create_torchvision_transforms(
    checkpoint["preprocess"]        # 使用训练时保存的预处理配置
)
image = load_image(                 # 读图
    "test3.jpg",
    mode = "RGB",
    force_background = "white",
)
x = transform(image)                # 执行预处理，转换为tensor
print("单张图片",x.shape)
batch = x.unsqueeze(0).to(DEVICE)   # 0维添加batch维度
print("模型输入",batch.shape)
# ==========================
# 5. 模型推理
# ==========================
with torch.no_grad():               # 暂停梯度记录，推理时没有反向传播要求，所以关了省空间
    logits = model(batch)           # 执行前向传播
    probs = torch.softmax(logits,dim=1)     # 对角色的概率进行归一化
print("原始分数",logits)
print("输出形状",probs.shape)
best_id = probs[0].argmax().item()          # 获取第一张照片概率最大的角色编号，并转为数字
for name,idx in class_to_idx.items():
    score = probs[0,idx].item()             # 获取第0章图片该角色的概率
    print(f"{name} {score:.2%}")
    if idx == best_id:
        best_name = name
print("识别结果",best_name)
