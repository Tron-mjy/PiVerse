import torch # 导入基础框架
import torch.nn as nn # 导入神经网络模块
import timm # pytorch image models基于pytorch的视觉模型库
# 原始的MobileNetV4是已经训练好的神经网络，而我的目的是，去掉原有的分类头，换成我自己的分类头，也就是迁移学习，不必从零开始教模型认识头发、眼睛、脸型

MODEL_ID = (
    "local-dir:../models/"
    "mobilenetv4_conv_aa_large.dbv4-full"
)
class AnimeBrain(nn.Module):    # 所有神经网络模块的基类
    def __init__(self,num_characters,pretrained=True):  #
        super().__init__()
        self.backbone = timm.create_model(  # 用于从RGB中逐步提取组合和压缩图像信息
            MODEL_ID,
            pretrained = pretrained         # 加载已有的预训练权重
        )
        self.feature_dim = (
            self.backbone
            .get_classifier()               # 模型的分类器
            .in_features                    # 该全连接层的输入维度
        )
        self.backbone.reset_classifier(0)   # 移除原有分类头
        self.character_head = nn.Linear(    # 自己的分类头，全连接层y=Wx+B
            self.feature_dim,               # in_features
            num_characters,                 # out_features
        )
        # character_head参数量 = D * C + C
    def forward(self,x):                    # 定义前向传播过程
        features = self.backbone(x)         # 提取特征，x就是图片张量
        logits = self.character_head(features)  # 计算分类分数，尚未归一化的原始分类分数
        return logits

if __name__ == "__main__":
    model = AnimeBrain(num_characters = 5)  # 分5个角色
    model.eval()                            # 启动评估模式
    images = torch.randn(2,3,448,448)       # 标准正态分布的随机张量，两张模拟图片
    with torch.no_grad():                   # 关闭代码块内部通常的梯度记录
        output = model(images)
    print(output.shape)
