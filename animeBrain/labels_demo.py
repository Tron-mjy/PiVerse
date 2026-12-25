# ==========================
# 1. 读取现有角色词表
# ==========================
from pathlib import Path
import torch
import torch.nn as nn

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "cpu"
)
folder = Path(__file__).resolve().parent        # 获取当前脚本所在目录
ckpt_path = folder / "checkpoints" / "best.pth" # 拼接模型检查点路径
ckpt = torch.load(                              # 读取V1检查点
    ckpt_path,
    map_location = "cpu",
    weights_only = True,
)
class_to_idx = ckpt["class_to_idx"]             # 获取角色名字与编号的对应关系
print("角色编号",class_to_idx)
mai = "sakurajima_mai"
shoko = "makinohara_shoko"
print("麻衣的编号",class_to_idx[mai])
print("翔子的编号",class_to_idx[shoko])
# ==========================
# 2. 多标签编码
# ==========================
def encode_characters(
    present,        # 当前图片中已经确认存在的角色列表
    class_to_idx,
    reviewed_all=False  # 是否已经审核完当前词表的全部角色
):

    n = len(class_to_idx)
    target = torch.zeros(       # 初始所有角色都设为0
        n,
        dtype = torch.float32,
    )
    mask = torch.zeros(         # 所有角色暂时未知
        n,
        dtype = torch.bool
    )
    for name,idx in class_to_idx.items():
        if name in present:     # 若当前角色存在于图片中，标记正样本，参与loss计算
            target[idx] = 1.0
            mask[idx] = True
        elif reviewed_all:      # 若完成全部角色审核，则未出现的角色可认为负样本
            mask[idx] = True    # target已经是0，只改mask
    return target,mask
group = [   # test3.jpg的角色
    mai,
    "azusagawa_sakuta",
    shoko,
]
y,m = encode_characters(
    group,
    class_to_idx,
    reviewed_all = True,    # 认为人工已确认所有角色
)
print("合照目标",y)
print("合照掩码",m)
# ==========================
# 3. 将多张图片标签组成Batch
# ==========================
examples = {
    "test.jpg" : [mai],
    "test2.jpg" : [],
    "test3.jpg" : group,
}
targets = []
masks = []
for filename,present in examples.items():
    y,m = encode_characters(
        present,
        class_to_idx,
        reviewed_all = True
    )
    targets.append(y)
    masks.append(m)
    print(filename,y)
Y = torch.stack(targets,dim=0)      # [3,5]形状的tensor
M = torch.stack(masks,dim=0)
print("形状",Y.shape)
print("每张图片目标角色数",Y.sum(dim=1))
print("参与训练的标签数",M.sum().item())

# ==========================
# 4. 对比完整标注与不完整标注
# ==========================
y,m = encode_characters(
    [mai],
    class_to_idx,
)
print("只认麻衣",y,m)
print("核对后仅有麻衣",Y[0],M[0])

# ==========================
# 5. 模拟模型输出与Sigmoid
# ==========================
shoko_idx = class_to_idx[shoko]
scores = torch.zeros_like(Y)
scores[2,shoko_idx] = 2.0
print("合照的原始分数",scores[2])
print("合照的预测概率",torch.sigmoid(scores[2]))
# ==========================
# 6. 计算多标签分类损失
# ==========================
criterion = nn.BCEWithLogitsLoss(       # 二元交叉熵
    reduction = "none"                  # 保留每个标签对应损失值
)
loss_matrix = criterion(scores,Y)
print("逐项损失",loss_matrix)
print("有效项数",loss_matrix[M].numel())            # 布尔索引筛选有效位置
print("整批平均损失",loss_matrix[M].mean().item())    # 只对有效位置算平均损失
# ==========================
# 7. 观察不同标注产生的梯度
# ==========================
def inspect_case(title,target,mask):
    if not mask.any():
        print(title,"没有已知标签，跳过")
        return
    z = scores[2].clone()
    z.requires_grad_(True)                      # 开启自动求导
    losses = criterion(z,target)                # 计算每个角色对应损失
    loss = losses[mask].mean()                  # 筛选有效位置并求平均
    loss.backward()                             # 执行反向传播
    grad = z.grad[shoko_idx].item()             # 获取损失对翔子这一项logits的梯度
    print(
        f"{title} "
        f"有效项={mask.sum().item()} "
        f"loss={loss.item():.4f} "
        f"翔子梯度={grad:+.4f}"
    )
# --------------------------
# 实验一：完整且正确的标注
# --------------------------
inspect_case(
    "完整标注",
    Y[2],
    M[2]
)
# --------------------------
# 实验二：只确认麻衣
# 翔子是否存在尚未审核
# --------------------------
partial_y,partial_m = encode_characters(
    [mai],
    class_to_idx,
    reviewed_all = False
)
inspect_case(
    "只确认麻衣",
    partial_y,
    partial_m
)
# --------------------------
# 实验三：漏标了翔子
# 却错误地声明已经审核全部角色
# --------------------------
wrong_y , wrong_m = encode_characters(
    [mai],
    class_to_idx,
    reviewed_all = True
)
inspect_case(
    "漏标却勾全审",
    wrong_y,
    wrong_m
)
