import torch  #PyTorch 的核心库，用于张量操作和神经网络。
import torch.nn as nn  #神经网络模块，包含了各种层（如全连接层 nn.Linear）和激活函数等。
from torchvision import datasets,transforms,models   #计算机视觉库，包含常用的数据集、模型和图像转换（预处理
#datasets用于加载数据集，如 ImageFolder。    transforms: 包含用于图像预处理的转换操作。   models: 提供了许多预训练的经典模型，如 resnet18。
from torch.utils.data import DataLoader     #用于批量加载数据，方便训练和验证。

#预处理和验证集加载
transform=transforms.Compose([   #transforms.Compose: 将多个转换操作组合在一起，形成一个转换流水线。
    transforms.Resize((224,224)),   #将所有输入的图片都缩放到 224x224 像素，这是许多预训练模型（如 ResNet）的默认输入尺寸。
    transforms.ToTensor(),  #将 PIL 图像或 NumPy 数组转换为 PyTorch 张量。它还会将像素值从 [0, 255] 范围归一化到 [0, 1] 范围。
    transforms.Normalize([0.5]*3,[0.5]*3)   #对张量进行标准化。它使用给定的均值和标准差对每个通道进行处理   这里的 [0.5]*3 表示对 RGB 三个通道都使用 0.5 的均值和 0.5 的标准差，这将把像素值范围从 [0, 1] 变换到 [-1, 1]。
    
])


#加载验证集（
