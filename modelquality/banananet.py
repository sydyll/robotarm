#导入各种库
import torch   #pytorch框架下的主库
import torch.nn as nn   #构建网络的各种层以及激活函数，损失函数
from torchvision import datasets,transforms,models  #数据预处理相关操作，以及预训练模型，直接使用
from torch.utils.data import DataLoader  #数据加载器，工具

#数据预处理  transforms包含了常用的图像预处理和增强操作
transform=transforms.Compose([   #定义一系列预处理和增强操作，操作会按顺序应用到每张加载图片里  Compose将多个transform操作组合成链式  
    transforms.Resize((224,224)),  #将输入的图像大小调整为 224x224 像素。
    transforms.ToTensor(),#计算机处理图像时，原始格式通常是 PIL 图像（Python 图像处理库的格式）或 NumPy 数组（数组格式）它会将图像的像素值从 [0, 255] 范围缩放到 [0.0, 1.0] 范围。改变维度顺序
    #张量是数学概念，数组是计算机的概念。数组是张量在计算机中的实现   多维数组叫张量
    #张量是就是神经网络里的数组，叫它张量而不是数组是因为它有自己的特质，它是神经网络计算的基本单元，tensor可以轻易地进行卷积，激活，上下采样，微分求导等操作，而numpy数组就不行
    #PIL 图像（如 Image.open('cat.jpg') 得到的对象）或 NumPy 数组（形状通常为 (H, W, C)，即高度 × 宽度 × 通道，比如一张 RGB 图片是 (224, 224, 3)）
    #输出：PyTorch 张量（形状转为 (C, H, W)，即通道 × 高度 × 宽度，比如 (3, 224, 224)）
    #原始图像的像素值（表示颜色深浅）通常用 0-255 的整数 表示（比如黑色是 0，白色是 255）。但神经网络对 “大数值输入” 很敏感
    
    transforms.Normalize([0.5]*3,[0.5]*3)  # 对图像的每个通道进行标准化处理。  [0.5]*3 表示三个通道的均值都是 0.5，标准差也都是 0.5。
    #标准化公式是 (input - mean) / std  将 [0.0, 1.0] 范围的像素值标准化到 [-1.0, 1.0] 范围
])

#加载数据集
train_dataset=datasets.ImageFolder(r"D:\opencv\data\train",transform=transform)  #使用imagefolder加载数据集
'''
data/
├── class_0_name/  (如: good_banana/)
│   ├── img_001.jpg
│   └── img_002.jpg
└── class_1_name/  (如: bad_banana/)
    ├── img_003.jpg
    └── img_004.jpg
自动根据子文件夹的名称分配类别标签（通常按字母顺序，如 bad_banana 是 0，good_banana 是 1）
第一个参数是我们的文件根目录    
'''
train_loader=DataLoader(train_dataset,batch_size=16,shuffle=True)#创建一个dataloader对象，16是每次加载集合里16张图片及对应的标签，shuffle是用来打乱16张图顺序



#加载预训练的模型并迁移学习微调预训练模型
model=models.resnet18(pretrained=True)#创建一个模型架构，true意味着意味着模型会加载在 ImageNet 大规模数据集上预训练好的权重。这样做的好处是模型已经学习到了很多通用的图像特征
model.fc=nn.Linear(model.fc.in_features,2)#model.fc.in_features：获取 “最后一层的输入特征数”。    nn.Linear(512, 2)：创建一个新的全连接层。只有两个神经元
#现成的 “特征提取流水线，前面层可以提取图像特性通用特征，全连接层是最后一层负责把特征分类到1000个类别
#本质是保存他分类的能力，只替换最后一层做目的性改造
#model.fc是全连接层，是这个resnet模型里的最后一层，也是图像分类模型的最后一层，model.fc 作为最后一层，会接收这个 512 维的特征向量，通过全连接计算，输出与类别数量对应的结果
'''
一，，，，，resnet处理流程：输入图像与特征提取：假设我们输入一张图片：
形状：(3, 224, 224)（3 通道 RGB，高 224，宽 224）
经过 ResNet18 前面的卷积层、池化层等特征提取后，最终得到一个 512 维的特征向量（记为 x）
x=|x1,x2.......x512|  每个 xi是一个实数，代表某种抽象特征，比如 “香蕉的曲率”“颜色饱和度” 等  
二，，，model.fc（全连接层）的数学运算
权重矩阵 
W：形状为 (2, 512)（因为要输出 2 类，比如 “好香蕉 / 坏香蕉”）
w=[[w1,1,.....w1,512][W2,1,......W2.512]]   wi.j表示的意义是第j个特征对第i个类别的重要性   权重是评分标准
偏置向量 b：形状为 (2,)（每个类别对应一个偏置）  每个元素对应一个类别的基础分。
输入特征向量 x,得到两个值y1,y2
y1，y2是 “未经过激活的原始分数”（logits），后续会通过 Softmax 转换为概率
'''




#训练准备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  #自动选择模型和数据的运行设备
model=model.to(device)#将模型的所有参数和缓冲区移动到指定设备
criterion=nn.CrossEntropyLoss()  #定义一个交叉熵损失函数
optimizier=torch.optim.Adam(model.parameters(),lr=1e-4)  #定义优化器类型，第一个参数表示告诉优化器需要优化模型中所有可学习的参数  10的负四次方


#开始训练
for epoch in range(5):
    model.train()  #将模型训练五次，进入训练状态
    running_loss=0.0  #初始化一个来存储每个loss的总损失
    correct=0  #初始化正确分类的样本数
    for inputs,labels in train_loader:  #遍历，每次获取一个批次数据   inputs 是模型的输入（比如一批图像的张量）  labels 是这些输入对应的真实标签（比如图像的类别
        inputs,labels=inputs.to(device),labels.to(device)  #todevice将inputs和labels从当前存储位置移动到device代表的设备
        optimizier.zero_grad()  #清楚上一个批次产生的参数梯度
        outputs=model(inputs)  #执行前向传播，将输入数据 inputs 通过模型 model 进行计算，得到模型的预测输出。 outputs是原始分数
        loss=criterion(outputs,labels)  #计算预测输出 outputs 与真实标签 labels 之间的损失  会在里面默默softmax将分数转化为概率
        loss.backward()  #执行反向传播  根据损失函数计算出的损失，loss.backward() 会自动计算模型中所有可学习参数的梯度
        optimizier.step()  # 根据计算出的梯度更新模型的参数。
        running_loss +=loss.item()  # loss.item() 将 PyTorch 张量形式的损失值转换为标准的 Python 数值   将当前批次的损失值累加到 running_loss 中。
        _,preds=torch.max(outputs,1)#_ 是 Python 中常用的 “占位符”，表示 “我们不关心这个值”。这里忽略了 “最大值本身”  preds 接收 “最大值的索引”，也就是每个样本的预测类别：[0, 1, 0]
        '''
       比如一个批次有 3 个样本，outputs 可能是： 
[[2.3, -1.1],  # 第1个样本：好香蕉分数2.3，坏香蕉分数-1.1
 [-0.5, 3.2],  # 第2个样本：好香蕉分数-0.5，坏香蕉分数3.2
 [1.8, 0.9]]   # 第3个样本：好香蕉分数1.8，坏香蕉分数0.9       
 
torch.max(数据, 维度) 的作用是：在指定维度上找最大值，并返回 “最大值” 和 “最大值所在的索引”。torch.max(outputs, 1) 返回每行（即每个样本）最大值及其对应的索引
  torch.max(outputs, 1) 会返回两个结果：

最大值组成的张量：[2.3, 3.2, 1.8]
最大值索引组成的张量：[0, 1, 0]


outputs 形状是 (batch_size, num_classes)  batch_size：一个批次中包含的样本数量（比如一次处理 32 张图片，batch_size=32）； num_classes：分类任务的类别总数（比如 2 分类任务，num_classes=2） 
其中每个 outputs[i] 是一个包含各个类别得分的向量。
形状为 (batch_size, num_classes) 的 outputs 是张量，
第 0 维（dim=0）：对应 batch_size（样本数量），表示 “有多少个样本”；
第 1 维（dim=1）：对应 num_classes（类别数量），表示 “每个样本有多少个类别分数”。
        '''
        correct+=torch.sum(preds==labels.data)#统计当前批次中正确预测的样本数量，并累加到 correct 中。
        #preds == labels.data 会生成一个布尔张量，其中 True 表示预测正确，False 表示预测错误。
        #torch.sum() 会计算这个布尔张量中 True 的数量（PyTorch 中 True 视为 1，False 视为 0），从而得到正确预测的样本数。
    print(f"Epoch{epoch+1},Loss:{running_loss:.4f},Acc:{correct.double()/len(train_dataset):.4f}") # 在每个 epoch 结束后，打印该 epoch 的总损失和准确率。
    #running_loss:.4f 将损失值格式化为小数点后四位。  :.4f 是 Python 中格式化浮点数的语法
    #冒号 : 是一个分隔符，它的左边是需要格式化的变量（这里是 running_loss），右边是对该变量的格式化规则（这里是 .4f）
    #correct：是一个整数张量（Tensor），记录了当前训练中预测正确的样本总数；  .double()：将correct的数据类型从整数（int）转换为双精度浮点数（double）
    #len(train_dataset)：获取训练集的总样本数量（整数）  
    #解析 {} 中的内容，将其视为一个 Python 表达式；执行这个表达式，得到计算结果；将结果转换为字符串，嵌入到最终的字符串中。
    
    
  #这个运行成功只表示你的模型在这次训练过程中学习了，但它并没有自动将训练好的模型保存到你的电脑里。  所以

torch.save(model.state_dict(),"banananet.pth")
#torch.save(): 这是 PyTorch 库中用于序列化（保存）Python 对象到磁盘的函数。它可以保存各种对象，包括张量、模型、优化器状态等。
#state_dict() 是 torch.nn.Module 类（所有 PyTorch 神经网络模块的基类）的一个方法。它返回一个 Python 字典，其中包含了模型所有可学习参数（即权重和偏置）的当前值。字典的键是参数的名称（例如，fc.weight, conv1.bias），值是对应的张量。
#.pth 或 .pt 是 PyTorch 模型文件常用的扩展名。