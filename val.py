#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
该脚本完成：
1. 加载预训练好的 ASPDNet 模型
2. 遍历验证集图像，进行前向推理，生成密度图
3. 统计并累加预测与真实的目标数，计算 MAE 与 RMSE
4. 在窗口中可视化每张图的预测计数
"""

import os                                              # 用于文件和环境变量操作
import glob                                            # 用于批量查找文件路径
import json                                            # （可选）如果需要读写 JSON
import time                                            # （可选）如果需要计时
import h5py                                            # 读取 .h5 格式的 ground-truth
import numpy as np                                     # 数值运算
import torch                                           # PyTorch 主库
import cv2                                             # OpenCV，用于图像可视化
import scipy                                           # （可选）如果需要额外的 SciPy 功能
# from scipy.ndimage.filters import gaussian_filter     # 旧版 API，已弃用
from scipy.ndimage import gaussian_filter              # 建议改用此行
from PIL import Image                                  # 用于读取图像
import torchvision.transforms as transforms            # 图像预处理
from model import ASPDNet                              # 自定义模型定义
print("当前工作目录：", os.getcwd())
print("当前目录下文件：", os.listdir('.'))
# 指定可见 GPU
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

# 定义数据根目录
root = './data/'

# 验证集图像文件夹路径
FJ_test = os.path.join(root, 'FJ/val_data', 'images')
SC_test = os.path.join(root, 'SC/val_data', 'images')

# 将所有验证集的 .jpg 路径收集到列表
path_sets = [FJ_test, SC_test]
img_paths = []
for path in path_sets:                                 # 遍历每个子文件夹
    for img_path in glob.glob(os.path.join(path, '*.jpg')):
        img_paths.append(img_path)                     # 将找到的每个 .jpg 添加进列表

# 定义图像预处理：转 Tensor 并归一化
transform = transforms.Compose([
    transforms.ToTensor(),                            # 将 H×W×C in [0,255] 转为 C×H×W in [0.0,1.0]
    transforms.Normalize(mean=[0.485, 0.456, 0.406],  # 按 ImageNet 均值标准差归一化
                         std=[0.229, 0.224, 0.225]),
])

# 初始化模型并移动到 GPU
model = ASPDNet()
model = model.cuda()

# 加载 checkpoint
checkpoint_path = './task_model_best.pth.tar'
if not os.path.exists(checkpoint_path):
    raise FileNotFoundError(f"无法找到模型文件：{checkpoint_path}，请确认路径或文件名是否正确。")
checkpoint = torch.load(checkpoint_path)              # 加载包含 'state_dict' 的字典
model.load_state_dict(checkpoint['state_dict'])        # 注入模型权重

# 切换到评估模式（关闭 dropout, batchnorm 等）
model.eval()

# 初始化误差累计器
mae = 0.0
mse = 0.0

# 遍历所有验证图像进行推理
for img_path in img_paths:
    # 分离文件夹路径与文件名
    file_dir, filename = os.path.split(img_path)

    # 加载并预处理图像
    img_pil = Image.open(img_path).convert('RGB')      # 用 PIL 读取 .jpg
    img_tensor = transform(img_pil).cuda()             # 预处理并移动到 GPU

    # 读取对应的 ground-truth 密度图 (.h5)
    gt_path = img_path.replace('.jpg', '.h5')\
                      .replace('images', 'ground_truth')
    with h5py.File(gt_path, 'r') as gt_file:
        groundtruth = np.asarray(gt_file['density'])   # 提取密度矩阵
    gt_count = groundtruth.sum()                      # 真实目标总数

    # 前向推理，得到预测密度图
    with torch.no_grad():
        output = model(img_tensor.unsqueeze(0))        # 加 batch 维度
    pred_density = output.squeeze().cpu().numpy()      # 转回 NumPy
    pred_count = pred_density.sum()                   # 预测目标总数

    # 累加 MAE 与 MSE
    mae += abs(pred_count - gt_count)
    mse += (pred_count - gt_count) ** 2

    # 可视化：在原图上叠加预测计数
    display = cv2.imread(img_path)                     # 用 OpenCV 读彩色图
    cv2.putText(display,
                f"Count: {pred_count:.2f}",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2)
    cv2.imshow('Frame and Results', display)           # 弹窗展示结果
    cv2.waitKey(800)                                   # 每帧停留 800 ms

# 计算最终指标：MAE 与 RMSE
num_images = len(img_paths)
mae /= num_images
rmse = np.sqrt(mse / num_images)

print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")

cv2.destroyAllWindows()                               # 关闭所有 OpenCV 窗口
