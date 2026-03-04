import os
import argparse
import json
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image

# --- 导入你的模型和数据集 ---
from teacher_model import TeacherModel
import dataset

# 设置命令行参数
parser = argparse.ArgumentParser(description='Visualize Crowd Counting Density Maps')
parser.add_argument('--test_json', default="SC_test.json", help='path to test json')

# 默认加载的模型路径
parser.add_argument('--checkpoint', '-c', type=str,
                    default='teacher_dilation_avgpoolmodel_best_with_2.805MAE.pth.tar',
                    help='path to the trained model checkpoint (.pth)')

parser.add_argument('--output_dir', default='./vis_results', help='directory to save visualization results')
parser.add_argument('--count', type=int, default=10, help='number of images to visualize')
parser.add_argument('--gpu', default='0', type=str, help='GPU id to use')

# 对应训练时的均值和方差，用于反归一化
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def denormalize(tensor):
    """
    将标准化的 Tensor (C, H, W) 转换回 Numpy 图片 (H, W, C)
    """
    tensor = tensor.clone()
    for t, m, s in zip(tensor, MEAN, STD):
        t.mul_(s).add_(m)

    img = tensor.permute(1, 2, 0).cpu().numpy()
    img = np.clip(img, 0, 1)  # 限制在 0-1 之间
    return img


def main():
    args = parser.parse_args()

    # 1. 环境设置
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 2. 加载模型
    print(f"=> Loading model from '{args.checkpoint}'")

    if not os.path.isfile(args.checkpoint):
        print(f"Error: Model file '{args.checkpoint}' not found!")
        return

    model = TeacherModel(pretrained=False)  # 推理时不需要下载预训练权重
    model = model.to(device)

    checkpoint = torch.load(args.checkpoint)
    # 处理 'module.' 前缀 (兼容多卡训练保存的权重)
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v

    model.load_state_dict(new_state_dict)
    print(f"=> Loaded checkpoint '{args.checkpoint}' (Epoch: {checkpoint.get('epoch', 'Unknown')})")

    model.eval()

    # 3. 加载数据
    with open(args.test_json, 'r') as outfile:
        val_list = json.load(outfile)

    test_loader = torch.utils.data.DataLoader(
        dataset.listDataset(val_list,
                            shuffle=False,
                            transform=transforms.Compose([
                                transforms.ToTensor(),
                                transforms.Normalize(mean=MEAN, std=STD),
                            ]),
                            train=False),
        batch_size=1)

    print(f"=> Visualizing {args.count} images...")

    # 4. 推理与绘图
    with torch.no_grad():
        for i, (img, target) in enumerate(test_loader):
            if i >= args.count:
                break

            img = img.to(device)
            target = target.type(torch.FloatTensor).to(device)

            # --- 模型前向传播 ---
            output = model(img)

            # --- 处理尺寸差异 ---
            h_in, w_in = img.shape[2], img.shape[3]

            # 使用 bicubic 插值，比 bilinear 更平滑
            pred_density = F.interpolate(output, size=(h_in, w_in), mode='bicubic', align_corners=False)
            pred_density = F.relu(pred_density)  # 确保无负数

            # --- 计算人数 (保持数值准确性) ---
            gt_count = target.sum().item()
            pred_count = output.sum().item()

            # --- 准备绘图数据 ---
            vis_img = denormalize(img[0])  # (H, W, 3)
            vis_gt = target[0].cpu().numpy()  # (H, W)

            # --- 【核心修改】可视化增强处理 (温和版) ---
            raw_pred_map = pred_density[0, 0].cpu().numpy()

            # 1. 归一化到 0-1
            map_min, map_max = raw_pred_map.min(), raw_pred_map.max()
            if map_max - map_min > 0:
                norm_pred_map = (raw_pred_map - map_min) / (map_max - map_min)
            else:
                norm_pred_map = raw_pred_map

            # 2. Gamma 矫正
            # 这里的 1.5 是关键修改：
            # Gamma = 1.0 (原图) -> 粘连严重
            # Gamma = 1.5 (微调) -> 稍微压暗背景，保留人头主体，过度更柔和
            # Gamma = 4.0 (之前的) -> 太狠了，除了最亮的地方全黑了
            gamma = 1.5
            vis_pred_sharpened = np.power(norm_pred_map, gamma)

            # 3. 移除了硬阈值过滤 (vis_pred_sharpened < 0.01 = 0)
            # 这样就不会出现突然的黑色断层，画面更连续

            # 5. 绘制 Matplotlib 图
            fig, ax = plt.subplots(1, 3, figsize=(18, 6))

            # 原图
            ax[0].imshow(vis_img)
            ax[0].set_title(f"Original Image\nScene {i}")
            ax[0].axis('off')

            # GT
            ax[1].imshow(vis_gt, cmap='jet')
            ax[1].set_title(f"Ground Truth\nCount: {gt_count:.2f}")
            ax[1].axis('off')

            # Prediction (使用增强后的图进行显示)
            ax[2].imshow(vis_pred_sharpened, cmap='jet')
            # 标题改为 Soft Sharpened 提示你这是轻度处理
            ax[2].set_title(f"Prediction (Soft Sharpened)\nCount: {pred_count:.2f}")
            ax[2].axis('off')

            plt.tight_layout()

            # 保存图片
            save_path = os.path.join(args.output_dir, f'result_{i}_gt{gt_count:.0f}_pred{pred_count:.0f}.png')
            plt.savefig(save_path)
            plt.close()

            print(f"Saved {save_path}")

    print(f"Done! Check the '{args.output_dir}' folder.")


if __name__ == '__main__':
    main()
