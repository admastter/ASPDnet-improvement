import os
import argparse
import json
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image

# --- 导入学生模型和数据集 ---
from model_kd import MobileASPDNet
import dataset

# 设置命令行参数
parser = argparse.ArgumentParser(description='Visualize Student Model Density Maps')
parser.add_argument('--test_json', default="SC_test.json", help='path to test json')

# 默认加载学生模型的最佳权重路径
parser.add_argument('--checkpoint', '-c', type=str,
                    default='distillation_taskcheckpoint.pth.tar',
                    help='path to the trained student model checkpoint (.pth)')

parser.add_argument('--output_dir', default='./vis_student_results', help='directory to save visualization results')
parser.add_argument('--count', type=int, default=15, help='number of images to visualize')
parser.add_argument('--gpu', default='0', type=str, help='GPU id to use')

# 对应训练时的均值和方差
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def denormalize(tensor):
    """ 将标准化的 Tensor 转换回 Numpy 图片用于显示 """
    tensor = tensor.clone()
    for t, m, s in zip(tensor, MEAN, STD):
        t.mul_(s).add_(m)
    img = tensor.permute(1, 2, 0).cpu().numpy()
    img = np.clip(img, 0, 1)
    return img


def main():
    args = parser.parse_args()

    # 1. 环境设置
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 2. 加载学生模型
    print(f"=> Loading student model from '{args.checkpoint}'")
    model = MobileASPDNet(load_weights=False)  # 仅结构，权重手动加载
    model = model.to(device)

    if not os.path.isfile(args.checkpoint):
        print(f"Error: Checkpoint '{args.checkpoint}' not found!")
        return

    checkpoint = torch.load(args.checkpoint, map_location=device)
    state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint

    # 兼容处理分布式训练的 'module.' 前缀
    new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict)
    model.eval()

    # 3. 数据加载
    with open(args.test_json, 'r') as f:
        val_list = json.load(f)

    test_loader = torch.utils.data.DataLoader(
        dataset.listDataset(val_list,
                            shuffle=False,
                            transform=transforms.Compose([
                                transforms.ToTensor(),
                                transforms.Normalize(mean=MEAN, std=STD),
                            ]), train=False),
        batch_size=1)

    # 4. 推理与可视化
    with torch.no_grad():
        for i, (img, target) in enumerate(test_loader):
            if i >= args.count: break

            img = img.to(device).float()
            target = target.type(torch.FloatTensor).to(device)

            # 学生模型前向传播
            output = model(img)

            # 尺寸对齐与增强处理
            h_in, w_in = img.shape[2], img.shape[3]
            # 使用 bicubic 插值恢复到原图尺寸
            pred_density = F.interpolate(output, size=(h_in, w_in), mode='bicubic', align_corners=False)
            pred_density = F.relu(pred_density)

            # 计算总人数
            gt_count = target.sum().item()
            pred_count = output.sum().item()

            # 准备绘图数据
            vis_img = denormalize(img[0])
            vis_gt = target[0].cpu().numpy()
            raw_pred_map = pred_density[0, 0].cpu().numpy()

            # 归一化与温和的 Gamma 矫正 (1.5)
            map_max = raw_pred_map.max()
            norm_pred_map = raw_pred_map / (map_max + 1e-6)
            vis_pred_sharpened = np.power(norm_pred_map, 1.5)

            # 5. 绘图
            fig, ax = plt.subplots(1, 3, figsize=(18, 6))
            ax[0].imshow(vis_img)
            ax[0].set_title(f"Original (Student)\nScene {i}")
            ax[0].axis('off')

            ax[1].imshow(vis_gt, cmap='jet')
            ax[1].set_title(f"Ground Truth\nCount: {gt_count:.2f}")
            ax[1].axis('off')

            ax[2].imshow(vis_pred_sharpened, cmap='jet')
            ax[2].set_title(f"Student Prediction\nCount: {pred_count:.2f}")
            ax[2].axis('off')

            plt.tight_layout()
            save_path = os.path.join(args.output_dir, f'student_res_{i}_gt{gt_count:.0f}_pred{pred_count:.0f}.png')
            plt.savefig(save_path)
            plt.close()
            print(f"Saved: {save_path}")

    print(f"Visualization completed! Results saved in '{args.output_dir}'")


if __name__ == '__main__':
    main()
