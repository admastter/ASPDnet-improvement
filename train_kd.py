import sys
import os
import json
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from knowledge_distill import DistillWrapper  # 知识蒸馏包装类
from model_kd import MobileASPDNet  # 学生模型
from teacher_model import TeacherModel  # 教师模型
import dataset
from utils import save_checkpoint

# ========================
# 训练参数
# ========================
parser = argparse.ArgumentParser(description='PyTorch Knowledge Distillation Training')
parser.add_argument('--train_json', metavar='TRAIN', default="SC_train.json",
                    help='Path to train json')
parser.add_argument('--test_json', metavar='TEST', default="SC_test.json",
                    help='Path to test json')
parser.add_argument('--pre', '-p', metavar='PRETRAINED', type=str,
                    help='Path to the pretrained model')
parser.add_argument('--gpu', metavar='GPU', default=0, type=str,
                    help='GPU id to use.')
parser.add_argument('--task', metavar='TASK', default='distillation_task', type=str,
                    help='Task name to save checkpoints')
parser.add_argument('--gt_weight', type=float, default=1.0,
                    help='GT supervision loss weight')
parser.add_argument('--count_weight', type=float, default=0.1,
                    help='Count consistency loss weight')
parser.add_argument('--kd_feat_weight', type=float, default=0.4,
                    help='Feature distillation loss weight')
parser.add_argument('--kd_out_weight', type=float, default=0.1,
                    help='Output distillation loss weight')
parser.add_argument('--kd_spatial_weight', type=float, default=0.2,
                    help='Spatial attention distillation loss weight')
parser.add_argument('--kd_channel_weight', type=float, default=0.3,
                    help='Channel attention distillation loss weight')
parser.add_argument('--kd_warmup', type=int, default=5,
                    help='Epochs to disable KD at the beginning')
parser.add_argument('--kd_ramp', type=int, default=5,
                    help='Epochs to linearly ramp KD weights')
parser.add_argument('--kd_scale', type=float, default=1.0,
                    help='Global scale for KD weights')
args = parser.parse_args()

# ========================
# 初始化参数
# ========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
args.original_lr = 2e-4
args.lr = args.original_lr
args.batch_size = 4
args.momentum = 0.9
args.decay = 5e-4
# args.decay = 1e-3  # 发现模型有过拟合的倾向，所以把weightdecay再次增大
args.start_epoch = 0
args.epochs = 100
# args.steps = [-1, 1, 100, 350]  # 原始的学习率调度策略的变更epoch
args.steps = [20, 40, 60, 80]   # 学习率更新的epoch被更改为如下
args.scales = [0.5, 0.5, 0.5, 0.1]
# args.scales = [1, 1, 1, 1]  # 学习率不衰减版本
args.workers = 10
args.seed = time.time()
args.print_freq = 100

torch.cuda.manual_seed(args.seed)
args.gpu = '0'
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

# ========================
# 数据加载
# ========================
with open(args.train_json, 'r') as f:
    train_list = json.load(f)
with open(args.test_json, 'r') as f:
    val_list = json.load(f)

# ========================
# 模型初始化
# ========================
# In train_kd.py

# After: Load the newly trained, high-performance teacher model
# teacher_weights_path = 'teacher_resnet50model_best_with_2.633MAE.pth.tar'  # Or the full path to the file
teacher_weights_path = 'teacher_dilation_avgpoolmodel_best_with_2.805MAE.pth.tar'  # Or the full path to the file

print(f"Loading fully trained teacher model from: {teacher_weights_path}")
teacher = TeacherModel(pretrained=False)  # pretrained=False, as we are loading a full local checkpoint

# Load the state_dict from the saved checkpoint
checkpoint = torch.load(teacher_weights_path, map_location=torch.device('cpu'))
teacher.load_state_dict(checkpoint['state_dict'])

teacher = teacher.to(device)

student = MobileASPDNet(load_weights=True)  # 学生模型
student.to(device)

# model = DistillWrapper(student, teacher, kd_feat_weight=0.3, kd_out_weight=0.7)
model = DistillWrapper(
    student, teacher,
    gt_weight=args.gt_weight,
    count_weight=args.count_weight,
    kd_feat_weight=args.kd_feat_weight,
    kd_out_weight=args.kd_out_weight,
    kd_spatial_attn_weight=args.kd_spatial_weight,  # 【新增】
    kd_channel_attn_weight=args.kd_channel_weight   # 【新增】
)
# 直接删除输出蒸馏部分效果好了很多，不知道什么原因。
model.to(device)

# ========================
# 优化器
# ========================
optimizer = optim.SGD(model.student.parameters(), lr=args.lr,
                      momentum=args.momentum, weight_decay=args.decay)

if args.pre:
    if os.path.isfile(args.pre):
        print(f"=> loading checkpoint '{args.pre}'")
        checkpoint = torch.load(args.pre)
        args.start_epoch = checkpoint['epoch']
        model.student.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        print(f"=> loaded checkpoint '{args.pre}' (epoch {checkpoint['epoch']})")
    else:
        print(f"=> no checkpoint found at '{args.pre}'")

# ========================
# 调整学习率
# ========================

def adjust_learning_rate(optimizer, epoch):
    args.lr = args.original_lr
    for i, step in enumerate(args.steps):
        if epoch >= step:
            args.lr *= args.scales[i] if i < len(args.scales) else 1
        else:
            break
    for param_group in optimizer.param_groups:
        param_group['lr'] = args.lr


def apply_kd_schedule(model, epoch):
    if args.kd_warmup > 0 and epoch < args.kd_warmup:
        scale = 0.0
    else:
        if args.kd_ramp > 0:
            scale = min(1.0, (epoch - args.kd_warmup + 1) / args.kd_ramp)
        else:
            scale = 1.0

    scale *= args.kd_scale

    model.kd_feat_weight = args.kd_feat_weight * scale
    model.kd_out_weight = args.kd_out_weight * scale
    model.kd_spatial_attn_weight = args.kd_spatial_weight * scale
    model.kd_channel_attn_weight = args.kd_channel_weight * scale
    model.gt_weight = args.gt_weight
    model.count_weight = args.count_weight

    return scale

# ========================
# 训练函数
# ========================
def train(train_list, model, optimizer, epoch):
    # 只训练学生，教师保持 eval，避免 BN 统计量被更新
    model.student.train()
    model.teacher.eval()
    train_loader = torch.utils.data.DataLoader(
        dataset.listDataset(train_list,
                            shuffle=True,
                            transform=transforms.Compose([
                                transforms.ToTensor(),
                                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                     std=[0.229, 0.224, 0.225]),
                            ]),
                            train=True,
                            batch_size=args.batch_size,
                            num_workers=args.workers),
        batch_size=args.batch_size)

    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    rmse_meter = AverageMeter()
    loss_gt_meter = AverageMeter()
    loss_kd_out_meter = AverageMeter()
    loss_kd_feat_meter = AverageMeter()
    loss_kd_spatial_meter = AverageMeter()
    loss_kd_channel_meter = AverageMeter()
    loss_count_meter = AverageMeter()

    end = time.time()
    for i, (img, gt_density) in enumerate(train_loader):
        data_time.update(time.time() - end)

        # 🔑 强制转换为 float32，避免 dtype 不一致
        img = img.to(device).float()
        gt_density = gt_density.to(device).float()

        optimizer.zero_grad()
        # 【修改 1】：接收模型返回的预测输出 student_out
        student_out, loss, loss_dict = model(img, gt_density)
        loss.backward()
        # 防止首批次大梯度把输出压死
        torch.nn.utils.clip_grad_norm_(model.student.parameters(), max_norm=10)
        optimizer.step()

        losses.update(loss.item(), img.size(0))
        # 计数 RMSE（按 batch）
        pred_counts = student_out.detach().sum(dim=[1, 2, 3])
        if gt_density.dim() == 3:
            gt_counts = gt_density.sum(dim=[1, 2])
        else:
            gt_counts = gt_density.sum(dim=[1, 2, 3])
        rmse = torch.sqrt(torch.mean((pred_counts - gt_counts) ** 2)).item()
        rmse_meter.update(rmse, img.size(0))
        if isinstance(loss_dict, dict):
            if 'loss_gt' in loss_dict:
                loss_gt_meter.update(loss_dict['loss_gt'].item(), img.size(0))
            if 'loss_kd_out' in loss_dict:
                loss_kd_out_meter.update(loss_dict['loss_kd_out'].item(), img.size(0))
            if 'loss_kd_feat' in loss_dict:
                loss_kd_feat_meter.update(loss_dict['loss_kd_feat'].item(), img.size(0))
            if 'loss_kd_spatial_attn' in loss_dict:
                loss_kd_spatial_meter.update(loss_dict['loss_kd_spatial_attn'].item(), img.size(0))
            if 'loss_kd_channel_attn' in loss_dict:
                loss_kd_channel_meter.update(loss_dict['loss_kd_channel_attn'].item(), img.size(0))
            if 'loss_count' in loss_dict:
                loss_count_meter.update(loss_dict['loss_count'].item(), img.size(0))
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            # 【修改 2】：计算当前 batch 每张图像的平均预测人数和真实人数
            # 使用 img.size(0) 动态获取当前 batch 的实际大小，防止最后一个 batch 报错
            pred_count = student_out.data.sum().item() / img.size(0)
            gt_count = gt_density.data.sum().item() / img.size(0)

            print(f'Epoch: [{epoch}][{i}/{len(train_loader)}]\t'
                  f'Learning rate: [{args.lr}]\t'
                  # f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  # f'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                  f'Loss {losses.val:.4f} ({losses.avg:.4f})\t'
                  f'RMSE {rmse_meter.val:.2f} ({rmse_meter.avg:.2f})\t'
                  f'GT {loss_gt_meter.avg:.4f} KDf {loss_kd_feat_meter.avg:.4f} '
                  f'KDs {loss_kd_spatial_meter.avg:.4f} KDc {loss_kd_channel_meter.avg:.4f} '
                  f'KDo {loss_kd_out_meter.avg:.4f} Cnt {loss_count_meter.avg:.2f}\t'
                  f'Pred: {pred_count:.1f} / GT: {gt_count:.1f}')

# ========================
# 验证函数
# ========================
def validate(val_list, model):
    model.student.eval()
    val_loader = torch.utils.data.DataLoader(
        dataset.listDataset(val_list,
                            shuffle=False,
                            transform=transforms.Compose([
                                transforms.ToTensor(),
                                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                     std=[0.229, 0.224, 0.225]),
                            ]),
                            train=False),
        batch_size=args.batch_size)

    mae = 0
    total_se = 0.0
    total_n = 0
    with torch.no_grad():
        for img, gt_density in val_loader:
            # 🔑 同样强制转 float32
            img = img.to(device).float()
            gt_density = gt_density.to(device).float()

            # 验证阶段不需要教师前向，直接跑学生即可
            student_out = model.student(img)
            mae += abs(student_out.sum().item() - gt_density.sum().item())
            pred_counts = student_out.detach().sum(dim=[1, 2, 3])
            if gt_density.dim() == 3:
                gt_counts = gt_density.sum(dim=[1, 2])
            else:
                gt_counts = gt_density.sum(dim=[1, 2, 3])
            total_se += torch.sum((pred_counts - gt_counts) ** 2).item()
            total_n += img.size(0)

    mae = mae / len(val_list)
    rmse = (total_se / total_n) ** 0.5 if total_n > 0 else 0.0
    print(f' * MAE {mae:.3f} RMSE {rmse:.3f}')
    return mae

# ========================
# 主训练循环
# ========================
def main():
    best_prec1 = 1e6

    for epoch in range(args.start_epoch, args.epochs):
        adjust_learning_rate(optimizer, epoch)
        kd_scale = apply_kd_schedule(model, epoch)
        print(f'KD scale: {kd_scale:.2f}')

        train(train_list, model, optimizer, epoch)
        prec1 = validate(val_list, model)

        is_best = prec1 < best_prec1
        best_prec1 = min(prec1, best_prec1)

        print(f' * Best MAE {best_prec1:.3f}')
        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict': model.student.state_dict(),
            'best_prec1': best_prec1,
            'optimizer': optimizer.state_dict(),
        }, is_best, args.task)

# ========================
# 平均计数器类
# ========================
class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

if __name__ == '__main__':
    main()
