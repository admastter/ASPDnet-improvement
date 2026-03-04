# train_teacher.py
# 下采样倍率更改修复版：使用 Adaptive AvgPool 防止稀疏点丢失，解决 Dead ReLU 问题

import sys
import os
import warnings
import argparse
import json
import time
import torch
import torch.nn as nn
from torchvision import transforms
import torch.nn.functional as F
from teacher_model import TeacherModel
from utils import save_checkpoint
import dataset

# --- Argument Parser ---
parser = argparse.ArgumentParser(description='PyTorch Teacher Model Training for Crowd Counting')
parser.add_argument('--train_json', metavar='TRAIN', default="SC_train.json",
                    help='path to train json')
parser.add_argument('--test_json', metavar='TEST', default="SC_test.json",
                    help='path to test json')
parser.add_argument('--pre', '-p', metavar='PRETRAINED', type=str,
                    help='path to the pretrained model checkpoint')
parser.add_argument('--gpu', metavar='GPU', default='0', type=str,
                    help='GPU id to use.')
parser.add_argument('--task', metavar='TASK', default='teacher_dilation_avgpool', type=str,
                    help='task name for saving checkpoints')


class AverageMeter(object):
    """Computes and stores the average and current value"""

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


def adjust_learning_rate(optimizer, epoch, args):
    """Sets the learning rate according to the schedule"""
    args.lr = args.original_lr
    for i in range(len(args.steps)):
        scale = args.scales[i] if i < len(args.scales) else 1
        if epoch >= args.steps[i]:
            args.lr = args.lr * scale
            if epoch == args.steps[i]:
                break
        else:
            break
    for param_group in optimizer.param_groups:
        param_group['lr'] = args.lr


def train(train_list, model, criterion, optimizer, epoch, args):
    losses = AverageMeter()
    batch_time = AverageMeter()
    data_time = AverageMeter()

    train_loader = torch.utils.data.DataLoader(
        dataset.listDataset(train_list,
                            shuffle=True,
                            transform=transforms.Compose([
                                transforms.ToTensor(),
                                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                     std=[0.229, 0.224, 0.225]),
                            ]),
                            train=True,
                            seen=0,
                            batch_size=args.batch_size,
                            num_workers=args.workers),
        batch_size=args.batch_size)

    print(f'epoch {epoch}, processed {epoch * len(train_loader.dataset)} samples, lr {args.lr:.10f}')

    model.train()
    end = time.time()

    for i, (img, target) in enumerate(train_loader):
        data_time.update(time.time() - end)

        img = img.cuda()
        # 将 target 从 [B, H, W] 变为 [B, 1, H, W]
        target = target.type(torch.FloatTensor).unsqueeze(1).cuda()

        # 模型输出 (H/8, W/8)
        output = model(img)

        # -----------------------------------------------------------
        # 【关键修复】: 使用平均池化下采样 GT，防止丢失细小的人头
        # -----------------------------------------------------------

        h_gt, w_gt = target.shape[2], target.shape[3]
        h_out, w_out = output.shape[2], output.shape[3]

        # 1. 使用自适应平均池化 (Adaptive Avg Pool)
        # 区别：Bilinear 插值只看采样点，容易漏掉像素；
        #      AvgPool 会计算区域内的平均值，保留所有信息。
        target_down = F.adaptive_avg_pool2d(target, (h_out, w_out))

        # 2. 保持总人数守恒 (Population Conservation)
        # AvgPool 算的是密度平均值，导致总和变小。
        # 必须乘以面积缩放比例来恢复总人数。
        density_scale_factor = (h_gt * w_gt) / (h_out * w_out)
        target_down = target_down * density_scale_factor

        # 3. 计算 Loss
        loss = criterion(output, target_down)

        # -----------------------------------------------------------

        losses.update(loss.item(), img.size(0))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10)
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            # 监控逻辑：
            # Pred: 模型直接输出的总和
            pred_count = output.data.sum().item() / args.batch_size
            # GT: 原始高清 Target 的总和 (作为绝对参考)
            gt_count = target.data.sum().item() / args.batch_size

            print(f'Epoch: [{epoch}][{i}/{len(train_loader)}]\t'
                  f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  f'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                  f'Loss {losses.val:.4f} ({losses.avg:.4f})\t'
                  f'Pred: {pred_count:.1f} / GT: {gt_count:.1f}')


def validate(val_list, model, criterion, args):
    print('begin test')
    test_loader = torch.utils.data.DataLoader(
        dataset.listDataset(val_list,
                            shuffle=False,
                            transform=transforms.Compose([
                                transforms.ToTensor(),
                                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                     std=[0.229, 0.224, 0.225]),
                            ]), train=False),
        batch_size=args.batch_size)

    model.eval()
    mae = 0

    with torch.no_grad():
        for i, (img, target) in enumerate(test_loader):
            img = img.cuda()
            target = target.type(torch.FloatTensor).cuda()

            output = model(img)

            # MAE 计算：
            # 由于我们在 train 中强制 output 拟合了总人数守恒的 target_down
            # 所以这里直接求和 output 即可代表人数，无需再做处理
            mae += abs(output.data.sum() - target.sum())

    mae = mae / len(val_list)
    print(f' * MAE {mae:.3f}')

    return mae


def main():
    global args, best_prec1
    best_prec1 = 1e6
    args = parser.parse_args()

    # --- Hyperparameters ---
    args.original_lr = 1e-4
    args.lr = 1e-4
    args.batch_size = 4
    args.decay = 1e-4
    args.start_epoch = 0
    args.epochs = 100
    args.workers = 10
    args.seed = int(time.time())
    args.print_freq = 100
    args.momentum = 0.9

    # 学习率调整策略
    args.steps = [30, 60, 90]
    args.scales = [0.1, 0.1, 0.1]

    with open(args.train_json, 'r') as outfile:
        train_list = json.load(outfile)
    with open(args.test_json, 'r') as outfile:
        val_list = json.load(outfile)

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    print("=> creating model 'TeacherModel' with ImageNet pretrained backbone")
    # 确保 teacher_model.py 已经应用了 replace_stride_with_dilation
    model = TeacherModel(pretrained=True)

    if torch.cuda.is_available():
        model = model.cuda()

    criterion = nn.MSELoss(reduction='sum')
    if torch.cuda.is_available():
        criterion = criterion.cuda()

    optimizer = torch.optim.SGD(model.parameters(),
                                lr=args.lr, weight_decay=args.decay, momentum=args.momentum)

    if args.pre:
        if os.path.isfile(args.pre):
            print(f"=> loading checkpoint '{args.pre}' to resume training")
            checkpoint = torch.load(args.pre)
            args.start_epoch = checkpoint['epoch']
            best_prec1 = checkpoint['best_prec1']
            model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            print(f"=> loaded checkpoint '{args.pre}' (epoch {checkpoint['epoch']})")
        else:
            print(f"=> no checkpoint found at '{args.pre}'")

    for epoch in range(args.start_epoch, args.epochs):
        adjust_learning_rate(optimizer, epoch, args)
        train(train_list, model, criterion, optimizer, epoch, args)
        prec1 = validate(val_list, model, criterion, args)

        is_best = prec1 < best_prec1
        best_prec1 = min(prec1, best_prec1)

        print(f' * best MAE {best_prec1:.3f}')

        save_checkpoint({
            'epoch': epoch + 1,
            'arch': 'TeacherModel_Resnet50',
            'state_dict': model.state_dict(),
            'best_prec1': best_prec1,
            'optimizer': optimizer.state_dict(),
        }, is_best, args.task)


if __name__ == '__main__':
    main()
