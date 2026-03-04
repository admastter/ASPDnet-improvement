import torch
import torch.nn as nn
import torch.nn.functional as F


# ========================
# 【新增】注意力蒸馏损失函数
# ========================

def spatial_attention_distillation_loss(student_spatial_attn, teacher_spatial_attn):
    """
    空间注意力蒸馏损失

    让学生学习教师的"哪里是物体"知识

    Args:
        student_spatial_attn: 学生的空间注意力图 [B, 1, H_s, W_s]
        teacher_spatial_attn: 教师的空间注意力图 [B, 1, H_t, W_t]

    Returns:
        loss: L2损失，衡量学生和教师空间注意力的差异

    注意: 
    - 教师的注意力图会被detach，防止梯度流向教师
    - 如果尺寸不同，会使用双线性插值对齐
    """
    # 【新增】维度验证
    if student_spatial_attn.dim() != 4 or teacher_spatial_attn.dim() != 4:
        raise ValueError(
            f"Spatial attention maps must be 4D tensors [B, 1, H, W]. "
            f"Got student: {student_spatial_attn.shape}, teacher: {teacher_spatial_attn.shape}"
        )

    if student_spatial_attn.size(1) != 1 or teacher_spatial_attn.size(1) != 1:
        raise ValueError(
            f"Spatial attention maps must have 1 channel. "
            f"Got student: {student_spatial_attn.size(1)}, teacher: {teacher_spatial_attn.size(1)}"
        )

    # 【关键】确保教师的注意力图不参与梯度计算
    teacher_spatial_attn = teacher_spatial_attn.detach()

    # 【对齐尺寸】如果学生和教师的空间注意力图尺寸不同，需要调整
    if student_spatial_attn.shape != teacher_spatial_attn.shape:
        # 将教师的注意力图调整到学生的尺寸
        teacher_spatial_attn = F.interpolate(
            teacher_spatial_attn,
            size=student_spatial_attn.shape[2:],  # (H_s, W_s)
            mode='bilinear',
            align_corners=False
        )

    # 计算L2损失（MSE Loss）
    loss = F.mse_loss(student_spatial_attn, teacher_spatial_attn)

    return loss


def channel_attention_distillation_loss(student_channel_attn, teacher_channel_attn):
    """
    通道注意力蒸馏损失

    让学生学习教师的特征选择机制

    Args:
        student_channel_attn: 学生的通道注意力图 [B, C_s, 1, 1]
        teacher_channel_attn: 教师的通道注意力图 [B, C_t, 1, 1]

    Returns:
        loss: L2损失，衡量学生和教师通道注意力的差异

    注意:
    - 教师的注意力图会被detach，防止梯度流向教师
    - 如果通道数不同，需要特殊处理（当前假设通道数相同）
    """
    # 【新增】维度验证
    if student_channel_attn.dim() != 4 or teacher_channel_attn.dim() != 4:
        raise ValueError(
            f"Channel attention maps must be 4D tensors [B, C, 1, 1]. "
            f"Got student: {student_channel_attn.shape}, teacher: {teacher_channel_attn.shape}"
        )

    if (student_channel_attn.size(2) != 1 or student_channel_attn.size(3) != 1 or
            teacher_channel_attn.size(2) != 1 or teacher_channel_attn.size(3) != 1):
        raise ValueError(
            f"Channel attention maps must have spatial dimensions [1, 1]. "
            f"Got student: {student_channel_attn.shape}, teacher: {teacher_channel_attn.shape}"
        )

    # 【关键】确保教师的注意力图不参与梯度计算
    teacher_channel_attn = teacher_channel_attn.detach()

    # 【新增】如果通道数不同，给出警告
    if student_channel_attn.shape[1] != teacher_channel_attn.shape[1]:
        print(f"Warning: Channel dimension mismatch! Student: {student_channel_attn.shape[1]}, "
              f"Teacher: {teacher_channel_attn.shape[1]}")
        # 在当前架构中，学生和教师的通道数都是512，所以不应该出现这种情况
        # 如果出现，可以考虑使用1x1卷积对齐或其他方法

    # 计算L2损失（MSE Loss）
    loss = F.mse_loss(student_channel_attn, teacher_channel_attn)

    return loss


# ========================
# 知識蒸餾包裝類
# ========================
class DistillWrapper(nn.Module):
    def __init__(self, student, teacher,
                 gt_weight=1.0,
                 count_weight=0.0,
                 kd_feat_weight=0.5,
                 kd_out_weight=0.5,
                 kd_spatial_attn_weight=0.3,
                 kd_channel_attn_weight=0.3):
        """
        知识蒸馏包装类，支持特征蒸馏和注意力蒸馏

        :param student: 學生模型 (MobileASPDNet)
        :param teacher: 教師模型 (任意已訓練好的密度估計網絡)
        :param gt_weight: GT 监督损失权重
        :param count_weight: 计数一致性损失权重
        :param kd_feat_weight: 特徵蒸餾損失的權重
        :param kd_out_weight: 輸出蒸餾損失的權重
        :param kd_spatial_attn_weight: 【新增】空间注意力蒸馏损失的权重（默认0.3）
        :param kd_channel_attn_weight: 【新增】通道注意力蒸馏损失的权重（默认0.3）

        注意: 新增的注意力蒸馏参数用于实现Attention Map Distillation
        """
        super(DistillWrapper, self).__init__()
        self.student = student
        self.teacher = teacher
        self.teacher.eval()  # 教師模型固定參數，不更新
        # self.uot_loss = UOTLoss(epsilon=0.05, n_iter=5, tau=0.5)
        for p in self.teacher.parameters():
            p.requires_grad = False

        # 【GT 与计数约束权重】
        if gt_weight < 0 or count_weight < 0:
            raise ValueError("GT/count weights must be non-negative")
        self.gt_weight = gt_weight
        self.count_weight = count_weight

        # 【原有权重】
        self.kd_feat_weight = kd_feat_weight
        self.kd_out_weight = kd_out_weight

        # 【新增权重】注意力蒸馏权重
        # 验证权重非负
        if kd_spatial_attn_weight < 0 or kd_channel_attn_weight < 0:
            raise ValueError("Attention distillation weights must be non-negative")

        self.kd_spatial_attn_weight = kd_spatial_attn_weight
        self.kd_channel_attn_weight = kd_channel_attn_weight

    def forward(self, x, gt_density=None):
        """
        前向传播，计算所有蒸馏损失

        【核心修改】新增注意力图蒸馏 (Attention Map Distillation)

        Args:
            x: 输入图像 [B, 3, H, W]
            gt_density: 真实密度图（可选）

        Returns:
            student_out: 学生模型输出
            total_loss: 总损失
            loss_dict: 包含所有损失分量的字典
        """
        # ====== 【修改】提取特征和注意力图 ======
        # 学生模型：提取输出、特征和注意力图
        student_out, student_feat, student_spatial_attn, student_channel_attn = \
            self.student(x, return_attention=True)

        # 教师模型：提取输出、特征和注意力图（不计算梯度）
        with torch.no_grad():
            teacher_out, teacher_feat, teacher_spatial_attn, teacher_channel_attn = \
                self.teacher(x, return_attention=True)

        # ====== 損失計算 ======
        loss_dict = {}

        # (1) GT監督損失 (只有在訓練時提供 gt_density 才會計算)
        if gt_density is not None:
            if gt_density.dim() == 3:
                gt_density = gt_density.unsqueeze(1)

            if gt_density.shape[2:] != student_out.shape[2:]:
                h_gt, w_gt = gt_density.shape[2], gt_density.shape[3]
                h_out, w_out = student_out.shape[2], student_out.shape[3]

                gt_density = F.adaptive_avg_pool2d(gt_density, (h_out, w_out))
                scale = (h_gt * w_gt) / (h_out * w_out)
                gt_density = gt_density * scale

            # 使用 sum 提高监督信号强度，避免输出塌缩
            loss_gt = F.mse_loss(student_out, gt_density, reduction='sum')
        else:
            loss_gt = torch.tensor(0.0, device=x.device)
        loss_dict['loss_gt'] = loss_gt

        # (2) 輸出蒸餾損失 (student 模仿 teacher 的輸出)
        # 將教師的輸出上採樣以匹配學生的輸出尺寸
        teacher_out_resized = F.interpolate(teacher_out, size=student_out.shape[2:], mode='bilinear',
                                            align_corners=False)
        loss_kd_out = F.mse_loss(student_out, teacher_out_resized.detach())
        loss_dict['loss_kd_out'] = loss_kd_out

        # (3) 特徵蒸餾損失 (對齊中間特徵)
        # 將教師的特徵圖上採樣以匹配學生的特徵圖尺寸 (教师原本是16*16，学生是32*32，这里把16*16上采样成为32*32)
        teacher_feat_resized = F.interpolate(teacher_feat, size=student_feat.shape[2:], mode='bilinear',
                                             align_corners=False)
        loss_kd_feat = F.mse_loss(student_feat, teacher_feat_resized.detach())

        # # 使用L2正则化后的特征进行蒸馏，12.26
        # s_feat_norm = F.normalize(student_feat, p=2, dim=1)
        # t_feat_norm = F.normalize(teacher_feat_resized.detach(), p=2, dim=1)
        # loss_kd_feat = F.mse_loss(s_feat_norm, t_feat_norm)

        loss_dict['loss_kd_feat'] = loss_kd_feat

        # 【新增】(4) 空间注意力蒸馏损失
        # 让学生学习教师的"哪里是物体"知识
        loss_kd_spatial_attn = spatial_attention_distillation_loss(
            student_spatial_attn, teacher_spatial_attn
        )
        loss_dict['loss_kd_spatial_attn'] = loss_kd_spatial_attn

        # 【新增】(5) 通道注意力蒸馏损失
        # 让学生学习教师的特征选择机制
        loss_kd_channel_attn = channel_attention_distillation_loss(
            student_channel_attn, teacher_channel_attn
        )
        loss_dict['loss_kd_channel_attn'] = loss_kd_channel_attn

        # 【新增】(6) 计数一致性损失，直接约束总人数，防止整体预测偏低
        if gt_density is not None and self.count_weight > 0:
            student_count = student_out.sum(dim=[1, 2, 3])
            gt_count = gt_density.sum(dim=[1, 2, 3])
            loss_count = F.l1_loss(student_count, gt_count)
        else:
            loss_count = torch.tensor(0.0, device=x.device)
        loss_dict['loss_count'] = loss_count

        # 【修改】總損失计算：加入输出蒸馏与计数约束
        # total_loss = GT监督 + 输出蒸馏 + 特征蒸馏 + 空间注意力蒸馏 + 通道注意力蒸馏 + 计数约束
        total_loss = (
                self.gt_weight * loss_gt +
                self.kd_out_weight * loss_kd_out +
                self.kd_feat_weight * loss_kd_feat +
                self.kd_spatial_attn_weight * loss_kd_spatial_attn +
                self.kd_channel_attn_weight * loss_kd_channel_attn +
                self.count_weight * loss_count
        )

        # 【新增】错误处理：检查NaN/Inf
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print("Warning: NaN or Inf detected in total_loss!")
            print(f"loss_gt: {loss_gt.item()}")
            print(f"loss_kd_out: {loss_kd_out.item()}")
            print(f"loss_kd_feat: {loss_kd_feat.item()}")
            print(f"loss_kd_spatial_attn: {loss_kd_spatial_attn.item()}")
            print(f"loss_kd_channel_attn: {loss_kd_channel_attn.item()}")
            print(f"loss_count: {loss_count.item()}")
            # 可以选择跳过这个batch或使用备用值
            # 这里我们记录警告但继续训练

        loss_dict['total_loss'] = total_loss

        return student_out, total_loss, loss_dict