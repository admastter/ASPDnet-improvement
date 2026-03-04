from torch.autograd import Variable
import torch
from torch import nn
import numpy as np


class DeformConv2D(nn.Module):
    def __init__(self, inc, outc, kernel_size=3, padding=1, bias=None):
        super(DeformConv2D, self).__init__()
        self.kernel_size = kernel_size
        self.padding = padding
        self.zero_padding = nn.ZeroPad2d(padding)
        self.conv_kernel = nn.Conv2d(inc, outc, kernel_size=kernel_size, stride=kernel_size, bias=bias)

    def forward(self, x, offset):
        # --- 鲁棒性增强 1: 异常值拦截 ---
        # 如果 offset 包含 NaN 或 Inf（通常由 UOT Loss 不稳定引起），将其重置为 0，防止触发 CUDA Assert
        if not torch.isfinite(offset).all():
            offset = torch.nan_to_num(offset, nan=0.0, posinf=0.0, neginf=0.0)

        dtype = offset.dtype
        device = offset.device
        ks = self.kernel_size
        N = offset.size(1) // 2

        # 调整 offset 顺序 [x1, y1, x2, y2...]
        offsets_index = torch.cat([torch.arange(0, 2 * N, 2, device=device),
                                   torch.arange(1, 2 * N + 1, 2, device=device)], dim=0).long()
        offsets_index = offsets_index.unsqueeze(dim=0).unsqueeze(dim=-1).unsqueeze(dim=-1).expand(*offset.size())
        offset = torch.gather(offset, dim=1, index=offsets_index)

        if self.padding:
            x = self.zero_padding(x)

        # 获取坐标 p
        p = self._get_p(offset, dtype, device)

        # 变换维度 (b, h, w, 2N)
        p = p.contiguous().permute(0, 2, 3, 1)

        # --- 鲁棒性增强 2: 坐标越界保护 ---
        # 使用 floor 前先 detach，确保辅助变量不参与不必要的梯度计算
        q_lt = p.detach().floor()
        q_rb = q_lt + 1

        # 严格限制坐标范围在图像边界内 [0, H-1] 和 [0, W-1]
        h_max, w_max = x.size(2) - 1, x.size(3) - 1
        q_lt = torch.cat([torch.clamp(q_lt[..., :N], 0, h_max), torch.clamp(q_lt[..., N:], 0, w_max)], dim=-1).long()
        q_rb = torch.cat([torch.clamp(q_rb[..., :N], 0, h_max), torch.clamp(q_rb[..., N:], 0, w_max)], dim=-1).long()
        q_lb = torch.cat([q_lt[..., :N], q_rb[..., N:]], -1)
        q_rt = torch.cat([q_rb[..., :N], q_lt[..., N:]], -1)

        # 掩码计算
        mask = torch.cat([p[..., :N].lt(self.padding) | p[..., :N].gt(h_max - self.padding),
                          p[..., N:].lt(self.padding) | p[..., N:].gt(w_max - self.padding)], dim=-1).type_as(p)
        mask = mask.detach()
        floor_p = p - (p - torch.floor(p))
        p = p * (1 - mask) + floor_p * mask
        p = torch.cat([torch.clamp(p[..., :N], 0, h_max), torch.clamp(p[..., N:], 0, w_max)], dim=-1)

        # 双线性插值系数
        g_lt = (1 + (q_lt[..., :N].type_as(p) - p[..., :N])) * (1 + (q_lt[..., N:].type_as(p) - p[..., N:]))
        g_rb = (1 - (q_rb[..., :N].type_as(p) - p[..., :N])) * (1 - (q_rb[..., N:].type_as(p) - p[..., N:]))
        g_lb = (1 + (q_lb[..., :N].type_as(p) - p[..., :N])) * (1 - (q_lb[..., N:].type_as(p) - p[..., N:]))
        g_rt = (1 - (q_rt[..., :N].type_as(p) - p[..., :N])) * (1 + (q_rt[..., N:].type_as(p) - p[..., N:]))

        # 采样像素值
        x_q_lt = self._get_x_q(x, q_lt, N)
        x_q_rb = self._get_x_q(x, q_rb, N)
        x_q_lb = self._get_x_q(x, q_lb, N)
        x_q_rt = self._get_x_q(x, q_rt, N)

        # 插值合成
        x_offset = g_lt.unsqueeze(dim=1) * x_q_lt + \
                   g_rb.unsqueeze(dim=1) * x_q_rb + \
                   g_lb.unsqueeze(dim=1) * x_q_lb + \
                   g_rt.unsqueeze(dim=1) * x_q_rt

        x_offset = self._reshape_x_offset(x_offset, ks)
        out = self.conv_kernel(x_offset)

        return out

    def _get_p_n(self, N, dtype, device):
        p_n_x, p_n_y = np.meshgrid(range(-(self.kernel_size - 1) // 2, (self.kernel_size - 1) // 2 + 1),
                                   range(-(self.kernel_size - 1) // 2, (self.kernel_size - 1) // 2 + 1), indexing='ij')
        p_n = np.concatenate((p_n_x.flatten(), p_n_y.flatten()))
        p_n = np.reshape(p_n, (1, 2 * N, 1, 1))
        # --- 鲁棒性增强 3: 设备自动对齐 ---
        p_n = torch.from_numpy(p_n).to(device=device, dtype=dtype)
        return p_n

    def _get_p_0(self, h, w, N, dtype, device):
        p_0_x, p_0_y = np.meshgrid(range(1, h + 1), range(1, w + 1), indexing='ij')
        p_0_x = p_0_x.flatten().reshape(1, 1, h, w).repeat(N, axis=1)
        p_0_y = p_0_y.flatten().reshape(1, 1, h, w).repeat(N, axis=1)
        p_0 = np.concatenate((p_0_x, p_0_y), axis=1)
        # --- 鲁棒性增强 4: 显式设备对齐 ---
        p_0 = torch.from_numpy(p_0).to(device=device, dtype=dtype)
        return p_0

    def _get_p(self, offset, dtype, device):
        N, h, w = offset.size(1) // 2, offset.size(2), offset.size(3)
        p_n = self._get_p_n(N, dtype, device)
        p_0 = self._get_p_0(h, w, N, dtype, device)
        p = p_0 + p_n + offset
        return p

    def _get_x_q(self, x, q, N):
        b, h, w, _ = q.size()
        padded_w = x.size(3)
        c = x.size(1)
        x_flat = x.contiguous().view(b, c, -1)
        # 索引计算越界保护已经在外面做了 clamp
        index = q[..., :N] * padded_w + q[..., N:]
        index = index.contiguous().unsqueeze(dim=1).expand(-1, c, -1, -1, -1).contiguous().view(b, c, -1)
        x_offset = x_flat.gather(dim=-1, index=index).contiguous().view(b, c, h, w, N)
        return x_offset

    @staticmethod
    def _reshape_x_offset(x_offset, ks):
        b, c, h, w, N = x_offset.size()
        x_offset = torch.cat([x_offset[..., s:s + ks].contiguous().view(b, c, h, w * ks) for s in range(0, N, ks)],
                             dim=-1)
        x_offset = x_offset.contiguous().view(b, c, h * ks, w * ks)
        return x_offset