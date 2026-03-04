import torch.nn as nn
import torch

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=1):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x, return_attention=False):
        """
        前向传播，支持返回注意力图
        
        Args:
            x: 输入特征图 [B, C, H, W]
            return_attention: 是否返回注意力图（用于知识蒸馏）
        
        Returns:
            如果 return_attention=False: 返回注意力权重 [B, C, 1, 1]
            如果 return_attention=True: 返回 (注意力权重, 注意力图) 元组
        
        注意: 这个修改是为了支持注意力图蒸馏 (Attention Map Distillation)
        """
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))  # GAP
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))  # GMP
        out = avg_out + max_out
        attention_map = self.sigmoid(out)  # 【修改】保存注意力图用于蒸馏
        
        if return_attention:
            # 【新增】返回注意力图用于知识蒸馏
            return attention_map, attention_map
        else:
            # 【保持兼容】默认行为不变
            return attention_map


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=3):
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, return_attention=False):
        """
        前向传播，支持返回注意力图
        
        Args:
            x: 输入特征图 [B, C, H, W]
            return_attention: 是否返回注意力图（用于知识蒸馏）
        
        Returns:
            如果 return_attention=False: 返回注意力图 [B, 1, H, W]
            如果 return_attention=True: 返回 (注意力图, 注意力图) 元组
        
        注意: 这个修改是为了支持注意力图蒸馏 (Attention Map Distillation)
        空间注意力图表示"哪里是物体"，是蒸馏的关键知识
        """
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out,_ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        attention_map = self.sigmoid(x)  # 【修改】保存注意力图用于蒸馏
        
        if return_attention:
            # 【新增】返回注意力图用于知识蒸馏
            # 空间注意力图代表了"哪里是物体"的知识
            return attention_map, attention_map
        else:
            # 【保持兼容】默认行为不变
            return attention_map
