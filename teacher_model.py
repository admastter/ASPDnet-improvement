# 下采样倍率更改版本

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50
from cbam_model import ChannelAttention, SpatialAttention
from deform_conv import DeformConv2D
from model import make_layers


class TeacherModel(nn.Module):
    def __init__(self, pretrained=True):
        super(TeacherModel, self).__init__()

        # --- 1. 主干网络 (关键修改) ---
        # 原始代码: base_resnet = resnet50(pretrained=pretrained)
        # 修改后: 使用 replace_stride_with_dilation
        # 参数含义 [False, True, False] 对应 ResNet 的 layer2, layer3, layer4
        # False: 保持原有的 Stride=2 (下采样)
        # True:  将 Stride 设为 1 (不缩减尺寸)，并使用空洞卷积 (Dilation) 补偿感受野
        # 结果: Layer3 的输出尺寸将是输入的 1/8 (原来是 1/16)
        base_resnet = resnet50(
            pretrained=pretrained,
            replace_stride_with_dilation=[False, True, False]
        )

        children = list(base_resnet.children())
        # 截取到 layer3，现在的输出分辨率更高了
        self.feature_extractor = nn.Sequential(*children[:-3])

        # --- 2. 适配器层 ---
        self.adapter = nn.Conv2d(1024, 512, kernel_size=1)

        # --- 3. CBAM 模块 ---
        self.ca = ChannelAttention(512)
        self.sa = SpatialAttention()

        # --- 4. 空间金字塔模块 (SPM) ---
        # 由于输入特征图变大了，同样的 dilation rate 覆盖的相对区域变小了
        # 但因为 backbone 已经有了 dilation，整体感受野依然足够，这里通常不需要改
        self.conv4_3_1 = nn.Conv2d(512, 512, kernel_size=3, padding=2, dilation=2)
        self.conv4_3_2 = nn.Conv2d(512, 512, kernel_size=3, padding=4, dilation=4)
        self.conv4_3_3 = nn.Conv2d(512, 512, kernel_size=3, padding=8, dilation=8)
        self.conv4_3_4 = nn.Conv2d(512, 512, kernel_size=3, padding=12, dilation=12)
        self.conv5 = nn.Conv2d(2048, 512, kernel_size=1)

        # --- 5. 中间层 ---
        self.mid_feat = [512, 512, 512]
        self.mid_end = make_layers(self.mid_feat, in_channels=512)

        # --- 6. 可变形卷积模块 (保持 GroupNorm 优化) ---
        self.offset1 = nn.Conv2d(512, 18, kernel_size=3, padding=1)
        self.conv6_1 = DeformConv2D(512, 256, kernel_size=3, padding=1)
        self.bn6_1 = nn.GroupNorm(32, 256)

        self.offset2 = nn.Conv2d(256, 18, kernel_size=3, padding=1)
        self.conv6_2 = DeformConv2D(256, 128, kernel_size=3, padding=1)
        self.bn6_2 = nn.GroupNorm(32, 128)

        self.offset3 = nn.Conv2d(128, 18, kernel_size=3, padding=1)
        self.conv6_3 = DeformConv2D(128, 64, kernel_size=3, padding=1)
        self.bn6_3 = nn.GroupNorm(32, 64)

        # --- 7. 输出层 ---
        self.output_layer = nn.Conv2d(64, 1, kernel_size=1)

        # --- 权重初始化 ---
        self._initialize_weights()

    def forward(self, x, return_feature=False, return_attention=False):
        feat_for_distill = self.feature_extractor(x)
        adapted_feat = self.adapter(feat_for_distill)

        if return_feature or return_attention:
            feat_to_return = adapted_feat.clone()

        x = adapted_feat
        residual = x

        # 注意力机制部分
        if return_attention:
            ca_out, channel_attn = self.ca(x, return_attention=True)
            x = ca_out * x
            sa_out, spatial_attn = self.sa(x, return_attention=True)
            x = sa_out * x
        else:
            x = self.ca(x) * x
            x = self.sa(x) * x

        x += residual

        # SPM 部分
        x1 = self.conv4_3_1(x)
        x2 = self.conv4_3_2(x)
        x3 = self.conv4_3_3(x)
        x4 = self.conv4_3_4(x)
        x = torch.cat((x1, x2, x3, x4), 1)
        x = self.conv5(x)

        x = self.mid_end(x)

        # 可变性卷积部分
        offset1 = self.offset1(x)
        x = self.conv6_1(x, offset1)
        x = self.bn6_1(x)
        x = F.relu(x)

        offset2 = self.offset2(x)
        x = self.conv6_2(x, offset2)
        x = self.bn6_2(x)
        x = F.relu(x)

        offset3 = self.offset3(x)
        x = self.conv6_3(x, offset3)
        x = self.bn6_3(x)
        x = F.relu(x)

        x = self.output_layer(x)

        # 强制非负
        x = F.leaky_relu(x, negative_slope=0.01)
        if return_attention:
            return x, feat_to_return, spatial_attn, channel_attn
        elif return_feature:
            return x, feat_to_return
        else:
            return x

    def _initialize_weights(self):
        # 保持你之前的初始化逻辑
        for m in [self.adapter, self.ca, self.sa,
                  self.conv4_3_1, self.conv4_3_2, self.conv4_3_3, self.conv4_3_4, self.conv5,
                  self.mid_end, self.output_layer,
                  self.offset1, self.conv6_1, self.bn6_1,
                  self.offset2, self.conv6_2, self.bn6_2,
                  self.offset3, self.conv6_3, self.bn6_3]:

            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Sequential):
                for sub_m in m:
                    if isinstance(sub_m, nn.Conv2d):
                        nn.init.normal_(sub_m.weight, std=0.01)
                        if sub_m.bias is not None:
                            nn.init.constant_(sub_m.bias, 0)
