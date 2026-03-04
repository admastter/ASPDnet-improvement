import torch.nn as nn
import torch.nn.functional as F
import torch
from torchvision import models
from utils import save_net, load_net
from cbam_model import ChannelAttention, SpatialAttention
from deform_conv import DeformConv2D


class MobileASPDNet(nn.Module):
    # 注意，由於方法的名字已經修改，這會導致在train.py中需要修改对应的名称
    def __init__(self, load_weights=False):
        super(MobileASPDNet, self).__init__()
        self.seen = 0

        # --- 1. 使用 MobileNetV2 替换 VGG16 frontend ---
        mobilenet = models.mobilenet_v2(pretrained=load_weights)
        self.frontend = mobilenet.features[0:7]

        # --- 2. 添加适配器层以匹配通道数 ---
        self.adapter = nn.Conv2d(32, 512, kernel_size=1)

        # --- 後續模塊定義不變 ---
        self.ca = ChannelAttention(512)
        self.sa = SpatialAttention()

        self.conv4_3_1 = DepthwiseSeparableConv(512, 512, kernel_size=3, padding=2, dilation=2)
        self.conv4_3_2 = DepthwiseSeparableConv(512, 512, kernel_size=3, padding=4, dilation=4)
        self.conv4_3_3 = DepthwiseSeparableConv(512, 512, kernel_size=3, padding=8, dilation=8)
        self.conv4_3_4 = DepthwiseSeparableConv(512, 512, kernel_size=3, padding=12, dilation=12)

        self.conv5 = nn.Conv2d(2048, 512, kernel_size=1)

        self.mid_feat = [512, 512, 512]
        self.mid_end = make_layers(self.mid_feat, in_channels=512)

        self.offset1 = nn.Conv2d(512, 18, kernel_size=3, padding=1)
        self.conv6_1 = DeformConv2D(512, 256, kernel_size=3, padding=1)
        self.bn6_1 = nn.BatchNorm2d(256)

        self.offset2 = nn.Conv2d(256, 18, kernel_size=3, padding=1)
        self.conv6_2 = DeformConv2D(256, 128, kernel_size=3, padding=1)
        self.bn6_2 = nn.BatchNorm2d(128)

        self.offset3 = nn.Conv2d(128, 18, kernel_size=3, padding=1)
        self.conv6_3 = DeformConv2D(128, 64, kernel_size=3, padding=1)
        self.bn6_3 = nn.BatchNorm2d(64)
        self.output_layer = nn.Conv2d(64, 1, kernel_size=1)
        # 非负且避免死梯度
        self.output_act = nn.Softplus()
        # 初始化为较小基线，避免初期总人数过大导致塌缩
        if self.output_layer.bias is not None:
            nn.init.constant_(self.output_layer.bias, -2.0)

        if not load_weights:  # 如果不加載預訓練權重，則初始化
            self._initialize_weights()

    def forward(self, x, return_feature=False, return_attention=False):
        """
        前向传播，支持返回中间特征和注意力图

        Args:
            x: 输入图像 [B, 3, H, W]
            return_feature: 是否返回中间特征（用于特征蒸馏）
            return_attention: 是否返回注意力图（用于注意力蒸馏）

        Returns:
            如果 return_attention=True: (output, feature, spatial_attn, channel_attn)
            否则如果 return_feature=True: (output, feature)
            否则: output

        注意: 【新增】支持注意力图蒸馏 (Attention Map Distillation)
        """
        # 1. 通過 MobileNetV2 提取特徵
        x = self.frontend(x)
        # 2. 通過适配器层調整通道
        x = self.adapter(x)

        # 如果需要，複製一份此刻的特徵用於蒸餾
        if return_feature or return_attention:
            feat_to_return = x.clone()

        # --- 後續核心模塊與原代碼完全一致 ---
        residual = x

        # 【修改】提取CBAM注意力图用于蒸馏
        if return_attention:
            # 提取通道注意力图
            ca_out, channel_attn = self.ca(x, return_attention=True)
            x = ca_out * x
            # 提取空间注意力图
            sa_out, spatial_attn = self.sa(x, return_attention=True)
            x = sa_out * x
        else:
            # 【保持兼容】原始行为
            x = self.ca(x) * x
            x = self.sa(x) * x

        x += residual

        # 空間金字塔模塊
        x1 = self.conv4_3_1(x)
        x2 = self.conv4_3_2(x)
        x3 = self.conv4_3_3(x)
        x4 = self.conv4_3_4(x)
        x = torch.cat((x1, x2, x3, x4), 1)
        x = self.conv5(x)

        x = self.mid_end(x)

        # # # 可變形卷積模塊
        # offset1 = self.offset1(x)
        # x = F.relu(self.conv6_1(x, offset1))
        # x = self.bn6_1(x)
        #
        # offset2 = self.offset2(x)
        # x = F.relu(self.conv6_2(x, offset2))
        # x = self.bn6_2(x)
        #
        # offset3 = self.offset3(x)
        # x = F.relu(self.conv6_3(x, offset3))
        # x = self.bn6_3(x)

        # # 可變形卷積模塊 但顺序修改了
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
        x = self.output_act(x)


        # 【修改】根据参数返回不同的输出
        if return_attention:
            # 返回输出、特征和注意力图（用于注意力蒸馏）
            return x, feat_to_return, spatial_attn, channel_attn
        elif return_feature:
            return x, feat_to_return
        else:
            return x

    def _initialize_weights(self):
        # 遍歷所有模塊進行初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    # get_features 方法不再需要
    # def get_features(self, x):
    #     return self.frontend(x)


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, dilation=1, bias=False):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size,
                                   stride=stride, padding=padding, dilation=dilation,
                                   groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x):

        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


def make_layers(cfg, in_channels=3, batch_norm=False, dilation=False):
    # 这个辅助函数在 mid_end 中被使用，所以需要保留
    if dilation:
        d_rate = 2
    else:
        d_rate = 1

    layers = []
    for v in cfg:
        if v == 'M':
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            conv2d = DepthwiseSeparableConv(in_channels, v, kernel_size=3, padding=d_rate, dilation=d_rate)
            if batch_norm:
                layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
            else:
                layers += [conv2d, nn.ReLU(inplace=True)]
            in_channels = v
    return nn.Sequential(*layers)
