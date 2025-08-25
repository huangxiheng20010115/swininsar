import torch
import torch.nn as nn

# 通道注意力模块（Channel Attention Module）
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        hidden_channels = max(in_channels // ratio, 1)  # 避免0通道问题

        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out) * x

# 空间注意力模块（Spatial Attention Module）
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(out)) * x

# CBAM Block
class CBAM(nn.Module):
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x

# CBR Block
class CBRBlock(nn.Module):
    def __init__(self, in_channels=64, out_channels=64):
        super(CBRBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

# CBRNet: 包含32层 CBR Block
class CBRNet(nn.Module):
    def __init__(self, num_blocks=32, in_channels=64, out_channels=64):
        super(CBRNet, self).__init__()
        layers = [CBRBlock(in_channels, out_channels) for _ in range(num_blocks)]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

# Pdnet (最终完整模型，输入 (1,1,256,256)，输出 (1,1,256,256))
class Pdnet(nn.Module):
    def __init__(self, feature_maps=64, num_cbr_blocks=32):
        super(Pdnet, self).__init__()

        input_channels = 2  # cos & sin 通道
        output_channels = 2  # 仍然输出 cos & sin

        # **新增：通道扩展层**
        self.conv_expand = nn.Conv2d(input_channels, feature_maps, kernel_size=3, padding=1, bias=False)

        # CBAM 开头
        self.cbam1 = CBAM(feature_maps)

        # 初始 3x3 卷积
        self.conv1 = nn.Conv2d(feature_maps, feature_maps, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(feature_maps)
        self.relu = nn.ReLU(inplace=True)

        # CBRNet（32 层）
        self.cbr_blocks = CBRNet(num_cbr_blocks, feature_maps, feature_maps)

        # CBAM 结尾
        self.cbam2 = CBAM(feature_maps)

        # BN + ReLU 处理
        self.bn2 = nn.BatchNorm2d(feature_maps)

        # 最终 3x3 卷积用于重建（输出 2 通道）
        self.conv2 = nn.Conv2d(feature_maps, output_channels, kernel_size=3, padding=1, bias=False)

    def forward(self, phase):
        """ 输入 (batch, 1, 256, 256)，内部转换为 (batch, 2, 256, 256) """
        
        cos_sin = torch.cat([torch.cos(phase), torch.sin(phase)], dim=1)  # 变为 2 通道

        # **新增：升维** (batch, 2, 256, 256) -> (batch, 64, 256, 256)
        x = self.conv_expand(cos_sin)

        x = self.cbam1(x)  # 初始 CBAM 注意力增强
        x = self.relu(self.bn1(self.conv1(x)))  # 3x3 卷积
        x = self.cbr_blocks(x)  # 深度 CBR 提取
        x = self.cbam2(x)  # 末尾 CBAM 进一步增强
        x = self.conv2(self.relu(self.bn2(x)))  # 最终 3x3 卷积，输出 2 通道（cos & sin）

        # **恢复相位**
        cos_component, sin_component = x[:, 0, :, :], x[:, 1, :, :]
        phase_out = torch.atan2(sin_component, cos_component).unsqueeze(1)

        return phase_out  # (batch, 1, 256, 256)

# 测试模型
if __name__ == "__main__":
    model = Pdnet()
    input_phase = torch.randn(1, 1, 256, 256)  # (batch, 1, 256, 256)
    output_phase = model(input_phase)  # (batch, 1, 256, 256)
    print("Output shape:", output_phase.shape)  # 确保正确
