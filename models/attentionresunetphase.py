import torch
import torch.nn as nn
import torch.nn.functional as F

# 1. 残差块（Residual Block）
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(8, out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(8, out_channels)
        
        # 如果输入和输出通道数不一致，使用 1x1 卷积调整
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.GroupNorm(8, out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.gn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.gn2(out)
        out += identity  # 跳跃连接
        out = self.relu(out)
        return out


# 2. 注意力机制（CBAM）
class CBAM(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(CBAM, self).__init__()
        # 通道注意力
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1),
            nn.Sigmoid()
        )
        # 空间注意力
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 通道注意力
        channel_att = self.channel_att(x)
        x = x * channel_att
        # 空间注意力
        spatial_input = torch.cat([torch.mean(x, dim=1, keepdim=True), torch.max(x, dim=1, keepdim=True)[0]], dim=1)
        spatial_att = self.spatial_att(spatial_input)
        x = x * spatial_att
        return x


# 3. 修改后的 UNetVariant
class UNetVariant(nn.Module):
    def __init__(self, in_channels=1, out_channels=2):
        super(UNetVariant, self).__init__()
        # 编码器
        self.encoder1 = nn.Sequential(
            ResidualBlock(in_channels, 64),
            nn.BatchNorm2d(64)
        )
        self.pool1 = nn.MaxPool2d(2)
        self.encoder2 = ResidualBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bridge = nn.Sequential(
            ResidualBlock(128, 256),
            CBAM(256)  # 加入注意力机制
        )
        
        # 解码器
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1)
        )
        self.decoder2 = ResidualBlock(256, 128)  # 输入通道为 256（跳跃连接）
        
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1)
        )
        self.decoder1 = ResidualBlock(128, 64)  # 输入通道为 128（跳跃连接）
        
        # 跳跃连接适配器
        self.skip_conv1 = nn.Conv2d(64, 64, kernel_size=1)
        self.skip_conv2 = nn.Conv2d(128, 128, kernel_size=1)
        
        # 输出层
        self.final = nn.Sequential(
            nn.Conv2d(64, out_channels, kernel_size=1),
            nn.GroupNorm(2, out_channels),  # 新增
            nn.Tanh()
        )

    def forward(self, x):
        # 编码器
        x1 = self.encoder1(x)
        x1_pooled = self.pool1(x1)
        x2 = self.encoder2(x1_pooled)
        x2_pooled = self.pool2(x2)
        
        # Bottleneck
        bridge = self.bridge(x2_pooled)
        
        # 解码器
        up2 = self.up2(bridge)
        up2 = torch.cat([self.skip_conv2(up2), x2], dim=1)
        up2 = self.decoder2(up2)
        
        up1 = self.up1(up2)
        up1 = torch.cat([self.skip_conv1(up1), x1], dim=1)
        up1 = self.decoder1(up1)
        
        return self.final(up1)


class csPhaseUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.unet = UNetVariant(in_channels=2, out_channels=2)
        # 新增梯度稳定层
        self.grad_stabilizer = nn.Sequential(
            nn.GroupNorm(2, 2),
            nn.Dropout2d(0.1)
        )
        self._initialize_weights()

    def _phase_to_cos_sin(self, phase):
        return torch.cat([torch.cos(phase), torch.sin(phase)], dim=1)
    
    def _cos_sin_to_phase(self, cos_sin):
        cos = cos_sin[:, 0, :, :].unsqueeze(1)
        sin = cos_sin[:, 1, :, :].unsqueeze(1)
        # 增加数值稳定性处理[3,5](@ref)
        norm = torch.sqrt(cos**2 + sin**2) + 1e-8
        return torch.atan2(sin/norm, cos/norm)

    def forward(self, x):
        x_cos_sin = self._phase_to_cos_sin(x)
        out_cos_sin = self.unet(x_cos_sin)
        out_cos_sin = self.grad_stabilizer(out_cos_sin)  # 新增稳定层
        return self._cos_sin_to_phase(out_cos_sin)
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.GroupNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


# 5. 测试代码
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = csPhaseUNet().to(device)
    x = torch.randn(1, 1, 256, 256).to(device)  # 输入输出均为单通道相位
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")  # 应输出 torch.Size([1, 1, 256, 256])