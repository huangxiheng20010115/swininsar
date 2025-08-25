import torch
import torch.nn as nn
import torch.nn.functional as F

# 相位感知模块
class PhaseAwareModule(nn.Module):
    def __init__(self):
        super(PhaseAwareModule, self).__init__()

    def forward(self, x):
        """
        输入：x 是角度图 (batch_size, 1, height, width)
        输出：包含正弦和余弦表示的张量 (batch_size, 2, height, width)
        """
        sin_x = torch.sin(x)
        cos_x = torch.cos(x)
        return torch.cat([sin_x, cos_x], dim=1)  # 将正弦和余弦拼接在通道维度

# 周期性处理模块
class PeriodicityHandlingModule(nn.Module):
    def __init__(self):
        super(PeriodicityHandlingModule, self).__init__()

    def forward(self, x):
        """
        将特征图恢复为 [-π, π] 范围。
        输入：x (batch_size, channels, height, width)
        输出：周期性处理后的张量
        """
        return torch.angle(torch.exp(1j * x))

# 改进后的残差块
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.leakyrelu = nn.LeakyReLU(negative_slope=0.01, inplace=True)

        # Shortcut connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.leakyrelu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity  # Skip connection
        return self.leakyrelu(out)

# 改进后的 UNet 模型
class ResLeakyUNetWithPhaseAndPeriodicity(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResLeakyUNetWithPhaseAndPeriodicity, self).__init__()

        # 相位感知模块
        self.phase_module = PhaseAwareModule()

        # 编码器
        self.encoder1 = ResidualBlock(2, 64)  # 输入通道为2 (正弦和余弦)
        self.periodicity1 = PeriodicityHandlingModule()
        self.encoder2 = ResidualBlock(64, 128, stride=2)
        self.periodicity2 = PeriodicityHandlingModule()
        self.encoder3 = ResidualBlock(128, 256, stride=2)
        self.periodicity3 = PeriodicityHandlingModule()
        self.encoder4 = ResidualBlock(256, 512, stride=2)

        # 瓶颈
        self.bottleneck = ResidualBlock(512, 1024, stride=2)
        self.periodicity_bottleneck = PeriodicityHandlingModule()

        # 解码器
        self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.decoder4 = ResidualBlock(1024, 512)
        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.decoder3 = ResidualBlock(512, 256)
        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.decoder2 = ResidualBlock(256, 128)
        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.decoder1 = ResidualBlock(128, 64)

        # 最终输出卷积
        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        # 相位感知模块
        x = self.phase_module(x)

        # 编码器
        enc1 = self.encoder1(x)
        enc1 = self.periodicity1(enc1)
        enc2 = self.encoder2(enc1)
        enc2 = self.periodicity2(enc2)
        enc3 = self.encoder3(enc2)
        enc3 = self.periodicity3(enc3)
        enc4 = self.encoder4(enc3)

        # 瓶颈
        bottleneck = self.bottleneck(enc4)
        bottleneck = self.periodicity_bottleneck(bottleneck)

        # 解码器
        dec4 = self.decoder4(torch.cat([self.upconv4(bottleneck), enc4], dim=1))
        dec3 = self.decoder3(torch.cat([self.upconv3(dec4), enc3], dim=1))
        dec2 = self.decoder2(torch.cat([self.upconv2(dec3), enc2], dim=1))
        dec1 = self.decoder1(torch.cat([self.upconv1(dec2), enc1], dim=1))

        # 最终输出
        return self.final_conv(dec1)

# 测试模型
if __name__ == "__main__":
    model = ResLeakyUNetWithPhaseAndPeriodicity(in_channels=1, out_channels=1)
    print(model)

    # 测试输入
    input_tensor = torch.randn(1, 1, 256, 256)  # 单通道相位图
    output_tensor = model(input_tensor)
    print(f"Output shape: {output_tensor.shape}")
