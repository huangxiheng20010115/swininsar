import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.leakyrelu = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        #self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Shortcut connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.leakyrelu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += self.shortcut(x)  # Skip connection
        out = self.leakyrelu(out)
        return out



class ResLeakyUNet(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResLeakyUNet, self).__init__()
        
        # Encoder
        self.encoder1 = ResidualBlock(in_channels, 64)
        self.encoder2 = ResidualBlock(64, 128)
        self.encoder3 = ResidualBlock(128, 256)
        self.encoder4 = ResidualBlock(256, 512)

        # Bottleneck
        self.bottleneck = ResidualBlock(512, 1024)

        # Decoder
        self.decoder4 = ResidualBlock(1024, 512)
        self.decoder3 = ResidualBlock(512, 256)
        self.decoder2 = ResidualBlock(256, 128)
        self.decoder1 = ResidualBlock(128, 64)

        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoding path
        #print(f'x shape: {x.shape}')
        enc1 = self.encoder1(x)
        #print(f'enc1 shape: {enc1.shape}')  # Print shape after encoder1

        enc2 = self.encoder2(F.max_pool2d(enc1, kernel_size=2))
        #print(f'enc2 shape: {enc2.shape}')  # Print shape after encoder2

        enc3 = self.encoder3(F.max_pool2d(enc2, kernel_size=2))
        #print(f'enc3 shape: {enc3.shape}')  # Print shape after encoder3

        enc4 = self.encoder4(F.max_pool2d(enc3, kernel_size=2))
        #print(f'enc4 shape: {enc4.shape}')  # Print shape after encoder4

        # Bottleneck
        bottleneck = self.bottleneck(F.max_pool2d(enc4, kernel_size=2))
        #print(f'bottleneck shape: {bottleneck.shape}')  # Print shape after bottleneck

        # Decoding path
        dec4 = self.decoder4(F.interpolate(bottleneck, scale_factor=2, mode='bilinear', align_corners=True))
        #print(f'dec4 shape: {dec4.shape}')  # Print shape after decoder4

        dec4 = dec4 + enc4  # Skip connection
        #print(f'dec4 after skip connection shape: {dec4.shape}')  # Print shape after skip connection

        dec3 = self.decoder3(F.interpolate(dec4, scale_factor=2, mode='bilinear', align_corners=True))
        #print(f'dec3 shape: {dec3.shape}')  # Print shape after decoder3

        dec3 = dec3 + enc3  # Skip connection
        #print(f'dec3 after skip connection shape: {dec3.shape}')  # Print shape after skip connection

        dec2 = self.decoder2(F.interpolate(dec3, scale_factor=2, mode='bilinear', align_corners=True))
        #print(f'dec2 shape: {dec2.shape}')  # Print shape after decoder2

        dec2 = dec2 + enc2  # Skip connection
        #print(f'dec2 after skip connection shape: {dec2.shape}')  # Print shape after skip connection

        dec1 = self.decoder1(F.interpolate(dec2, scale_factor=2, mode='bilinear', align_corners=True))
        #print(f'dec1 shape: {dec1.shape}')  # Print shape after decoder1

        dec1 = dec1 + enc1  # Skip connection
        #print(f'dec1 after skip connection shape: {dec1.shape}')  # Print shape after skip connection

        return self.final_conv(dec1)


# 实例化模型
if __name__ == "__main__":
    model = ResLeakyUNet(in_channels=1, out_channels=1)  # 假设输入输出都是单通道
    print(model)
