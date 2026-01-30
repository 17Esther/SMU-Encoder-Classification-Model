import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class FusionNet(nn.Module):
    def __init__(self):
        super(FusionNet,self).__init__()
        self.Encoder = models.resnext50_32x4d(pretrained=True)  # 使用预训练的ResNeXt50模型

        self.ROIEncoder = nn.Conv2d(1, 64, stride=2, kernel_size=3, padding=1, bias=True)
        self.ROIEncoder.bias.data = torch.ones(self.ROIEncoder.bias.data.shape)
        self.ROIEncoder.weight.data = torch.zeros(self.ROIEncoder.weight.data.shape)

        # 双卷积层用于解码器中的跳跃连接
        self.double_conv1 = DoubleConv(2048 + 1024, 1024)
        self.double_conv2 = DoubleConv(1024 + 512, 512)
        self.double_conv3 = DoubleConv(512 + 256, 256)
        self.double_conv4 = DoubleConv(256, 128)

        # 上采样和卷积层
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.toRGB = nn.Conv2d(128, 3, kernel_size=1, stride=1, padding=0)

    def forward(self, Images, ROI):
        # 编码器
        x = self.Encoder.conv1(Images)  # x:[16,64, 112, 112]
        x1 = self.Encoder.bn1(x)  # x1:[16,64, 112, 112]
        r = self.ROIEncoder(ROI)  # r:[16,64, 112, 112]
        x1 = x1 * r  # x1:[16,64, 112, 112]
        x1 = self.Encoder.relu(x1)
        x1 = self.Encoder.maxpool(x1)  # x1:[16,64, 56, 56]

        x2 = self.Encoder.layer1(x1)  # x2:[16,256, 56, 56]
        x3 = self.Encoder.layer2(x2)  # x3:[16,512, 28, 28]
        x4 = self.Encoder.layer3(x3)  # x4:[16,1024, 14, 14]
        x5 = self.Encoder.layer4(x4)  # x5:[16,2048, 7, 7]

        # 解码器与跳跃连接
        x = self.upsample(x5)  # x:[16,2048, 14, 14]
        x = torch.cat([x, x4], dim=1)  # x:[16,3072, 14, 14]
        x = self.double_conv1(x)  # x:[16,1024, 14, 14]

        x = self.upsample(x)  # x:[16,1024, 28, 28]
        x = torch.cat([x, x3], dim=1) # x:[16,1536, 28, 28]
        x = self.double_conv2(x)  # x:[16,512, 28, 28]

        x = self.upsample(x)  # x:[16,512, 56, 56]
        x = torch.cat([x, x2], dim=1)  # x:[16,768, 56, 56]
        x = self.double_conv3(x)  # x:[16,256, 56, 56]

        x = self.upsample(x)  # x:[16,256, 112, 112]
        x = self.double_conv4(x)  # x:[16,128, 112, 112]

        x = self.upsample(x)  # x:[16,128, 224, 224]
        x = self.toRGB(x)  # x:[16,3, 224, 224]

        x = torch.sigmoid(x) * Images

        return x
