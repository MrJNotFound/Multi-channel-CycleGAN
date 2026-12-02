"""MobileNetV2 / DeepLab v3+ with the reference project's checkpoint keys.

Adapted from Bubbliiiing/deeplabv3-plus-pytorch; see DEEPLAB_LICENSE.
The encoder uses output stride 16 and the decoder uses stride-4 features.
"""

from torch import cat, nn
from torch.nn import functional as F


def conv_block(inputs, outputs, kernel, *, dilation=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, padding=(kernel // 2) * dilation, dilation=dilation),
        nn.BatchNorm2d(outputs), nn.ReLU(inplace=True),
    )


class InvertedResidual(nn.Module):
    def __init__(self, inputs, outputs, expansion, stride, dilation):
        super().__init__()
        hidden = inputs * expansion
        layers = []
        if expansion != 1:
            layers.extend([nn.Conv2d(inputs, hidden, 1, bias=False),
                           nn.BatchNorm2d(hidden), nn.ReLU6(inplace=True)])
        layers.extend([
            nn.Conv2d(hidden, hidden, 3, stride, padding=dilation, groups=hidden,
                      dilation=dilation, bias=False),
            nn.BatchNorm2d(hidden), nn.ReLU6(inplace=True),
            nn.Conv2d(hidden, outputs, 1, bias=False), nn.BatchNorm2d(outputs),
        ])
        self.conv = nn.Sequential(*layers)
        self.residual = stride == 1 and inputs == outputs

    def forward(self, x):
        out = self.conv(x)
        return x + out if self.residual else out


class MobileNetEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        inputs = 32
        layers = [nn.Sequential(nn.Conv2d(3, inputs, 3, 2, 1, bias=False),
                                nn.BatchNorm2d(inputs), nn.ReLU6(inplace=True))]
        for expansion, outputs, repeats, stride in [
            (1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2),
            (6, 96, 3, 1), (6, 160, 3, 1), (6, 320, 1, 1),
        ]:
            for repeat in range(repeats):
                dilation = 2 if outputs == 320 or (outputs == 160 and repeat > 0) else 1
                layers.append(InvertedResidual(inputs, outputs, expansion, stride if repeat == 0 else 1, dilation))
                inputs = outputs
        self.features = nn.Sequential(*layers)

    def forward(self, x):
        low = self.features[:4](x)
        return low, self.features[4:](low)


class ASPP(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch1 = conv_block(320, 256, 1)
        self.branch2 = conv_block(320, 256, 3, dilation=6)
        self.branch3 = conv_block(320, 256, 3, dilation=12)
        self.branch4 = conv_block(320, 256, 3, dilation=18)
        self.branch5_conv = nn.Conv2d(320, 256, 1)
        self.branch5_bn = nn.BatchNorm2d(256)
        self.conv_cat = conv_block(1280, 256, 1)

    def forward(self, x):
        pooled = x.mean(2, keepdim=True).mean(3, keepdim=True)
        pooled = F.relu(self.branch5_bn(self.branch5_conv(pooled)))
        context = pooled.expand(-1, -1, *x.shape[-2:])
        return self.conv_cat(cat((self.branch1(x), self.branch2(x), self.branch3(x),
                                  self.branch4(x), context), dim=1))


class DeepLab(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.backbone = MobileNetEncoder()
        self.aspp = ASPP()
        self.shortcut_conv = conv_block(24, 48, 1)
        self.cat_conv = nn.Sequential(*conv_block(304, 256, 3), nn.Dropout(0.5),
                                      *conv_block(256, 256, 3), nn.Dropout(0.1))
        self.cls_conv = nn.Conv2d(256, classes, 1)

    def forward(self, image):
        low, high = self.backbone(image)
        context = F.interpolate(self.aspp(high), size=low.shape[-2:], mode='bilinear', align_corners=True)
        logits = self.cls_conv(self.cat_conv(cat((context, self.shortcut_conv(low)), dim=1)))
        return F.interpolate(logits, size=image.shape[-2:], mode='bilinear', align_corners=True)
