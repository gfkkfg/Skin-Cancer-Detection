import torch
import torch.nn as nn
import timm


# ===============================
#           CBAM MODULE
# ===============================

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        max_, _ = torch.max(x, dim=1, keepdim=True)
        combined = torch.cat([avg, max_], dim=1)
        return self.sigmoid(self.conv(combined))


class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


# ===============================
#     BINARY CLASSIFIER MODEL
# ===============================

class DenseNet201_CBAM_Binary(nn.Module):
    def __init__(self):
        super().__init__()

        # DenseNet backbone (no classifier)
        self.backbone = timm.create_model(
            "densenet201",
            pretrained=True,
            features_only=True  # gives 4 feature maps
        )

        # DenseNet final feature size (usually 1920 channels)
        final_channels = self.backbone.feature_info[-1]["num_chs"]

        # CBAM on H×W feature space
        self.cbam = CBAM(final_channels)

        # Classifier head for binary classification
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(final_channels, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 1),        # sigmoid → binary
        )

    def forward(self, x):
        # get features (list of 4 scales)
        feats = self.backbone(x)[-1]     # final stage → (B,1920,H,W)

        feats = self.cbam(feats)

        pooled = self.pool(feats)

        return self.classifier(pooled)