import torch
import torch.nn as nn
import timm

# =====================================
#               CBAM
# =====================================
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False),
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = self.fc(self.avg_pool(x))
        max_ = self.fc(self.max_pool(x))
        return self.sigmoid(avg + max_)


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        max_, _ = torch.max(x, dim=1, keepdim=True)
        merged = torch.cat([avg, max_], dim=1)
        return self.sigmoid(self.conv(merged))


class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = x * self.ca(x)   # Channel
        x = x * self.sa(x)   # Spatial
        return x


# =====================================
#      DenseNet201 + CBAM 
# =====================================
class DenseNet201_CBAM_MultiClass(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()

        # DenseNet201 backbone (output spatial maps)
        self.backbone = timm.create_model(
            "densenet201",
            pretrained=True,
            features_only=True       # IMPORTANT — gives (B,1920,H,W)
        )

        final_channels = self.backbone.feature_info[-1]["num_chs"]  # ~1920

        # Apply CBAM on final spatial feature map
        self.cbam = CBAM(final_channels)

        # Pool and classify
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(final_channels, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),

            nn.Linear(1024, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        feat_map = self.backbone(x)[-1]    # (B,1920,H,W)
        feat_map = self.cbam(feat_map)
        pooled = self.pool(feat_map)
        return self.classifier(pooled)