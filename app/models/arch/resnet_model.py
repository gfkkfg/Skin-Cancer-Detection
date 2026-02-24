import torch
import torch.nn as nn
import timm

# ============================================================
# ----------------------- CBAM Modules ------------------------
# ============================================================

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // ratio, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // ratio, in_channels, kernel_size=1, bias=False)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(x))


class CBAM(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.ca = ChannelAttention(in_channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


# ============================================================
# ------------------- ResNet50 + CBAM Model ------------------
# ============================================================

class ResNet50_CBAM_Multiclass(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()

        # Load base ResNet50
        self.backbone = timm.create_model(
            "resnet50",
            pretrained=True,
            features_only=False
        )

        # Get final feature dimension
        in_features = self.backbone.get_classifier().in_features

        # Remove original FC layer
        self.backbone.reset_classifier(0)

        # Attach CBAM to last feature map (2048 channels)
        self.cbam = CBAM(in_channels=in_features)

        # New classifier head
        self.classifier = nn.Sequential(
            nn.Linear(in_features, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),

            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        # Extract features from ResNet (output size: B × 2048 × 7 × 7)
        feats = self.backbone.forward_features(x)

        # Apply CBAM on spatial feature map (best practice)
        feats = self.cbam(feats)

        # Global pooling → vector
        pooled = nn.functional.adaptive_avg_pool2d(feats, 1)
        flat = pooled.view(pooled.size(0), -1)

        # Classifier
        return self.classifier(flat)