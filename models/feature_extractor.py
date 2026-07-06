import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet18_Weights, ResNet50_Weights
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18


class FeatureExtractor(nn.Module):
    """
    Feature extractor for video frames.
    Supports ResNet (2D), R(2+1)D (3D) backbones.
    """
    def __init__(self, backbone='resnet18', pretrained=True, feature_dim=512, input_channels=3):
        super(FeatureExtractor, self).__init__()
        self.backbone_name = backbone
        self.feature_dim = feature_dim
        self.input_channels = input_channels

        if backbone == 'resnet18':
            weights = ResNet18_Weights.DEFAULT if pretrained else None
            resnet = models.resnet18(weights=weights)
            self.adapt_first_conv(resnet, input_channels)
            self.spatial_encoder = nn.Sequential(*list(resnet.children())[:-1])
            self.output_dim = 512
        elif backbone == 'resnet50':
            weights = ResNet50_Weights.DEFAULT if pretrained else None
            resnet = models.resnet50(weights=weights)
            self.adapt_first_conv(resnet, input_channels)
            self.spatial_encoder = nn.Sequential(*list(resnet.children())[:-1])
            self.output_dim = 2048
        elif backbone == 'r2plus1d':
            weights = R2Plus1D_18_Weights.DEFAULT if pretrained else None
            r2plus1d = r2plus1d_18(weights=weights)
            self.spatial_encoder = nn.Sequential(*list(r2plus1d.children())[:-1])
            self.output_dim = 512
            self.is_3d = True
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.is_3d = 'r2plus1d' in backbone or '3d' in backbone.lower()

        # Project to unified feature dimension
        if self.output_dim != feature_dim:
            self.projection = nn.Linear(self.output_dim, feature_dim)
        else:
            self.projection = nn.Identity()

    @staticmethod
    def adapt_first_conv(model, input_channels):
        if input_channels == 3:
            return
        old_conv = model.conv1
        new_conv = nn.Conv2d(
            input_channels,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=old_conv.bias is not None
        )
        with torch.no_grad():
            if input_channels % 3 == 0:
                repeats = input_channels // 3
                new_conv.weight.copy_(old_conv.weight.repeat(1, repeats, 1, 1) / repeats)
            else:
                channel_mean = old_conv.weight.mean(dim=1, keepdim=True)
                new_conv.weight.copy_(channel_mean.repeat(1, input_channels, 1, 1))
            if old_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        model.conv1 = new_conv

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (B, T, C, H, W) for 2D models or (B, C, T, H, W) for 3D models
        Returns:
            features: Tensor of shape (B, T, feature_dim)
        """
        if self.is_3d:
            # For 3D models: (B, C, T, H, W)
            B, C, T, H, W = x.shape
            features = self.spatial_encoder(x)  # (B, output_dim, T', H', W')
            features = features.mean(dim=[-2, -1])  # Global average pooling (B, output_dim, T')
            features = features.transpose(1, 2)  # (B, T', output_dim)
        else:
            # For 2D models: (B, T, C, H, W)
            B, T, C, H, W = x.shape
            x = x.view(B * T, C, H, W)
            features = self.spatial_encoder(x)  # (B*T, output_dim, 1, 1)
            features = features.view(B, T, self.output_dim)

        # Project to target dimension
        features = self.projection(features)  # (B, T, feature_dim)
        return features


class Simple3DCNN(nn.Module):
    """
    Lightweight 3D CNN for quick prototyping.
    """
    def __init__(self, feature_dim=512):
        super(Simple3DCNN, self).__init__()
        self.conv1 = nn.Conv3d(3, 64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3))
        self.bn1 = nn.BatchNorm3d(64)
        self.pool1 = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))

        self.conv2 = nn.Conv3d(64, 128, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1))
        self.bn2 = nn.BatchNorm3d(128)
        self.pool2 = nn.MaxPool3d(kernel_size=(2, 3, 3), stride=(2, 2, 2), padding=(0, 1, 1))

        self.conv3 = nn.Conv3d(128, 256, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1))
        self.bn3 = nn.BatchNorm3d(256)

        self.conv4 = nn.Conv3d(256, 512, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1))
        self.bn4 = nn.BatchNorm3d(512)

        self.relu = nn.ReLU(inplace=True)
        self.avgpool = nn.AdaptiveAvgPool3d((None, 1, 1))

        self.projection = nn.Linear(512, feature_dim)

    def forward(self, x):
        # x: (B, C, T, H, W)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)

        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)

        x = self.relu(self.bn3(self.conv3(x)))
        x = self.relu(self.bn4(self.conv4(x)))

        x = self.avgpool(x)  # (B, 512, T', 1, 1)
        x = x.squeeze(-1).squeeze(-1)  # (B, 512, T')
        x = x.transpose(1, 2)  # (B, T', 512)

        x = self.projection(x)  # (B, T', feature_dim)
        return x
