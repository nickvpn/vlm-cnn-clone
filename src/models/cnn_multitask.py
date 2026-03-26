import torch
import torch.nn as nn
import torchvision.models as models

from src.config import CNN_BACKBONE, NUM_LABELS, GRID_SIZE


class CNNMultiTask(nn.Module):
    def __init__(self, num_labels=NUM_LABELS, grid_size=GRID_SIZE,
                 backbone=CNN_BACKBONE, pretrained=True):
        super().__init__()
        self.grid_size = grid_size

        # load pretrained ResNet-50 backbone
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        resnet = models.resnet50(weights=weights)

        # extract feature layers (everything except avgpool and fc)
        self.layer0 = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool
        )
        self.layer1 = resnet.layer1  # 256 channels, 56x56
        self.layer2 = resnet.layer2  # 512 channels, 28x28
        self.layer3 = resnet.layer3  # 1024 channels, 14x14
        self.layer4 = resnet.layer4  # 2048 channels, 7x7

        # adaptive pooling to get a fixed-size feature vector for classification
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # classification head (operates on global average pooled features)
        self.cls_head = nn.Linear(2048, num_labels)

        # saliency head (operates on layer4 spatial features, upsampled to grid_size)
        # layer4 gives 7x7 spatial features, we upsample to 14x14
        self.sal_conv = nn.Conv2d(2048, 256, kernel_size=3, padding=1)
        self.sal_bn = nn.BatchNorm2d(256)
        self.sal_relu = nn.ReLU(inplace=True)
        self.sal_out = nn.Conv2d(256, 1, kernel_size=1)

    def forward(self, x):
        # backbone feature extraction
        x0 = self.layer0(x)
        x1 = self.layer1(x0)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)  # (b, 2048, 7, 7)

        # classification branch
        pooled = self.avgpool(x4).flatten(1)  # (b, 2048)
        logits = self.cls_head(pooled)  # (b, num_labels)

        # saliency branch
        sal = self.sal_conv(x4)
        sal = self.sal_bn(sal)
        sal = self.sal_relu(sal)
        sal = self.sal_out(sal)  # (b, 1, 7, 7)
        # upsample to grid size
        sal = nn.functional.interpolate(sal, size=(self.grid_size, self.grid_size),
                                        mode="bilinear", align_corners=False)
        # softmax over spatial locations for probability distribution
        b, c, h, w = sal.shape
        sal_flat = sal.view(b, -1)  # (b, grid_size*grid_size)
        sal_flat = torch.softmax(sal_flat, dim=-1)
        sal_grid = sal_flat.view(b, 1, h, w)  # (b, 1, 14, 14)

        return logits, sal_grid

    def get_feature_maps(self, x):
        """Extract feature maps from each ResNet layer for PEEK analysis."""
        features = {}
        x0 = self.layer0(x)
        features["layer0"] = x0

        x1 = self.layer1(x0)
        features["layer1"] = x1

        x2 = self.layer2(x1)
        features["layer2"] = x2

        x3 = self.layer3(x2)
        features["layer3"] = x3

        x4 = self.layer4(x3)
        features["layer4"] = x4

        return features

    def get_gradcam_target_layer(self):
        """Return the target layer for Grad-CAM (last conv layer)."""
        return self.layer4


def build_model(mode="multitask", num_labels=NUM_LABELS, pretrained=True):
    model = CNNMultiTask(num_labels=num_labels, pretrained=pretrained)
    return model, mode
