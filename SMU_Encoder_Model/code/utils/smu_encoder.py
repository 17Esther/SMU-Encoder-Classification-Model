#!/usr/bin/env python
# coding: utf-8

import torch
import torch.nn as nn
import torch.nn.functional as F

class TextureStyleEncoder(nn.Module):
    """
    The TextureStyleEncoder extracts a global style vector from an input image using
    texture matching based on Gram matrices. It applies several convolutional layers,
    a pooling layer, computes the Gram matrix of the resulting features, and then uses a
    linear projection to obtain a fixed-size style vector.
    """
    def __init__(self, in_channels=3, style_dim=256):
        super(TextureStyleEncoder, self).__init__()
        # Feature extraction layers
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True)
        )
        # Pool to reduce spatial dimensions (e.g., from 224 -> 112)
        self.pool = nn.MaxPool2d(2)
        # After pooling, features shape: [B, 256, H, W] with H and W reduced.
        # The Gram matrix will have shape [B, 256, 256]. Flatten that and reduce to style_dim.
        self.fc = nn.Linear(256 * 256, style_dim)

    def compute_gram_matrix(self, features):
        """
        Computes the Gram matrix from convolutional features.
        Args:
            features: Tensor of shape [B, C, H, W]
        Returns:
            Gram matrix of shape [B, C, C] normalized by (C*H*W)
        """
        B, C, H, W = features.shape
        features = features.view(B, C, H * W)  # flatten spatial dimensions
        gram = torch.bmm(features, features.transpose(1, 2))  # [B, C, C]
        gram = gram / (C * H * W)
        return gram

    def forward(self, x):
        x = self.conv(x)
        x = self.pool(x)  # Reduce spatial size; shape now [B, 256, H, W]
        gram = self.compute_gram_matrix(x)  # Shape: [B, 256, 256]
        gram_flat = gram.view(gram.size(0), -1)  # Flatten to [B, 256*256]
        style_vector = self.fc(gram_flat)        # Project to [B, style_dim]
        return style_vector

class ContentEncoder(nn.Module):
    """
    The ContentEncoder extracts a feature map capturing spatial and semantic details
    from the input image. Its output (a feature map) retains spatial resolution for later fusion.
    """
    def __init__(self, in_channels=3, content_dim=512):
        super(ContentEncoder, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 224 -> 112

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 112 -> 56

            nn.Conv2d(128, content_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(content_dim),
            nn.ReLU(inplace=True)
            # No further pooling to preserve spatial structure
        )

    def forward(self, x):
        content_features = self.conv(x)
        return content_features  # Expected shape: [B, content_dim, H, W]

class SMUEncoder(nn.Module):
    """
    The SMUEncoder combines both the texture-based style encoder and the content encoder.
    Given an input image, it outputs a dictionary containing:
      - "style": a global style vector obtained via texture matching (Gram matrix)
      - "content": a feature map preserving spatial structure for content information.
    """
    def __init__(self, in_channels=3, style_dim=256, content_dim=512):
        super(SMUEncoder, self).__init__()
        self.style_encoder = TextureStyleEncoder(in_channels=in_channels, style_dim=style_dim)
        self.content_encoder = ContentEncoder(in_channels=in_channels, content_dim=content_dim)

    def forward(self, x):
        style = self.style_encoder(x)
        content = self.content_encoder(x)
        return {"style": style, "content": content}

if __name__ == "__main__":
    # Test the SMUEncoder with a dummy input: Batch of 4 RGB images (224x224)
    dummy_input = torch.randn(4, 3, 224, 224)
    encoder = SMUEncoder(in_channels=3, style_dim=256, content_dim=512)
    features = encoder(dummy_input)
    print("Texture-based style feature shape:", features["style"].shape)    # Expected: [4, 256]
    print("Content feature shape:", features["content"].shape)  # Expected: [4, 512, H, W] (H and W depend on pooling)
