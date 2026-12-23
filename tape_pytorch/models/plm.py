"""
Prior Learning Module (PLM) for TAPE (ECCV 2022, arXiv:2203.06074).

During Stage 1 (Task-Agnostic Pre-training), PLM extracts high-level natural image
representations from clean images using VGG19 features and aligns the Transformer's
learnable Prior Queries via a pixel/token-wise contrastive loss (InfoNCE).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class PriorLearningModule(nn.Module):
    """
    Extracts natural image prior representations from clean images during training
    (Section 3.2 of TAPE: Task-Agnostic Prior Embedding for Image Restoration).
    """

    def __init__(self, embed_dim: int = 128, token_grid: int = 16, pretrained: bool = True):
        super().__init__()
        self.embed_dim = embed_dim
        self.token_grid = token_grid

        try:
            weights = models.VGG19_Weights.DEFAULT if pretrained else None
            vgg = models.vgg19(weights=weights).features
        except Exception:
            vgg = models.vgg19(weights=None).features

        # Extract features up to relu3_4 (index 18 -> 256 channels, stride 4)
        # and relu4_2 (index 23 -> 512 channels, stride 8)
        self.vgg_stage1 = nn.Sequential(*list(vgg.children())[:18])
        self.vgg_stage2 = nn.Sequential(*list(vgg.children())[18:23])

        for p in self.vgg_stage1.parameters():
            p.requires_grad = False
        for p in self.vgg_stage2.parameters():
            p.requires_grad = False

        # ImageNet normalization buffers
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # Project VGG natural image features into the Transformer prior space (D = embed_dim)
        self.prior_projector = nn.Sequential(
            nn.Conv2d(512, embed_dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1),
        )

    def forward(self, clean_img: torch.Tensor):
        """
        Args:
            clean_img: Clean natural image tensor of shape (B, 3, H, W) in [0, 1].
        Returns:
            prior_tokens: Natural image prior tokens (B, token_grid*token_grid, embed_dim).
            vgg_feats: Tuple of intermediate VGG features (f1, f2) for perceptual loss.
        """
        x = (clean_img - self.mean) / self.std
        with torch.no_grad():
            f1 = self.vgg_stage1(x)
            f2 = self.vgg_stage2(f1)

        proj = self.prior_projector(f2)  # (B, D, H/8, W/8)
        pooled = F.adaptive_avg_pool2d(proj, (self.token_grid, self.token_grid))  # (B, D, G, G)
        prior_tokens = pooled.flatten(2).transpose(1, 2)  # (B, G*G, D)
        return prior_tokens, (f1, f2)

    @torch.no_grad()
    def extract_vgg_features(self, img: torch.Tensor):
        x = (img - self.mean) / self.std
        f1 = self.vgg_stage1(x)
        f2 = self.vgg_stage2(f1)
        return f1, f2
