"""
TAPE-Net: Task-Agnostic Prior Embedding Network for Image Restoration
Compact PyTorch model based on the ideas of the ECCV 2022 paper (arXiv:2203.06074), not the authors' network:
  "TAPE: Task-Agnostic Prior Embedding for Image Restoration"

Architecture:
  1. CNN Encoder (2x 3x3 Conv stem + Multi-scale Residual Downsampling)
  2. Transformer Encoder (Multi-Head Self-Attention + FFN on 16x16 spatial tokens)
  3. Task-Agnostic Prior Embedding Bank (Learnable Prior Queries aligned with PLM)
  4. Transformer Decoder (Self-Attention + Cross-Attention with Prior Queries + FFN)
  5. CNN Decoder (Bilinear Upsampling + Skip Connections + 2x 3x3 Conv Head + Global Residual)

Designed so all inference operations map cleanly to 4D/3D FP32 TFLite GPU-compatible ops.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TAPENetConfig:
    in_channels: int = 3
    out_channels: int = 3
    base_channels: int = 32       # Full-res CNN Encoder/Decoder channels
    c1: int = 48                  # 1/2 scale (128x128)
    c2: int = 64                  # 1/4 scale (64x64)
    c3: int = 96                  # 1/8 scale (32x32)
    embed_dim: int = 128          # Transformer hidden dimension (16x16 tokens)
    num_heads: int = 4            # Multi-head attention heads (head_dim = 32)
    num_enc_layers: int = 2       # Transformer Encoder layers
    num_dec_layers: int = 2       # Transformer Decoder layers
    num_prior_queries: int = 64   # Number of task-agnostic Prior Queries Q
    ffn_ratio: int = 2            # FFN expansion ratio
    token_grid: int = 16          # 256 / 16 = 16 -> 256 tokens


class ResConvBlock(nn.Module):
    """Residual 3x3 CNN block (Conv-ReLU-Conv + residual)."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.conv1(x))
        h = self.conv2(h)
        return self.act(x + h)


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention (Self or Cross) strictly avoiding 5D tensors for TFLite GPU friendliness."""

    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        # query: (B, Nq, D), key/value: (B, Nk, D)
        B, Nq, D = query.shape
        Nk = key.shape[1]
        H = self.num_heads
        dh = self.head_dim

        q = self.q_proj(query).view(B, Nq, H, dh).transpose(1, 2)  # (B, H, Nq, dh)
        k = self.k_proj(key).view(B, Nk, H, dh).transpose(1, 2)    # (B, H, Nk, dh)
        v = self.v_proj(value).view(B, Nk, H, dh).transpose(1, 2)  # (B, H, Nk, dh)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale   # (B, H, Nq, Nk)
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)                                 # (B, H, Nq, dh)
        out = out.transpose(1, 2).contiguous().view(B, Nq, D)      # (B, Nq, D)
        return self.out_proj(out)


class TransformerEncoderLayer(nn.Module):
    """Pre-LN Transformer Encoder block."""

    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-5)
        self.self_attn = MultiHeadAttention(embed_dim, num_heads)
        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-5)
        self.ffn_fc1 = nn.Linear(embed_dim, ffn_dim, bias=True)
        self.ffn_act = nn.LeakyReLU(0.1, inplace=True)
        self.ffn_fc2 = nn.Linear(ffn_dim, embed_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.self_attn(h, h, h)
        h2 = self.norm2(x)
        x = x + self.ffn_fc2(self.ffn_act(self.ffn_fc1(h2)))
        return x


class TransformerDecoderLayer(nn.Module):
    """
    Pre-LN Transformer Decoder block with Prior Query Cross-Attention.
    Fuses task-agnostic Prior Queries Q into the encoded degraded image tokens.
    """

    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-5)
        self.self_attn = MultiHeadAttention(embed_dim, num_heads)

        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-5)
        self.prior_norm = nn.LayerNorm(embed_dim, eps=1e-5)
        self.cross_attn = MultiHeadAttention(embed_dim, num_heads)

        self.norm3 = nn.LayerNorm(embed_dim, eps=1e-5)
        self.ffn_fc1 = nn.Linear(embed_dim, ffn_dim, bias=True)
        self.ffn_act = nn.LeakyReLU(0.1, inplace=True)
        self.ffn_fc2 = nn.Linear(ffn_dim, embed_dim, bias=True)

    def forward(self, x: torch.Tensor, prior_queries: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.self_attn(h, h, h)

        hq = self.norm2(x)
        hp = self.prior_norm(prior_queries)
        x = x + self.cross_attn(hq, hp, hp)

        h3 = self.norm3(x)
        x = x + self.ffn_fc2(self.ffn_act(self.ffn_fc1(h3)))
        return x


class TAPENet(nn.Module):
    """
    TAPE-Net: Hybrid CNN-Transformer Encoder-Decoder with Task-Agnostic Prior Embedding.
    Input:  (B, 3, 256, 256) in [0, 1]
    Output: (B, 3, 256, 256) in [0, 1]
    """

    def __init__(self, cfg: Optional[TAPENetConfig] = None):
        super().__init__()
        self.cfg = cfg or TAPENetConfig()
        c0 = self.cfg.base_channels
        c1 = self.cfg.c1
        c2 = self.cfg.c2
        c3 = self.cfg.c3
        D = self.cfg.embed_dim
        ffn_dim = D * self.cfg.ffn_ratio
        G = self.cfg.token_grid

        # 1. CNN Encoder (2x 3x3 Conv stem as described in TAPE paper + hierarchical downsampling)
        self.enc_stem1 = nn.Conv2d(self.cfg.in_channels, c0, kernel_size=3, padding=1)
        self.enc_stem2 = nn.Conv2d(c0, c0, kernel_size=3, padding=1)
        self.enc_res0 = ResConvBlock(c0)

        self.down1 = nn.Conv2d(c0, c1, kernel_size=3, stride=2, padding=1)   # 128x128
        self.enc_res1 = ResConvBlock(c1)

        self.down2 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)   # 64x64
        self.enc_res2 = ResConvBlock(c2)

        self.down3 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)   # 32x32
        self.enc_res3 = ResConvBlock(c3)

        self.down4 = nn.Conv2d(c3, D, kernel_size=3, stride=2, padding=1)    # 16x16 (256 tokens)

        # Positional Embedding for 16x16 tokens
        self.pos_embed = nn.Parameter(torch.randn(1, G * G, D) * 0.02)

        # 2. Transformer Encoder
        self.transformer_encoder = nn.ModuleList([
            TransformerEncoderLayer(D, self.cfg.num_heads, ffn_dim)
            for _ in range(self.cfg.num_enc_layers)
        ])

        # 3. Task-Agnostic Prior Embedding Queries Q (embedded during Stage 1 PLM pre-training)
        self.prior_queries = nn.Parameter(torch.randn(1, self.cfg.num_prior_queries, D) * 0.02)
        self.prior_adapt_attn = MultiHeadAttention(D, self.cfg.num_heads)
        self.prior_adapt_norm = nn.LayerNorm(D, eps=1e-5)

        # 4. Transformer Decoder (injects prior queries via cross-attention)
        self.transformer_decoder = nn.ModuleList([
            TransformerDecoderLayer(D, self.cfg.num_heads, ffn_dim)
            for _ in range(self.cfg.num_dec_layers)
        ])
        self.dec_token_norm = nn.LayerNorm(D, eps=1e-5)

        # 5. CNN Decoder (Multi-scale skip fusion + 2x 3x3 Conv output head)
        self.up4_fuse = nn.Conv2d(D + c3, c3, kernel_size=3, padding=1)
        self.dec_res3 = ResConvBlock(c3)

        self.up3_fuse = nn.Conv2d(c3 + c2, c2, kernel_size=3, padding=1)
        self.dec_res2 = ResConvBlock(c2)

        self.up2_fuse = nn.Conv2d(c2 + c1, c1, kernel_size=3, padding=1)
        self.dec_res1 = ResConvBlock(c1)

        self.up1_fuse = nn.Conv2d(c1 + c0, c0, kernel_size=3, padding=1)
        self.dec_res0 = ResConvBlock(c0)

        # Final 2x 3x3 CNN Decoder head (predicts residual)
        self.dec_head1 = nn.Conv2d(c0, c0, kernel_size=3, padding=1)
        self.dec_head2 = nn.Conv2d(c0, self.cfg.out_channels, kernel_size=3, padding=1)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(
        self, x: torch.Tensor, return_tokens: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, H, W = x.shape

        # --- CNN Encoder ---
        e0 = self.act(self.enc_stem1(x))
        e0 = self.act(self.enc_stem2(e0))
        s0 = self.enc_res0(e0)                         # (B, c0, H, W)

        s1 = self.enc_res1(self.act(self.down1(s0)))   # (B, c1, H/2, W/2)
        s2 = self.enc_res2(self.act(self.down2(s1)))   # (B, c2, H/4, W/4)
        s3 = self.enc_res3(self.act(self.down3(s2)))   # (B, c3, H/8, W/8)
        b4 = self.act(self.down4(s3))                  # (B, D, H/16, W/16)

        G_h, G_w = b4.shape[2], b4.shape[3]
        tokens = b4.flatten(2).transpose(1, 2)         # (B, G_h*G_w, D)
        if tokens.shape[1] == self.pos_embed.shape[1]:
            tokens = tokens + self.pos_embed
        else:
            pe = self.pos_embed.transpose(1, 2).view(1, -1, self.cfg.token_grid, self.cfg.token_grid)
            pe = F.interpolate(pe, size=(G_h, G_w), mode="bilinear", align_corners=False)
            tokens = tokens + pe.flatten(2).transpose(1, 2)

        # --- Transformer Encoder ---
        for layer in self.transformer_encoder:
            tokens = layer(tokens)

        # --- Task-Agnostic Prior Query Adaptation ---
        q_bank = self.prior_queries.expand(B, -1, -1)  # (B, M, D)
        q_norm = self.prior_adapt_norm(q_bank)
        prior_q = q_bank + self.prior_adapt_attn(q_norm, tokens, tokens)

        # --- Transformer Decoder (Prior Embedding Fusion) ---
        dec_tokens = tokens
        for layer in self.transformer_decoder:
            dec_tokens = layer(dec_tokens, prior_q)
        dec_tokens = self.dec_token_norm(dec_tokens)

        # Reshape tokens back to spatial feature map (B, D, G_h, G_w)
        d4 = dec_tokens.transpose(1, 2).contiguous().view(B, self.cfg.embed_dim, G_h, G_w)

        # --- CNN Decoder ---
        u3 = F.interpolate(d4, size=s3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec_res3(self.act(self.up4_fuse(torch.cat([u3, s3], dim=1))))

        u2 = F.interpolate(d3, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec_res2(self.act(self.up3_fuse(torch.cat([u2, s2], dim=1))))

        u1 = F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec_res1(self.act(self.up2_fuse(torch.cat([u1, s1], dim=1))))

        u0 = F.interpolate(d1, size=s0.shape[-2:], mode="bilinear", align_corners=False)
        d0 = self.dec_res0(self.act(self.up1_fuse(torch.cat([u0, s0], dim=1))))

        # 2x 3x3 Conv Decoder head + Global Residual
        res = self.dec_head2(self.act(self.dec_head1(d0)))
        out = torch.clamp(x + res, 0.0, 1.0)

        if return_tokens:
            return out, dec_tokens, prior_q
        return out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
