"""
Loss functions for TAPE (ECCV 2022, arXiv:2203.06074):
  1. Charbonnier / L1 pixel reconstruction loss
  2. Edge / Gradient L1 loss (preserves sharp object boundaries for YOLO detection & segmentation)
  3. Perceptual loss (VGG19 feature distance)
  4. Pixel/Token-wise Contrastive Loss (InfoNCE) aligning Transformer decoded tokens with
     clean natural image prior representations extracted by the Prior Learning Module (PLM).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PixelWiseContrastiveLoss(nn.Module):
    """
    Token/Pixel-wise InfoNCE Contrastive Loss from TAPE Stage 1:
    Pulls each restored spatial token z_i toward its matching clean natural image prior token z_i^+
    from the PLM, while pushing away mismatched tokens z_j^- across the batch/spatial positions.
    """

    def __init__(self, temperature: float = 0.1, num_samples: int = 64):
        super().__init__()
        self.temperature = temperature
        self.num_samples = num_samples

    def forward(self, pred_tokens: torch.Tensor, clean_prior_tokens: torch.Tensor) -> torch.Tensor:
        # pred_tokens, clean_prior_tokens: (B, N, D)
        B, N, D = pred_tokens.shape
        device = pred_tokens.device

        # Subsample spatial locations for efficient contrastive computation
        k = min(self.num_samples, N)
        idx = torch.randperm(N, device=device)[:k]

        q = F.normalize(pred_tokens[:, idx, :].reshape(B * k, D), dim=-1)
        pos = F.normalize(clean_prior_tokens[:, idx, :].reshape(B * k, D), dim=-1)

        logits = torch.matmul(q, pos.transpose(0, 1)) / self.temperature  # (B*k, B*k)
        labels = torch.arange(B * k, device=device)
        return F.cross_entropy(logits, labels)


class TAPELoss(nn.Module):
    def __init__(
        self,
        l1_weight: float = 1.0,
        edge_weight: float = 0.05,
        perceptual_weight: float = 0.04,
        contrastive_weight: float = 0.05,
    ):
        super().__init__()
        self.l1_weight = l1_weight
        self.edge_weight = edge_weight
        self.perceptual_weight = perceptual_weight
        self.contrastive_weight = contrastive_weight
        self.contrastive = PixelWiseContrastiveLoss(temperature=0.1, num_samples=64)

    @staticmethod
    def _charbonnier_l1(
        pred: torch.Tensor,
        target: torch.Tensor,
        sample_weights: torch.Tensor = None,
        eps: float = 1e-3,
    ) -> torch.Tensor:
        per_pixel = torch.sqrt((pred - target) ** 2 + eps * eps)
        if sample_weights is not None:
            per_sample = per_pixel.mean(dim=(1, 2, 3))
            return (per_sample * sample_weights).mean()
        return torch.mean(per_pixel)

    @staticmethod
    def _edge_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
        dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
        return F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        pred_tokens: torch.Tensor = None,
        clean_prior_tokens: torch.Tensor = None,
        plm=None,
        use_contrastive: bool = True,
        sample_weights: torch.Tensor = None,
    ):
        loss_l1 = self._charbonnier_l1(pred, target, sample_weights=sample_weights)
        loss_edge = self._edge_loss(pred, target)
        total = self.l1_weight * loss_l1 + self.edge_weight * loss_edge

        loss_perc = torch.tensor(0.0, device=pred.device)
        if plm is not None and self.perceptual_weight > 0:
            pf1, pf2 = plm.extract_vgg_features(pred)
            tf1, tf2 = plm.extract_vgg_features(target)
            loss_perc = F.l1_loss(pf1, tf1) + 0.5 * F.l1_loss(pf2, tf2)
            total = total + self.perceptual_weight * loss_perc

        loss_con = torch.tensor(0.0, device=pred.device)
        if (
            use_contrastive
            and self.contrastive_weight > 0
            and pred_tokens is not None
            and clean_prior_tokens is not None
        ):
            loss_con = self.contrastive(pred_tokens, clean_prior_tokens)
            total = total + self.contrastive_weight * loss_con

        return total, {
            "total": float(total.detach().item()),
            "l1": float(loss_l1.detach().item()),
            "edge": float(loss_edge.detach().item()),
            "perc": float(loss_perc.detach().item()),
            "contrast": float(loss_con.detach().item()),
        }
