"""
PSNR and SSIM on the real test sets, with the same 256x256 tiling as the app.
Usage:  python evaluate_real.py checkpoints/real/best.pt [output.json]
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data.real_test import SETS
from models.tape_net import TAPENet, TAPENetConfig
from train_tape import restore_arbitrary_image_tiled

DEVICE = torch.device("cuda")


def ssim(a: torch.Tensor, b: torch.Tensor) -> float:
    """Wang et al.: 11x11 Gaussian window, sigma 1.5, valid region, mean over RGB. Inputs (1,3,H,W) in 0..255."""
    g = torch.exp(-((torch.arange(11, device=a.device, dtype=torch.float64) - 5) ** 2) / 4.5)
    k = (g[:, None] * g[None] / g.sum() ** 2).expand(3, 1, 11, 11)
    blur = lambda x: F.conv2d(x, k, groups=3)
    a, b = a.double(), b.double()
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma**2, blur(b * b) - mb**2, blur(a * b) - ma * mb
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float((((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))).mean())


def score(x: np.ndarray, y: np.ndarray):
    a, b = (torch.from_numpy(np.array(i)).to(DEVICE).permute(2, 0, 1)[None].float() for i in (x, y))
    mse = float((a - b).pow(2).mean())
    return 10 * np.log10(255.0**2 / max(mse, 1e-9)), ssim(a, b)


def main():
    ckpt = torch.load(sys.argv[1], map_location=DEVICE, weights_only=False)
    model = TAPENet(TAPENetConfig(**ckpt["config"])).to(DEVICE).eval()
    model.load_state_dict(ckpt["model_state_dict"])
    out = {}
    for name, pairs in SETS.items():
        rows = []
        for _, deg, clean in pairs():
            res, _ = restore_arbitrary_image_tiled(model, deg.astype(np.float32) / 255.0, DEVICE)
            rows.append(score(deg, clean) + score((res * 255).round().astype(np.uint8), clean))
        m = np.mean(rows, axis=0)
        worse = float(np.mean([r[2] < r[0] for r in rows]))
        out[name] = dict(images=len(rows), psnr_before=m[0], ssim_before=m[1], psnr_after=m[2], ssim_after=m[3], share_worse=worse)
        print(f"{name:24s} n={len(rows):4d}  PSNR {m[0]:5.2f} -> {m[2]:5.2f}  SSIM {m[1]:.4f} -> {m[3]:.4f}  images made worse {worse:.0%}", flush=True)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
        Path(sys.argv[2]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
