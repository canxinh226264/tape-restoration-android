"""
High-speed PyTorch Dataset for TAPE two-stage training:
Pre-generates a balanced bank of degraded/clean 256x256 RGB pairs across ALL 5 TAPE degradations
using multi-threaded CPU workers, then applies fast random flips during epochs so the RTX 4060 GPU
trains at full speed (~1.5s/epoch instead of CPU bottleneck!).
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .degradations import DEGRADATION_TYPES, apply_degradation


class TAPERestorationDataset(Dataset):
    def __init__(
        self,
        image_paths: List[Path],
        patch_size: int = 256,
        pairs_per_degradation: int = 360,
        stage: int = 1,
        seed: int = 42,
    ):
        self.patch_size = patch_size
        self.stage = stage

        # Load clean source images
        clean_imgs: List[np.ndarray] = []
        for p in image_paths:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            if h < patch_size or w < patch_size:
                scale = max(patch_size / h, patch_size / w) * 1.05
                rgb = cv2.resize(
                    rgb, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC
                )
            clean_imgs.append(rgb)

        if not clean_imgs:
            raise RuntimeError("No valid training images loaded.")

        tasks = []
        idx = 0
        for deg_idx, deg_name in enumerate(DEGRADATION_TYPES):
            for k in range(pairs_per_degradation):
                img_i = (k + deg_idx * 17) % len(clean_imgs)
                tasks.append((idx, img_i, deg_idx, deg_name, seed + idx * 31))
                idx += 1

        def _build_pair(args):
            _, img_i, deg_idx, deg_name, s = args
            rng = np.random.default_rng(s)
            img = clean_imgs[img_i]
            h, w = img.shape[:2]
            top = int(rng.integers(0, h - patch_size + 1))
            left = int(rng.integers(0, w - patch_size + 1))
            clean_u8 = np.ascontiguousarray(img[top : top + patch_size, left : left + patch_size])
            clean_f = clean_u8.astype(np.float32) / 255.0

            # In Stage 1 (Task-Agnostic Pre-training), 10% clean identity helps embed clean prior
            if stage == 1 and rng.random() < 0.10:
                deg_u8 = clean_u8
            else:
                sev = float(rng.uniform(0.80, 1.25))
                deg_f = apply_degradation(clean_f, deg_name, rng=rng, severity=sev)
                deg_u8 = np.clip(deg_f * 255.0 + 0.5, 0, 255).astype(np.uint8)
            return deg_u8, clean_u8, deg_idx

        print(
            f"[Dataset] Pre-generating {len(tasks)} balanced 256x256 pairs "
            f"({pairs_per_degradation}/degradation x 5) for Stage {stage}...",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(_build_pair, tasks))

        self.deg_bank = [r[0] for r in results]
        self.clean_bank = [r[1] for r in results]
        self.deg_ids = [r[2] for r in results]
        print(f"[Dataset] Ready: {len(self.deg_bank)} cached pairs in RAM.", flush=True)

    def __len__(self) -> int:
        return len(self.deg_bank)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        deg_u8 = self.deg_bank[idx]
        clean_u8 = self.clean_bank[idx]
        deg_id = self.deg_ids[idx]

        # Fast online augmentation (random horizontal flip)
        if np.random.random() < 0.5:
            deg_u8 = np.ascontiguousarray(deg_u8[:, ::-1, :])
            clean_u8 = np.ascontiguousarray(clean_u8[:, ::-1, :])

        deg_t = torch.from_numpy(deg_u8.transpose(2, 0, 1)).float().div_(255.0)
        clean_t = torch.from_numpy(clean_u8.transpose(2, 0, 1)).float().div_(255.0)
        return deg_t, clean_t, deg_id
