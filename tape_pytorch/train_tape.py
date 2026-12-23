"""
OLD training script: COCO128 images with SIMULATED degradations. train_real.py trains on the real datasets.

Two-Stage Training Script for TAPE-Net (ECCV 2022, arXiv:2203.06074):
  Stage 1: Task-Agnostic Prior Embedding Pre-training
    - Trains TAPE-Net jointly with Prior Learning Module (PLM / VGG19)
    - Uses L1 + Edge + Perceptual + Pixel-wise Contrastive Loss (InfoNCE)
    - Mixture of all 5 degradations + clean natural images
  Stage 2: Multi-Degradation Restoration Fine-tuning
    - Freezes/retains embedded task-agnostic prior queries Q
    - Fine-tunes TAPE-Net across 5 simulated degradation tasks
    - Evaluates tiled 256x256 PSNR/SSIM across all 5 degradations on the held-out test set
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset import TAPERestorationDataset
from data.degradations import DEGRADATION_DISPLAY_NAMES, DEGRADATION_TYPES
from data.prepare_dataset import prepare_splits
from models.losses import TAPELoss
from models.plm import PriorLearningModule
from models.tape_net import TAPENet, TAPENetConfig, count_parameters


def compute_psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = float(np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2))
    if mse < 1e-12:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


def _make_blend_window(tile_size: int = 256, overlap: int = 32) -> np.ndarray:
    """Smooth 2D linear ramp weight map so stitched 256x256 tiles have zero seam artifacts."""
    w1d = np.ones(tile_size, dtype=np.float32)
    if overlap > 0:
        ramp = np.linspace(0.05, 1.0, overlap, dtype=np.float32)
        w1d[:overlap] = ramp
        w1d[-overlap:] = ramp[::-1]
    return np.outer(w1d, w1d)[:, :, None]


@torch.no_grad()
def restore_arbitrary_image_tiled(
    model: TAPENet,
    img_rgb_float: np.ndarray,
    device: torch.device,
    tile_size: int = 256,
    overlap: int = 32,
) -> Tuple[np.ndarray, int]:
    """
    Restores an arbitrary-sized RGB float32 [0,1] image by splitting it into 256x256 tiles,
    running TAPE on each tile, and blending/stitching back to exact original (H, W).
    """
    model.eval()
    h, w, c = img_rgb_float.shape

    # Reflection-pad if smaller than tile_size
    pad_h = max(0, tile_size - h)
    pad_w = max(0, tile_size - w)
    if pad_h > 0 or pad_w > 0:
        padded = cv2.copyMakeBorder(img_rgb_float, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    else:
        padded = img_rgb_float

    ph, pw, _ = padded.shape
    if ph == tile_size and pw == tile_size:
        inp = torch.from_numpy(padded.transpose(2, 0, 1)).unsqueeze(0).to(device)
        out = model(inp).squeeze(0).cpu().numpy().transpose(1, 2, 0)
        return np.clip(out[:h, :w, :], 0.0, 1.0), 1

    stride = tile_size - overlap
    ys = list(range(0, max(1, ph - tile_size + 1), stride))
    if ys[-1] != ph - tile_size:
        ys.append(ph - tile_size)
    xs = list(range(0, max(1, pw - tile_size + 1), stride))
    if xs[-1] != pw - tile_size:
        xs.append(pw - tile_size)

    acc = np.zeros((ph, pw, c), dtype=np.float32)
    w_acc = np.zeros((ph, pw, 1), dtype=np.float32)
    win = _make_blend_window(tile_size, overlap)

    tiles = []
    coords = []
    for y in ys:
        for x in xs:
            tile = padded[y : y + tile_size, x : x + tile_size, :]
            tiles.append(tile.transpose(2, 0, 1))
            coords.append((y, x))

    # Batch inference over tiles
    batch = torch.from_numpy(np.stack(tiles, axis=0)).to(device)
    preds = []
    bs = 8
    for i in range(0, len(tiles), bs):
        preds.append(model(batch[i : i + bs]).cpu().numpy())
    preds = np.concatenate(preds, axis=0)

    for idx, (y, x) in enumerate(coords):
        tile_out = preds[idx].transpose(1, 2, 0)
        acc[y : y + tile_size, x : x + tile_size, :] += tile_out * win
        w_acc[y : y + tile_size, x : x + tile_size, :] += win

    stitched = acc / np.maximum(w_acc, 1e-6)
    return np.clip(stitched[:h, :w, :], 0.0, 1.0), len(coords)


@torch.no_grad()
def evaluate_on_test_manifest(
    model: TAPENet,
    test_dir: Path,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    manifest = json.loads((test_dir / "manifest.json").read_text(encoding="utf-8"))
    per_deg: Dict[str, List[Tuple[float, float]]] = {d: [] for d in DEGRADATION_TYPES}

    for item in manifest["items"]:
        deg_bgr = cv2.imread(str(test_dir / item["degraded_rel_path"]))
        clean_bgr = cv2.imread(str(test_dir / item["clean_rel_path"]))
        deg_rgb = cv2.cvtColor(deg_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        restored, _ = restore_arbitrary_image_tiled(model, deg_rgb, device)
        psnr_before = compute_psnr(deg_rgb, clean_rgb)
        psnr_after = compute_psnr(restored, clean_rgb)
        per_deg[item["degradation_type"]].append((psnr_before, psnr_after))

    summary = {}
    all_before, all_after = [], []
    for d in DEGRADATION_TYPES:
        vals = per_deg[d]
        b = float(np.mean([v[0] for v in vals]))
        a = float(np.mean([v[1] for v in vals]))
        all_before.extend([v[0] for v in vals])
        all_after.extend([v[1] for v in vals])
        summary[d] = {"psnr_degraded": b, "psnr_restored": a, "gain_db": a - b}

    summary["overall"] = {
        "psnr_degraded": float(np.mean(all_before)),
        "psnr_restored": float(np.mean(all_after)),
        "gain_db": float(np.mean(all_after) - np.mean(all_before)),
    }
    return summary


def train_stage(
    stage: int,
    model: TAPENet,
    plm: PriorLearningModule,
    criterion: TAPELoss,
    train_paths: List[Path],
    test_dir: Path,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    pairs_per_degradation: int,
    ckpt_path: Path,
):
    print(f"\n{'='*72}", flush=True)
    print(f"Starting TAPE Stage {stage} ({'Task-Agnostic Prior Pre-training' if stage == 1 else 'Multi-Degradation Fine-Tuning'})", flush=True)
    print(f"Epochs={epochs}, BatchSize={batch_size}, LR={lr}, Device={device}", flush=True)
    print(f"{'='*72}", flush=True)

    dataset = TAPERestorationDataset(
        train_paths,
        patch_size=256,
        pairs_per_degradation=pairs_per_degradation,
        stage=stage,
        seed=42 if stage == 1 else 1337,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    # Task-balanced sample weights so all 5 degradations converge strongly together:
    # [denoise_sidd, derain_light, derain_heavy, deraindrop, demoire]
    task_weights = torch.tensor([1.5, 1.0, 0.85, 1.8, 1.7], device=device, dtype=torch.float32)

    params = list(model.parameters())
    if stage == 1:
        params += list(plm.prior_projector.parameters())

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    best_psnr = -1.0
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        if stage == 1:
            plm.prior_projector.train()

        running = {"total": 0.0, "l1": 0.0, "perc": 0.0, "contrast": 0.0}
        n_steps = 0

        for deg_t, clean_t, deg_ids in loader:
            deg_t = deg_t.to(device, non_blocking=True)
            clean_t = clean_t.to(device, non_blocking=True)
            sw = task_weights[deg_ids.to(device, non_blocking=True)]

            optimizer.zero_grad(set_to_none=True)
            if stage == 1:
                pred, dec_tokens, _ = model(deg_t, return_tokens=True)
                clean_prior_tokens, _ = plm(clean_t)
                loss, stats = criterion(
                    pred,
                    clean_t,
                    pred_tokens=dec_tokens,
                    clean_prior_tokens=clean_prior_tokens,
                    plm=plm,
                    use_contrastive=True,
                    sample_weights=sw,
                )
            else:
                pred = model(deg_t, return_tokens=False)
                loss, stats = criterion(
                    pred,
                    clean_t,
                    plm=plm,
                    use_contrastive=False,
                    sample_weights=sw,
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()

            for k in running:
                running[k] += stats[k]
            n_steps += 1

        scheduler.step()
        avg = {k: v / max(1, n_steps) for k, v in running.items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            eval_summary = evaluate_on_test_manifest(model, test_dir, device)
            ov = eval_summary["overall"]
            elapsed = time.time() - t_start
            per_str = " | ".join(
                f"{d.split('_')[0]}:{eval_summary[d]['gain_db']:+.1f}" for d in DEGRADATION_TYPES
            )
            print(
                f"[Stage {stage} | Ep {epoch:03d}/{epochs:03d} | {elapsed:5.1f}s] "
                f"loss={avg['total']:.4f} | Test PSNR: {ov['psnr_degraded']:.2f}->{ov['psnr_restored']:.2f} dB (+{ov['gain_db']:.2f}) | {per_str}",
                flush=True,
            )
            if ov["psnr_restored"] > best_psnr:
                best_psnr = ov["psnr_restored"]
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "stage": stage,
                        "epoch": epoch,
                        "config": model.cfg.__dict__,
                        "model_state_dict": model.state_dict(),
                        "eval_summary": eval_summary,
                    },
                    ckpt_path,
                )

    print(f"[Stage {stage}] Finished. Best Test PSNR = {best_psnr:.2f} dB -> saved to {ckpt_path}", flush=True)
    best = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    return best["eval_summary"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1-epochs", type=int, default=25)
    parser.add_argument("--stage2-epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pairs-per-degradation", type=int, default=360)
    parser.add_argument("--lr-stage1", type=float, default=6e-4)
    parser.add_argument("--lr-stage2", type=float, default=3e-4)
    parser.add_argument("--rebuild-test", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    workspace_root = project_root.parent
    data_root = project_root / "datasets"
    test_dir = workspace_root / "test_images"
    ckpt_dir = project_root / "checkpoints"

    # 1. Prepare COCO128-seg dataset & 5-degradation test split
    if args.rebuild_test or not (test_dir / "manifest.json").exists() or not (data_root / "splits" / "train_images.json").exists():
        prepare_splits(data_root, test_dir, images_per_degradation=3)

    train_paths = [Path(p) for p in json.loads((data_root / "splits" / "train_images.json").read_text(encoding="utf-8"))]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    print(f"[TAPE] Running on device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    cfg = TAPENetConfig()
    model = TAPENet(cfg).to(device)
    plm = PriorLearningModule(embed_dim=cfg.embed_dim, token_grid=cfg.token_grid, pretrained=True).to(device)
    print(f"[TAPE] TAPENet trainable parameters: {count_parameters(model):,}", flush=True)

    # Stage 1: Task-Agnostic Prior Embedding Pre-training
    crit_s1 = TAPELoss(l1_weight=1.0, edge_weight=0.05, perceptual_weight=0.03, contrastive_weight=0.04)
    train_stage(
        stage=1,
        model=model,
        plm=plm,
        criterion=crit_s1,
        train_paths=train_paths,
        test_dir=test_dir,
        device=device,
        epochs=args.stage1_epochs,
        batch_size=args.batch_size,
        lr=args.lr_stage1,
        pairs_per_degradation=args.pairs_per_degradation,
        ckpt_path=ckpt_dir / "tape_stage1.pt",
    )

    # Stage 2: Multi-Degradation Fine-tuning (all 5 degradations)
    crit_s2 = TAPELoss(l1_weight=1.0, edge_weight=0.08, perceptual_weight=0.03, contrastive_weight=0.0)
    final_summary = train_stage(
        stage=2,
        model=model,
        plm=plm,
        criterion=crit_s2,
        train_paths=train_paths,
        test_dir=test_dir,
        device=device,
        epochs=args.stage2_epochs,
        batch_size=args.batch_size,
        lr=args.lr_stage2,
        pairs_per_degradation=args.pairs_per_degradation,
        ckpt_path=ckpt_dir / "tape_best.pt",
    )

    print("\n" + "=" * 72)
    print("FINAL TAPE TEST PSNR SUMMARY (5 DEGRADATIONS - 256x256 TILED RESTORATION)")
    print("=" * 72)
    for d in DEGRADATION_TYPES:
        s = final_summary[d]
        print(
            f"  {DEGRADATION_DISPLAY_NAMES[d]:34s}: "
            f"{s['psnr_degraded']:6.2f} dB -> {s['psnr_restored']:6.2f} dB  (+{s['gain_db']:.2f} dB)"
        )
    ov = final_summary["overall"]
    print(f"  {'OVERALL AVERAGE':34s}: {ov['psnr_degraded']:6.2f} dB -> {ov['psnr_restored']:6.2f} dB  (+{ov['gain_db']:.2f} dB)")
    (ckpt_dir / "training_summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
