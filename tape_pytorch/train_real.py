"""
Two-stage TAPE training on the real datasets prepared by data/prepare_real.py.

  Stage 1  task-agnostic pre-training: L1 + edge + pixel-wise contrastive loss (PLM on clean images)
  Stage 2  restoration fine-tuning: L1 + edge, learning rate decays to almost zero

Each batch mixes the five tasks in equal parts. The kept checkpoint is the one with the best mean PSNR on
validation crops taken from TRAINING images; the test sets are only read by evaluate_real.py.
Progress is saved every --save-every steps, run the same command again to continue.

Usage:  python -u train_real.py --stage1 15000 --stage2 35000
"""

import argparse
import copy
import ctypes
import json
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch

from data.prepare_real import open_bank
from models.losses import TAPELoss
from models.plm import PriorLearningModule
from models.tape_net import TAPENet, TAPENetConfig

TASKS = {
    "denoise_sidd": ["sidd"],
    "derain_light_rain100l": ["rain_light"],
    "derain_heavy_rain100h": ["rain_heavy"],
    "deraindrop_raindrop": ["raindrop"],
    "demoire_tip2018": ["tip", "tip_native"],
}
CKPT = Path(__file__).resolve().parent / "checkpoints" / "real"


class Batches:
    """Reads random pairs from the memory-mapped banks in background threads."""

    def __init__(self, per_task: int, seed: int, threads: int = 3):
        self.banks = [[open_bank(f"{b}_train") for b in names] for names in TASKS.values()]
        self.per_task = per_task
        self.starved = 0  # steps that had to wait for the disk
        self.q: queue.Queue = queue.Queue(maxsize=12)
        for k in range(threads):
            threading.Thread(target=self._work, args=(np.random.default_rng([seed, k]),), daemon=True).start()

    def _work(self, rng):
        while True:
            deg, clean = [], []
            for task in self.banks:
                for _ in range(self.per_task):
                    d, c = task[int(rng.integers(len(task)))]
                    i = int(rng.integers(len(d)))
                    deg.append(d[i])
                    clean.append(c[i])
            self.q.put((torch.from_numpy(np.stack(deg)).pin_memory(), torch.from_numpy(np.stack(clean)).pin_memory()))

    def next(self, device):
        self.starved += self.q.empty()
        deg, clean = self.q.get()
        x = torch.stack([deg.to(device, non_blocking=True), clean.to(device, non_blocking=True)])
        x = x.permute(0, 1, 4, 2, 3).float().div_(255.0)  # (2, B, 3, H, W)
        if torch.rand(()) < 0.5:
            x = x.flip(-1)
        if torch.rand(()) < 0.5:
            x = x.flip(-2)
        if torch.rand(()) < 0.5:
            x = x.transpose(-1, -2)
        return x[0].contiguous(), x[1].contiguous()


@torch.no_grad()
def validate(model, device) -> dict:
    model.eval()
    out = {}
    for task, names in TASKS.items():
        scores = []
        for name in names:
            deg, clean = open_bank(f"{name}_val")
            for i in range(0, len(deg), 20):
                d, c = (torch.from_numpy(np.array(b[i : i + 20])).to(device).permute(0, 3, 1, 2).float() / 255 for b in (deg, clean))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p = model(d)
                mse = ((p.float().clamp(0, 1) * 255).round() / 255 - c).pow(2).mean((1, 2, 3)).clamp_min(1e-10)
                scores += (-10 * mse.log10()).tolist()
        out[task] = float(np.mean(scores))
    out["mean"] = float(np.mean(list(out.values())))
    return out


def lr_at(step: int, total: int, base: float, final: float, warmup: int = 500) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return final + 0.5 * (base - final) * (1 + np.cos(np.pi * t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", type=int, default=15000)
    ap.add_argument("--stage2", type=int, default=35000)
    ap.add_argument("--per-task", type=int, default=3)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--bench", type=int, default=0, help="time this many steps, save nothing")
    args = ap.parse_args()

    device = torch.device("cuda")
    if os.name == "nt":  # below-normal priority, so the PC stays usable during a long run
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(7)
    CKPT.mkdir(parents=True, exist_ok=True)

    cfg = TAPENetConfig()
    model = TAPENet(cfg).to(device, memory_format=torch.channels_last)
    ema = copy.deepcopy(model).requires_grad_(False)
    plm = PriorLearningModule(embed_dim=cfg.embed_dim, token_grid=cfg.token_grid, pretrained=True).to(device)
    # The VGG features are the target of the contrastive loss: random weights would be useless
    assert float(plm.vgg_stage1[0].weight.std()) > 0.1, "VGG19 pre-trained weights were not loaded"

    params = list(model.parameters()) + list(plm.prior_projector.parameters())
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4, betas=(0.9, 0.99))
    losses = {
        1: TAPELoss(l1_weight=1.0, edge_weight=0.05, perceptual_weight=0.0, contrastive_weight=0.02),
        2: TAPELoss(l1_weight=1.0, edge_weight=0.05, perceptual_weight=0.0, contrastive_weight=0.0),
    }
    step, best, spent, log = 0, -1.0, 0.0, []
    last = CKPT / "last.pt"
    if last.exists() and not args.bench:
        s = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(s["model"]); ema.load_state_dict(s["ema"]); plm.prior_projector.load_state_dict(s["proj"]); opt.load_state_dict(s["opt"])
        step, best, spent, log = s["step"], s["best"], s["spent"], s["log"]
        print(f"continue from step {step}", flush=True)

    total = args.stage1 + args.stage2
    batches = Batches(args.per_task, seed=1000 + step)
    t0 = time.time()
    run = torch.zeros((), device=device)
    while step < (args.bench or total):
        stage = 1 if step < args.stage1 else 2
        lr = lr_at(step, args.stage1, 4e-4, 2e-4) if stage == 1 else lr_at(step - args.stage1, args.stage2, 3e-4, 1e-6, 1)
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        deg, clean = batches.next(device)
        deg = deg.to(memory_format=torch.channels_last)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if stage == 1:
                pred, tokens, _ = model(deg, return_tokens=True)
                prior, _ = plm(clean)
                loss, _ = losses[1](pred.float(), clean, pred_tokens=tokens.float(), clean_prior_tokens=prior.float(), plm=plm)
            else:
                loss, _ = losses[2](model(deg).float(), clean, use_contrastive=False)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if torch.isfinite(norm):
            opt.step()
        with torch.no_grad():
            decay = min(0.999, (1 + step) / (10 + step))
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - decay)
        run += loss.detach()
        step += 1

        if args.bench:
            if step == 20:
                torch.cuda.synchronize(); t0 = time.time()
            continue
        if step % args.save_every == 0 or step == total:
            v = validate(ema, device)
            now = spent + time.time() - t0
            row = {"step": step, "stage": stage, "lr": lr, "loss": float(run) / args.save_every, "seconds": now, **v}
            assert np.isfinite(row["loss"]), "loss is not finite"
            log.append(row)
            run.zero_()
            tag = ""
            if v["mean"] > best:
                best, tag = v["mean"], " *best"
                torch.save({"stage": stage, "epoch": step, "config": cfg.__dict__, "model_state_dict": ema.state_dict(), "eval_summary": v}, CKPT / "best.pt")
            tmp = last.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "proj": plm.prior_projector.state_dict(), "opt": opt.state_dict(), "step": step, "best": best, "spent": now, "log": log}, tmp)
            tmp.replace(last)
            (CKPT / "log.json").write_text(json.dumps(log, indent=1))
            per = " ".join(f"{k.split('_')[0]}{'H' if 'heavy' in k else 'L' if 'light' in k else ''}={x:.2f}" for k, x in v.items() if k != "mean")
            print(f"[S{stage} {step}/{total}] {now/60:.1f} min loss={row['loss']:.4f} val={v['mean']:.3f} | {per}{tag}", flush=True)
    if args.bench:
        torch.cuda.synchronize()
        dt = time.time() - t0
        n = args.bench - 20
        print(f"{n/dt:.2f} steps/s, {n*args.per_task*5/dt:.0f} images/s, peak {torch.cuda.max_memory_allocated()/1e6:.0f} MB, {batches.starved} steps waited for data", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
