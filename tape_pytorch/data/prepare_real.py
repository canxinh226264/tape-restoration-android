"""
Builds the training banks from the real datasets of the TAPE paper. Rain100L/H stand in for Rain200L/H,
whose official download is gone.

  denoise     SIDD-Medium sRGB, 320 pairs          -> test: the 1280 SIDD validation blocks
  rain heavy  Rain100H (RainTrainH, 1254 pairs)    -> test: Rain100H, 100 pairs
  rain light  Rain100L (RainTrainL, 200 pairs)     -> test: Rain100L, 100 pairs
  raindrop    Qian et al. 2018, 861 pairs          -> test: test_a, 58 pairs
  demoire     TIP2018, 10000 pairs                 -> test: 200 other pairs

Banks are uint8 arrays (N, 256, 256, 3) in RGB, memory-mapped during training.
A pair whose background also appears in a test set is never used for training.

Usage:  python -m data.prepare_real sidd raindrop rain_heavy rain_light tip  (any subset, can run in parallel)
"""

import json
import re
import sys
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "datasets"
RAW, OUT = ROOT / "real_raw", ROOT / "real"
P = 256
VAL_PER_TASK = 40  # training images held out to choose the checkpoint, never the test set
cv2.setNumThreads(1)


def decode(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("cannot decode image")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 100.0 if mse < 1e-9 else float(10 * np.log10(255.0**2 / mse))


def thumb(img: np.ndarray) -> np.ndarray:
    """Normalised 24x24 grey thumbnail; the dot product of two thumbs is their correlation."""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (24, 24), interpolation=cv2.INTER_AREA)
    g = g.astype(np.float32).ravel()
    g -= g.mean()
    return g / (np.linalg.norm(g) + 1e-6)


def duplicates(train: np.ndarray, test: np.ndarray, threshold: float = 0.97) -> np.ndarray:
    """True for each training thumb that shows the same scene as some test thumb."""
    return (train @ test.T).max(axis=1) > threshold


def crops(deg: np.ndarray, clean: np.ndarray, n: int, rng: np.random.Generator):
    h, w = clean.shape[:2]
    for _ in range(n):
        y, x = int(rng.integers(0, h - P + 1)), int(rng.integers(0, w - P + 1))
        yield deg[y : y + P, x : x + P], clean[y : y + P, x : x + P]


class Bank:
    """Writes <name>_deg.npy and <name>_clean.npy, sized exactly to what was added."""

    def __init__(self, name: str, capacity: int):
        OUT.mkdir(parents=True, exist_ok=True)
        self.name, self.n = name, 0
        self.tmp = [OUT / f"{name}_{k}.tmp" for k in ("deg", "clean")]
        self.files = [open(t, "wb") for t in self.tmp]
        self.capacity = capacity

    def add(self, deg: np.ndarray, clean: np.ndarray):
        assert deg.shape == clean.shape == (P, P, 3) and self.n < self.capacity
        self.files[0].write(np.ascontiguousarray(deg).tobytes())
        self.files[1].write(np.ascontiguousarray(clean).tobytes())
        self.n += 1

    def close(self):
        for f, t in zip(self.files, self.tmp):
            f.close()
            dst = t.with_suffix(".bin")
            dst.unlink(missing_ok=True)
            t.rename(dst)
        print(f"[{self.name}] {self.n} pairs of {P}x{P}", flush=True)


def open_bank(name: str):
    return [np.memmap(OUT / f"{name}_{k}.bin", dtype=np.uint8, mode="r").reshape(-1, P, P, 3) for k in ("deg", "clean")]


class PatchFile:
    """One bank file, read patch by patch. Random access through a memory map keeps every page it touched in the
    process: with 21 GB of banks a long training run slowly used up the RAM of the whole PC."""

    def __init__(self, path):
        self.file = open(path, "rb", buffering=0)
        self.count = Path(path).stat().st_size // (P * P * 3)

    def __len__(self):
        return self.count

    def __getitem__(self, i: int) -> np.ndarray:
        if not 0 <= i < self.count:
            raise IndexError(i)
        self.file.seek(i * P * P * 3)
        return np.frombuffer(self.file.read(P * P * 3), np.uint8).reshape(P, P, 3)


def open_patches(name: str):
    """(degraded, clean) files of a bank. A file has one read position, so every thread must open its own."""
    return [PatchFile(OUT / f"{name}_{k}.bin") for k in ("deg", "clean")]


def split_scenes(items: list, scene_of: list, seed: int, count_val: int = VAL_PER_TASK):
    """Holds out about count_val items as whole scenes, so validation never shares a scene with training."""
    rng = np.random.default_rng(seed)
    scenes = sorted(set(scene_of))
    held, count = set(), 0
    for k in rng.permutation(len(scenes)):
        if count >= count_val:
            break
        held.add(scenes[k])
        count += scene_of.count(scenes[k])
    val = [x for x, s in zip(items, scene_of) if s in held][:count_val]
    return [x for x, s in zip(items, scene_of) if s not in held], val


def build(name: str, train: list, val: list, load, per_image: int, seed: int, workers: int = 4) -> None:
    """Writes random crops of each pair to the <name>_train and <name>_val banks."""
    rng = np.random.default_rng(seed)
    for part, items, n in (("val", val, 1), ("train", train, per_image)):
        bank = Bank(f"{name}_{part}", 10**6)
        with ThreadPoolExecutor(workers) as ex:
            for start in range(0, len(items), workers):  # small chunks keep few decoded photos in memory
                for deg, clean in ex.map(load, items[start : start + workers]):
                    for d, c in crops(deg, clean, n, rng):
                        bank.add(d, c)
        bank.close()


def note(name: str, info: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"[{name}] " + json.dumps({k: v for k, v in info.items() if not isinstance(v, (list, dict))}), flush=True)


class Zip:
    """zipfile reader that is safe to use from several threads."""

    def __init__(self, path: Path):
        self.path, self.local = path, threading.local()
        with zipfile.ZipFile(path) as z:
            self.names = [n for n in z.namelist() if not n.endswith("/") and "__MACOSX" not in n]

    def image(self, name: str) -> np.ndarray:
        if not hasattr(self.local, "z"):
            self.local.z = zipfile.ZipFile(self.path)
        return decode(self.local.z.read(name))


def build_sidd() -> None:
    z = Zip(RAW / "sidd" / "SIDD_Medium_Srgb.zip")
    gts = sorted(n for n in z.names if "_GT_SRGB_" in n)
    pairs = [(n.replace("_GT_", "_NOISY_"), n) for n in gts]
    missing = [p for p in pairs if p[0] not in set(z.names)]
    assert len(pairs) == 320 and not missing, (len(pairs), missing[:2])
    scenes = [n.split("/")[-2].split("_")[1] for n in gts]  # 0001_001_S6_... -> scene 001; there are only 10
    # Whole scenes would remove a tenth of the data each, so validation holds out scene INSTANCES (2 shots each)
    instances = [n.split("/")[-2] for n in gts]
    train, val = split_scenes(pairs, instances, seed=1)
    build("sidd", train, val, lambda p: (z.image(p[0]), z.image(p[1])), per_image=36, seed=1)
    note("sidd", {"pairs": len(pairs), "scenes": len(set(scenes)), "train": len(train), "val": len(val)})


def build_raindrop() -> None:
    z = Zip(RAW / "raindrop" / "train.zip")
    gts = sorted(n for n in z.names if re.search(r"/gt/\d+_clean\.png$", n))
    pairs = [(n.replace("/gt/", "/data/").replace("_clean", "_rain"), n) for n in gts]
    names = set(z.names)
    pairs = [p for p in pairs if p[0] in names]
    t = Zip(RAW / "raindrop" / "test_a.zip")
    test = np.stack([thumb(t.image(n)) for n in t.names if "/gt/" in n and n.endswith(".png")])
    with ThreadPoolExecutor(6) as ex:
        train = np.stack(list(ex.map(lambda p: thumb(z.image(p[1])), pairs)))
    dup = duplicates(train, test)
    kept = [p for p, d in zip(pairs, dup) if not d]
    train_pairs, val = split_scenes(kept, list(range(len(kept))), seed=2)
    build("raindrop", train_pairs, val, lambda p: (z.image(p[0]), z.image(p[1])), per_image=13, seed=2)
    note("raindrop", {"pairs": len(pairs), "same_scene_as_test_removed": int(dup.sum()), "train": len(train_pairs), "val": len(val)})


if __name__ == "__main__":
    from . import prepare_real_rain_tip as more

    steps = {"sidd": build_sidd, "raindrop": build_raindrop, "rain_heavy": more.build_rain_heavy, "rain_light": more.build_rain_light, "tip": more.build_tip}
    for name in sys.argv[1:] or steps:
        steps[name]()
