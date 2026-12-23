"""Training banks for the two rain levels and for demoireing, see prepare_real.py."""

import re
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .prepare_real import OUT, P, RAW, Bank, Zip, build, crops, decode, duplicates, note, split_scenes, thumb

TIP = RAW / "tip2018" / "extracted" / "testData"
TIP_TRAIN, TIP_TEST, TIP_VAL = 10000, 200, 40


def scenes_of(thumbs: np.ndarray, threshold: float = 0.99) -> list:
    """Index of the first image that shows the same background."""
    sim = thumbs @ thumbs.T > threshold
    return [int(row.argmax()) for row in sim]


def rain_test_thumbs() -> np.ndarray:
    """Clean images of both rain test sets: neither may appear in training."""
    z = Zip(RAW / "rain_heavy" / "DeRain-H.zip")
    out = [thumb(z.image(n)) for n in z.names if re.search(r"Rain100H/norain-\d+\.png$", n)]
    files = sorted((RAW / "rain_light_test" / "target").glob("*.png"))
    out += [thumb(decode(f.read_bytes())) for f in files]
    assert len(out) == 200, len(out)
    return np.stack(out)


def build_rain(name: str, archive, folder: str, per_image: int, count_val: int, seed: int) -> None:
    z = Zip(archive)
    gts = sorted(n for n in z.names if re.search(folder + r"/norain-\d+\.png$", n))
    pairs = [(n.replace("norain-", "rain-"), n) for n in gts]
    with ThreadPoolExecutor(4) as ex:
        t = np.stack(list(ex.map(lambda p: thumb(z.image(p[1])), pairs)))
    dup = duplicates(t, rain_test_thumbs())
    kept = [p for p, d in zip(pairs, dup) if not d]
    scenes = scenes_of(t[~dup])
    train, val = split_scenes(kept, scenes, seed, count_val)
    build(name, train, val, lambda p: (z.image(p[0]), z.image(p[1])), per_image, seed)
    note(name, {"pairs": len(pairs), "same_scene_as_test_removed": int(dup.sum()), "backgrounds": len(set(scenes)), "train": len(train), "val": len(val)})


def build_rain_heavy() -> None:
    build_rain("rain_heavy", RAW / "rain_heavy" / "DeRain-H.zip", "RainTrainH", per_image=8, count_val=40, seed=3)


def build_rain_light() -> None:
    build_rain("rain_light", RAW / "rain_light_train" / "RainTrainL.zip", "RainTrainL", per_image=24, count_val=20, seed=5)


def tip_pair(name: str):
    """Photo of the screen and its aligned original, without the printed frame (1/6 on each side)."""
    a, b = (decode((TIP / d / f"{name}_{d}.png").read_bytes()) for d in ("source", "target"))
    h, w = b.shape[:2]
    assert a.shape == b.shape, name
    cut = (slice(h // 6, h - h // 6), slice(w // 6, w - w // 6))
    return a[cut], b[cut]


def resize(img: np.ndarray, size: int = P) -> np.ndarray:
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def build_tip() -> None:
    """
    Two banks: `tip` is the whole picture resized to 256x256 as in the paper, `tip_native` is a 256x256 crop
    at the camera's own resolution, because the app cuts large photos into tiles without resizing them.
    """
    names = sorted(f.name[: -len("_target.png")] for f in (TIP / "target").glob("*_target.png"))
    rng = np.random.default_rng(4)
    names = [names[i] for i in rng.permutation(len(names))]
    test, rest = names[:TIP_TEST], names[TIP_TEST:]
    test_thumbs = np.stack([thumb(tip_pair(n)[1]) for n in test])

    banks = {k: Bank(k, 10**6) for k in ("tip_val", "tip_native_val", "tip_train", "tip_native_train")}
    used, dup, small, bad = 0, 0, 0, 0

    def load(name):
        try:
            return tip_pair(name)
        except (ValueError, AssertionError, FileNotFoundError):
            return None

    with ThreadPoolExecutor(6) as ex:
        for start in range(0, len(rest), 24):
            for pair in ex.map(load, rest[start : start + 24]):
                if used == TIP_VAL + TIP_TRAIN:
                    break
                if pair is None:
                    bad += 1
                    continue
                if duplicates(thumb(pair[1])[None], test_thumbs)[0]:
                    dup += 1
                    continue
                part = "val" if used < TIP_VAL else "train"
                banks[f"tip_{part}"].add(resize(pair[0]), resize(pair[1]))
                if min(pair[1].shape[:2]) >= P:
                    for d, c in crops(*pair, 1, rng):
                        banks[f"tip_native_{part}"].add(d, c)
                else:
                    small += 1
                used += 1
    for b in banks.values():
        b.close()
    note("tip", {"pairs": len(names), "test": len(test), "train": used - TIP_VAL, "val": TIP_VAL, "same_picture_as_test_removed": dup, "smaller_than_256": small, "unreadable": bad, "test_names": test})
