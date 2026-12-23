"""Test pairs of the real datasets, as (id, degraded, clean) RGB uint8 images."""

import json
import re

import lmdb

from .prepare_real import OUT, RAW, Zip, decode
from .prepare_real_rain_tip import resize, tip_pair


def sidd():
    a, b = (lmdb.open(str(RAW / "sidd_val" / k), readonly=True, lock=False) for k in ("input", "gt"))
    with a.begin() as ta, b.begin() as tb:
        for i in range(1280):
            key = f"ValidationBlocksSrgb_{i}".encode()
            yield f"{i}", decode(ta.get(key)), decode(tb.get(key))


def rain_light():
    root = RAW / "rain_light_test"
    for i in range(1, 101):
        yield f"{i}", *(decode((root / d / f"{i}.png").read_bytes()) for d in ("input", "target"))


def rain_heavy():
    z = Zip(RAW / "rain_heavy" / "DeRain-H.zip")
    for n in sorted(n for n in z.names if re.search(r"Rain100H/norain-\d+\.png$", n)):
        yield re.search(r"(\d+)\.png", n)[1], z.image(n.replace("norain-", "rainy/rain-")), z.image(n)


def raindrop():
    z = Zip(RAW / "raindrop" / "test_a.zip")
    for n in sorted(n for n in z.names if re.search(r"/gt/\d+_clean\.png$", n)):
        yield re.search(r"(\d+)_clean", n)[1], z.image(n.replace("/gt/", "/data/").replace("_clean", "_rain")), z.image(n)


def tip_names():
    return json.loads((OUT / "tip.json").read_text())["test_names"]


def tip():
    """Paper protocol: the picture is resized to 256x256."""
    for n in tip_names():
        a, b = tip_pair(n)
        yield n, resize(a), resize(b)


def tip_native():
    """Camera resolution, restored tile by tile like in the app."""
    for n in tip_names():
        yield n, *tip_pair(n)


SETS = {
    "denoise_sidd": sidd,
    "derain_light_rain100l": rain_light,
    "derain_heavy_rain100h": rain_heavy,
    "deraindrop_raindrop": raindrop,
    "demoire_tip2018": tip,
    "demoire_native": tip_native,
}
