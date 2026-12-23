"""
Test images for the Android app, taken from the real test sets, with object labels for mAP.

These datasets have no object labels, so the reference labels are what YOLOv8x-seg (a much larger model than the
YOLOv8n inside the app) finds on the CLEAN image. The selection looks at clean images only, never at a restoration:
  - objects need YOLOv8x confidence >= 0.5 and at least 1 % of the image area;
  - images are ranked by the summed confidence of at most 4 objects, so crowds do not dominate;
  - an image that shows the same scene as one already taken is skipped.

SIDD validation blocks are only 256x256, too small to hold objects. Its app images are 800x600 crops of photos from the
scene instances that prepare_real.py keeps out of training.

Usage:  python -m data.make_app_test_set <output folder>
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .prepare_dataset import COCO_CLASSES
from .prepare_real import RAW, ROOT, Zip, split_scenes, thumb
from .real_test import rain_heavy, rain_light, raindrop, tip_native

PER_TYPE = 5
DEVICE = "cpu"
TYPES = {
    "denoise_sidd": ("Nhiễu", "Nhiễu thật của camera điện thoại, bộ SIDD"),
    "derain_light_rain100l": ("Mưa nhẹ", "Vệt mưa thưa, bộ Rain100L"),
    "derain_heavy_rain100h": ("Mưa nặng", "Vệt mưa dày nhiều hướng, bộ Rain100H"),
    "deraindrop_raindrop": ("Giọt nước", "Ảnh chụp qua kính có giọt nước, bộ Raindrop"),
    "demoire_tip2018": ("Vân moiré", "Ảnh chụp lại màn hình, bộ TIP2018"),
}


def sidd_crops(width: int = 800, height: int = 600):
    z = Zip(RAW / "sidd" / "SIDD_Medium_Srgb.zip")
    gts = sorted(n for n in z.names if "_GT_SRGB_" in n)
    instance = {n: n.split("/")[-2] for n in gts}
    train, val = split_scenes(gts, [instance[n] for n in gts], seed=1)
    assert not {instance[n] for n in train} & {instance[n] for n in val}
    seen = set()
    for n in val:
        if instance[n] in seen:
            continue  # the second shot of the same scene
        seen.add(instance[n])
        clean, noisy = z.image(n), z.image(n.replace("_GT_", "_NOISY_"))
        for y in np.linspace(0, clean.shape[0] - height, 4).astype(int):
            for x in np.linspace(0, clean.shape[1] - width, 5).astype(int):
                cut = (slice(y, y + height), slice(x, x + width))
                yield f"{instance[n][:4]}_x{x}_y{y}", noisy[cut], clean[cut]


SOURCES = {
    "denoise_sidd": sidd_crops,
    "derain_light_rain100l": rain_light,
    "derain_heavy_rain100h": rain_heavy,
    "deraindrop_raindrop": raindrop,
    "demoire_tip2018": tip_native,
}


def outline(mask: np.ndarray, zoom: int = 4) -> list:
    """Outline of the largest part of a mask, at most 80 points, normalised x, y, x, y, ...
    It follows the outer edge of the pixels: a contour through pixel centres would come back 1 pixel too small when
    the app fills it."""
    h, w = mask.shape
    big = cv2.resize(mask, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []
    pts = max(contours, key=cv2.contourArea)[:, 0].astype(np.float32)
    for eps in np.linspace(0.5, 6, 12) * zoom:
        poly = cv2.approxPolyDP(pts[:, None], eps, True)[:, 0]
        if len(poly) <= 80:
            break
    return [round(float(v), 5) for p in poly for v in ((p[0] + 0.5) / zoom / w, (p[1] + 0.5) / zoom / h)]


def label(model, clean: np.ndarray) -> list:
    h, w = clean.shape[:2]
    r = model.predict(clean[..., ::-1], conf=0.5, iou=0.7, imgsz=640, retina_masks=True, verbose=False, device=DEVICE)[0]
    out = []
    for k, box in enumerate(r.boxes):
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        if (x2 - x1) * (y2 - y1) < 0.01 * w * h:
            continue
        poly = outline(r.masks.data[k].cpu().numpy().astype(np.uint8))
        if len(poly) < 6:
            continue
        c = int(box.cls[0])
        out.append({
            "class_id": c,
            "class_name": COCO_CLASSES[c],
            "confidence": round(float(box.conf[0]), 3),
            "bbox": [round(v, 4) for v in (x1 / w, y1 / h, x2 / w, y2 / h)],
            "polygon": poly,
        })
    return out


def candidates(kind: str, big, small) -> list:
    """Every image of one type in which both the quick YOLOv8n check and YOLOv8x find objects."""
    found = []
    for name, deg, clean in SOURCES[kind]():
        if len(small.predict(clean[..., ::-1], conf=0.3, imgsz=640, verbose=False, device=DEVICE)[0].boxes) == 0:
            continue
        objects = label(big, clean)
        if objects:
            rank = sum(sorted((o["confidence"] for o in objects), reverse=True)[:4])
            found.append((rank, name, np.array(deg), np.array(clean), objects))
    return sorted(found, key=lambda f: (-f[0], f[1]))


def main():
    global DEVICE
    from ultralytics import YOLO

    out, DEVICE = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "cpu"
    assert not out.exists() or not any(out.iterdir()), f"{out} is not empty"
    big, small = YOLO(str(ROOT / "yolo_ref" / "yolov8x-seg.pt")), YOLO(str(ROOT.parent / "yolov8n-seg.pt"))
    items, thumbs = [], []
    for t, kind in enumerate(TYPES, start=1):
        folder = out / f"{t}_{kind}"
        folder.mkdir(parents=True)
        taken, instances = 0, set()
        for _, name, deg, clean, objects in candidates(kind, big, small):
            v, instance = thumb(clean), name.split("_x")[0] if kind == "denoise_sidd" else name
            if taken == PER_TYPE or instance in instances or any(float(v @ u) > 0.97 for u in thumbs):
                continue
            taken += 1
            instances.add(instance)
            thumbs.append(v)
            files = [f"{folder.name}/{kind}_{part}_{taken}_{name}.png" for part in ("test", "clean")]
            for f, img in zip(files, (deg, clean)):
                cv2.imwrite(str(out / f), img[..., ::-1])
            h, w = clean.shape[:2]
            items.append({"id": f"{kind}_{taken}", "degradation_type": kind, "degraded_rel_path": files[0], "clean_rel_path": files[1], "width": w, "height": h, "annotations": objects})
            print(f"{kind} {taken}: {name} {w}x{h}", [(o["class_name"], o["confidence"]) for o in objects], flush=True)
        assert taken == PER_TYPE, (kind, taken)
    manifest = {
        "paper": "TAPE: Task-Agnostic Prior Embedding for Image Restoration (ECCV 2022, arXiv:2203.06074)",
        "labels": "YOLOv8x-seg predictions on the clean images, confidence >= 0.5, area >= 1 %",
        "degradation_types": list(TYPES),
        "degradation_display_names": {k: v[0] for k, v in TYPES.items()},
        "degradation_descriptions": {k: v[1] for k, v in TYPES.items()},
        "coco_classes": COCO_CLASSES,
        "num_test_images": len(items),
        "items": items,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
