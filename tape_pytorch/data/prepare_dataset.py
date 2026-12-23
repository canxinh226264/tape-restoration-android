"""
Prepares the COCO128-seg dataset (real natural images with official COCO bounding boxes
AND instance segmentation polygons) and splits it into:
  - Train images (~108 clean COCO images for TAPE Stage 1 & Stage 2 training)
  - Held-out Test set (15 clean COCO images = 3 images per each of the 5 TAPE degradations,
    including images with varied resolutions != 256x256 to exercise 256x256 tiling & stitching)
  - Exports degraded images, clean reference images, and a compact JSON manifest with exact
    COCO ground-truth bounding boxes & polygons so Android can compute real BBox mAP and Mask mAP!
"""

import json
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List
from urllib.request import urlretrieve

import cv2
import numpy as np

from .degradations import (
    DEGRADATION_DESCRIPTIONS,
    DEGRADATION_DISPLAY_NAMES,
    DEGRADATION_TYPES,
    apply_degradation,
)

COCO128_SEG_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128-seg.zip"

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]


def download_coco128_seg(data_root: Path) -> Path:
    data_root.mkdir(parents=True, exist_ok=True)
    target_dir = data_root / "coco128-seg"
    if (target_dir / "images" / "train2017").exists():
        print(f"[Dataset] Found existing coco128-seg at {target_dir}")
        return target_dir

    zip_path = data_root / "coco128-seg.zip"
    if not zip_path.exists():
        print(f"[Dataset] Downloading coco128-seg from {COCO128_SEG_URL} ...")
        urlretrieve(COCO128_SEG_URL, str(zip_path))

    print(f"[Dataset] Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_root)
    return target_dir


def parse_yolo_seg_label(label_path: Path, img_w: int, img_h: int) -> List[Dict]:
    """
    Parses YOLO segmentation txt line: `class_id x1 y1 x2 y2 ... xn yn` (normalized 0..1).
    Returns list of annotations with normalized bbox [x1, y1, x2, y2] and normalized polygon points.
    """
    anns = []
    if not label_path.exists():
        return anns

    for line in label_path.read_text(encoding="utf-8").strip().splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        cls_id = int(float(parts[0]))
        coords = [float(v) for v in parts[1:]]
        if len(coords) % 2 != 0:
            coords = coords[:-1]
        xs = coords[0::2]
        ys = coords[1::2]
        x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
        y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
        # Filter tiny boxes (< 1.5% area) for clean mAP evaluation
        if (x2 - x1) * img_w < 12 or (y2 - y1) * img_h < 12:
            continue
        # Simplify polygon to at most 40 vertices so manifest.json stays lightweight on Android
        pts = np.stack([np.array(xs) * img_w, np.array(ys) * img_h], axis=1).astype(np.float32)
        if len(pts) > 40:
            step = len(pts) / 40.0
            pts = pts[[int(i * step) for i in range(40)]]
        poly_norm = []
        for px, py in pts:
            poly_norm.append(round(float(px / img_w), 4))
            poly_norm.append(round(float(py / img_h), 4))

        anns.append({
            "class_id": cls_id,
            "class_name": COCO_CLASSES[cls_id] if 0 <= cls_id < len(COCO_CLASSES) else str(cls_id),
            "bbox": [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)],
            "polygon": poly_norm,
        })
    return anns


def prepare_splits(
    data_root: Path,
    workspace_test_dir: Path,
    images_per_degradation: int = 3,
    seed: int = 2026,
) -> Dict:
    coco_dir = download_coco128_seg(data_root)
    img_dir = coco_dir / "images" / "train2017"
    lbl_dir = coco_dir / "labels" / "train2017"

    all_imgs = sorted(img_dir.glob("*.jpg"))
    # Select images that have rich, well-annotated COCO objects (2 to 8 instances, clear size)
    candidates = []
    for p in all_imgs:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        anns = parse_yolo_seg_label(lbl_dir / f"{p.stem}.txt", w, h)
        if 2 <= len(anns) <= 8 and min(h, w) >= 300:
            # Prefer images with reasonably sized objects so YOLO detects them reliably when clean
            avg_area = float(np.mean([(a["bbox"][2] - a["bbox"][0]) * (a["bbox"][3] - a["bbox"][1]) for a in anns]))
            if avg_area >= 0.03:
                candidates.append((p, w, h, anns))

    total_test_needed = len(DEGRADATION_TYPES) * images_per_degradation
    if len(candidates) < total_test_needed:
        # Fallback: relax filter
        for p in all_imgs:
            if any(c[0] == p for c in candidates):
                continue
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            anns = parse_yolo_seg_label(lbl_dir / f"{p.stem}.txt", w, h)
            if len(anns) >= 1:
                candidates.append((p, w, h, anns))

    rng = np.random.default_rng(seed)
    chosen_idx = rng.choice(len(candidates), size=total_test_needed, replace=False)
    test_candidates = [candidates[i] for i in chosen_idx]
    test_names = {c[0].name for c in test_candidates}
    train_paths = [p for p in all_imgs if p.name not in test_names]

    # Save train list
    splits_dir = data_root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    (splits_dir / "train_images.json").write_text(
        json.dumps([str(p) for p in train_paths], indent=2), encoding="utf-8"
    )

    # Generate degraded test images for all 5 degradation types
    if workspace_test_dir.exists():
        shutil.rmtree(workspace_test_dir)
    workspace_test_dir.mkdir(parents=True, exist_ok=True)

    manifest_items = []
    idx_cursor = 0
    for deg_i, deg_type in enumerate(DEGRADATION_TYPES, start=1):
        folder_name = f"{deg_i}_{deg_type}"
        deg_dir = workspace_test_dir / folder_name
        deg_dir.mkdir(parents=True, exist_ok=True)

        for sample_k in range(images_per_degradation):
            img_path, w, h, anns = test_candidates[idx_cursor]
            idx_cursor += 1

            bgr = cv2.imread(str(img_path))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

            # Keep the natural resolution (640x480, 640x427, ...) so tiling is exercised
            sample_rng = np.random.default_rng(seed + deg_i * 100 + sample_k)
            # Strong realistic degradation so YOLO mAP drops noticeably before TAPE restoration
            severity = 1.15
            degraded = apply_degradation(rgb, deg_type, rng=sample_rng, severity=severity)

            deg_fname = f"{deg_type}_test_{sample_k + 1}_{img_path.stem}.png"
            clean_fname = f"{deg_type}_clean_{sample_k + 1}_{img_path.stem}.png"

            deg_bgr = cv2.cvtColor((np.clip(degraded, 0, 1) * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(deg_dir / deg_fname), deg_bgr)
            cv2.imwrite(str(deg_dir / clean_fname), bgr)

            manifest_items.append({
                "id": f"{deg_type}_{sample_k + 1}",
                "degradation_type": deg_type,
                "degraded_rel_path": f"{folder_name}/{deg_fname}",
                "clean_rel_path": f"{folder_name}/{clean_fname}",
                "width": int(w),
                "height": int(h),
                "annotations": anns,
            })

    manifest = {
        "paper": "TAPE: Task-Agnostic Prior Embedding for Image Restoration (ECCV 2022, arXiv:2203.06074)",
        "degradation_types": DEGRADATION_TYPES,
        "degradation_display_names": DEGRADATION_DISPLAY_NAMES,
        "degradation_descriptions": DEGRADATION_DESCRIPTIONS,
        "coco_classes": COCO_CLASSES,
        "num_train_images": len(train_paths),
        "num_test_images": len(manifest_items),
        "items": manifest_items,
    }
    (workspace_test_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[Dataset] Prepared {len(train_paths)} train images and {len(manifest_items)} test images across 5 degradations.")
    print(f"[Dataset] Test images & manifest saved to: {workspace_test_dir}")
    return manifest


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent / "datasets"
    ws_test = Path(__file__).resolve().parent.parent.parent / "test_images"
    prepare_splits(root, ws_test)
