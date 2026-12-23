"""
End-to-End Verification Script (Python):
  1. Loads trained TAPE FP32 TFLite model (256x256)
  2. Restores all test images of the app across the 5 TAPE degradations using 256x256 overlap tiling & stitching
  3. Evaluates PSNR before vs. after restoration
  4. Runs YOLOv8n Detection AND YOLOv8n Segmentation independently on degraded, restored and clean images
  5. Computes COCO-style mAP@0.5 and mAP@0.5:0.95 (BBox IoU & Mask IoU), per degradation and overall
Independent reference for the numbers shown by the Android app.
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO



def compute_psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 100.0 if mse < 1e-12 else 10.0 * math.log10(1.0 / mse)


def _blend_window(tile_size: int = 256, overlap: int = 32) -> np.ndarray:
    w1d = np.ones(tile_size, dtype=np.float32)
    ramp = np.linspace(0.05, 1.0, overlap, dtype=np.float32)
    w1d[:overlap] = ramp
    w1d[-overlap:] = ramp[::-1]
    return np.outer(w1d, w1d)[:, :, None]


def restore_tiled_tflite(
    interp: tf.lite.Interpreter, img_rgb: np.ndarray, tile_size: int = 256, overlap: int = 32
) -> Tuple[np.ndarray, int]:
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    h, w, _ = img_rgb.shape

    pad_h = max(0, tile_size - h)
    pad_w = max(0, tile_size - w)
    padded = (
        cv2.copyMakeBorder(img_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
        if (pad_h > 0 or pad_w > 0)
        else img_rgb
    )
    ph, pw, _ = padded.shape

    stride = tile_size - overlap
    ys = list(range(0, max(1, ph - tile_size + 1), stride))
    if ys[-1] != ph - tile_size:
        ys.append(ph - tile_size)
    xs = list(range(0, max(1, pw - tile_size + 1), stride))
    if xs[-1] != pw - tile_size:
        xs.append(pw - tile_size)

    acc = np.zeros((ph, pw, 3), dtype=np.float32)
    w_acc = np.zeros((ph, pw, 1), dtype=np.float32)
    win = _blend_window(tile_size, overlap)
    count = 0

    for y in ys:
        for x in xs:
            tile = padded[y : y + tile_size, x : x + tile_size, :][None, ...]
            interp.set_tensor(in_det["index"], tile.astype(np.float32))
            interp.invoke()
            out = interp.get_tensor(out_det["index"])[0]
            acc[y : y + tile_size, x : x + tile_size, :] += out * win
            w_acc[y : y + tile_size, x : x + tile_size, :] += win
            count += 1

    stitched = acc / np.maximum(w_acc, 1e-6)
    return np.clip(stitched[:h, :w, :], 0.0, 1.0), count


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-6)


def mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    inter = np.logical_and(m1, m2).sum()
    union = np.logical_or(m1, m2).sum()
    return float(inter) / max(float(union), 1e-6)


def rasterize_gt_mask(poly_norm: List[float], w: int, h: int, zoom: int = 8) -> np.ndarray:
    """A pixel belongs to the mask when its centre is inside the polygon, the rule of Android's Canvas in the app."""
    canvas = np.zeros((h * zoom, w * zoom), dtype=np.uint8)
    pts = np.array(poly_norm, dtype=np.float64).reshape(-1, 2) * [w * zoom, h * zoom]
    cv2.fillPoly(canvas, [np.round(pts).astype(np.int32)], 1)
    return canvas[zoom // 2 :: zoom, zoom // 2 :: zoom].astype(bool)


def compute_coco_map(
    all_preds: List[Dict], all_gts: List[Dict], use_mask: bool = False
) -> Tuple[float, float]:
    """
    Computes COCO-style mAP@0.5 and mAP@0.5:0.95 (101-point recall interpolation).
    Each pred dict: {img_id, class_id, score, bbox, mask (optional)}
    Each gt dict:   {img_id, class_id, bbox, mask (optional)}
    """
    classes = sorted({g["class_id"] for g in all_gts})
    if not classes:
        return 0.0, 0.0

    thresholds = np.linspace(0.50, 0.95, 10)
    aps_50 = []
    aps_50_95 = []

    for cls in classes:
        cls_gts = [g for g in all_gts if g["class_id"] == cls]
        cls_preds = sorted(
            [p for p in all_preds if p["class_id"] == cls],
            key=lambda x: x["score"],
            reverse=True,
        )
        n_gt = len(cls_gts)
        if n_gt == 0:
            continue

        gts_by_img: Dict[str, List[Dict]] = {}
        for g in cls_gts:
            gts_by_img.setdefault(g["img_id"], []).append(g)

        cls_aps = []
        for thr in thresholds:
            matched = {img_id: [False] * len(gs) for img_id, gs in gts_by_img.items()}
            tp = np.zeros(len(cls_preds), dtype=np.float32)
            fp = np.zeros(len(cls_preds), dtype=np.float32)

            for i, p in enumerate(cls_preds):
                cand_gts = gts_by_img.get(p["img_id"], [])
                best_iou = 0.0
                best_j = -1
                for j, g in enumerate(cand_gts):
                    if matched[p["img_id"]][j]:
                        continue
                    iou = mask_iou(p["mask"], g["mask"]) if use_mask else box_iou(p["bbox"], g["bbox"])
                    if iou > best_iou:
                        best_iou = iou
                        best_j = j
                if best_iou >= thr and best_j >= 0:
                    tp[i] = 1.0
                    matched[p["img_id"]][best_j] = True
                else:
                    fp[i] = 1.0

            cum_tp = np.cumsum(tp)
            cum_fp = np.cumsum(fp)
            rec = cum_tp / max(n_gt, 1)
            prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-6)

            ap = 0.0
            for r in np.linspace(0.0, 1.0, 101):
                p_at_r = prec[rec >= r]
                ap += float(np.max(p_at_r)) if len(p_at_r) > 0 else 0.0
            ap /= 101.0
            cls_aps.append(ap)

        aps_50.append(cls_aps[0])
        aps_50_95.append(float(np.mean(cls_aps)))

    return float(np.mean(aps_50)) if aps_50 else 0.0, float(np.mean(aps_50_95)) if aps_50_95 else 0.0


# COCO evaluation protocol, the same one the Android app uses. A higher confidence cut-off would
# drop the low-score part of the precision-recall curve and change the mAP.
YOLO_ARGS = dict(conf=0.001, iou=0.7, max_det=300, imgsz=640, rect=False, verbose=False)
VERSIONS = ("degraded", "restored", "clean")


def predict(model: YOLO, bgr: np.ndarray, img_id: str) -> List[Dict]:
    # retina_masks: masks at the original image size with the letterbox padding removed
    r = model.predict(bgr, retina_masks=True, **YOLO_ARGS)[0]
    masks = None if r.masks is None else r.masks.data.cpu().numpy() > 0.5
    return [
        {
            "img_id": img_id,
            "class_id": int(box.cls[0].item()),
            "score": float(box.conf[0].item()),
            "bbox": box.xyxy[0].cpu().numpy(),
            "mask": None if masks is None else masks[k],
        }
        for k, box in enumerate(r.boxes)
    ]


def main():
    project_root = Path(__file__).resolve().parent
    test_dir = project_root.parent / "test_images"
    export_dir = project_root / "exported_models"

    manifest = json.loads((test_dir / "manifest.json").read_text(encoding="utf-8"))
    interp = tf.lite.Interpreter(model_path=str(export_dir / "tape_fp32_256.tflite"), num_threads=4)
    interp.allocate_tensors()
    models = {"Detection (box)": YOLO("yolov8n.pt"), "Segmentation (mask)": YOLO("yolov8n-seg.pt")}

    gts: List[Dict] = []
    preds = {task: {v: [] for v in VERSIONS} for task in models}
    psnrs: Dict[str, List[Tuple[float, float]]] = {}
    group = {}

    for item in manifest["items"]:
        img_id = item["id"]
        group[img_id] = item["degradation_type"]
        deg_bgr = cv2.imread(str(test_dir / item["degraded_rel_path"]))
        clean_bgr = cv2.imread(str(test_dir / item["clean_rel_path"]))
        h, w = deg_bgr.shape[:2]
        deg_rgb = cv2.cvtColor(deg_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        res_rgb, n_tiles = restore_tiled_tflite(interp, deg_rgb)
        res_u8 = (res_rgb * 255.0).round().astype(np.uint8)
        res_bgr = cv2.cvtColor(res_u8, cv2.COLOR_RGB2BGR)
        p_deg = compute_psnr(deg_rgb, clean_rgb)
        p_res = compute_psnr(res_u8 / 255.0, clean_rgb)
        psnrs.setdefault(group[img_id], []).append((p_deg, p_res))
        print(f"  {img_id:28s} ({w}x{h}, {n_tiles} tiles): PSNR {p_deg:5.2f} -> {p_res:5.2f} dB ({p_res - p_deg:+.2f})")

        for ann in item["annotations"]:
            x1, y1, x2, y2 = ann["bbox"]
            gts.append({
                "img_id": img_id,
                "class_id": ann["class_id"],
                "bbox": np.array([x1 * w, y1 * h, x2 * w, y2 * h], dtype=np.float32),
                "mask": rasterize_gt_mask(ann["polygon"], w, h),
            })
        # Detection and segmentation are independent: separate models, separate predictions
        for task, model in models.items():
            for version, bgr in zip(VERSIONS, (deg_bgr, res_bgr, clean_bgr)):
                preds[task][version] += predict(model, bgr, img_id)

    all_psnr = np.array([p for ps in psnrs.values() for p in ps])
    print(f"\nMean PSNR: {all_psnr[:, 0].mean():.2f} -> {all_psnr[:, 1].mean():.2f} dB")
    for task in models:
        print(f"\n{task:22s} |  mAP@0.5: degraded restored clean  |  mAP@0.5:0.95: degraded restored clean")
        for name in [*manifest["degradation_types"], "ALL"]:
            keep = {i for i, g in group.items() if name in (g, "ALL")}
            scores = [
                compute_coco_map(
                    [p for p in preds[task][v] if p["img_id"] in keep],
                    [g for g in gts if g["img_id"] in keep],
                    use_mask=task.startswith("Seg"),
                )
                for v in VERSIONS
            ]
            m50, m95 = zip(*scores)
            print(f"{name:22s} |  " + "  ".join(f"{x:.3f}" for x in m50) + "  |  " + "  ".join(f"{x:.3f}" for x in m95))


if __name__ == "__main__":
    main()
