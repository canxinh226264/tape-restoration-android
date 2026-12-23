"""
Physics-based simulation of the 5 degradation types evaluated in the TAPE paper
(ECCV 2022, arXiv:2203.06074, Section 4.1):
  1. denoise_sidd          - Real-world Smartphone Noise (SIDD)
  2. derain_light_rain200l - Light Rain Streaks (Rain200L)
  3. derain_heavy_rain200h - Heavy Rain Streaks + Rain Veil (Rain200H)
  4. deraindrop_raindrop800- Adherent Lens Raindrops (Raindrop800)
  5. demoire_tip2018       - Screen-Capture Chromatic Moire Patterns (TIP2018)
"""

import math
from typing import Optional

import cv2
import numpy as np

DEGRADATION_TYPES = [
    "denoise_sidd",
    "derain_light_rain200l",
    "derain_heavy_rain200h",
    "deraindrop_raindrop800",
    "demoire_tip2018",
]

DEGRADATION_DISPLAY_NAMES = {
    "denoise_sidd": "Nhiễu",
    "derain_light_rain200l": "Mưa nhẹ",
    "derain_heavy_rain200h": "Mưa nặng",
    "deraindrop_raindrop800": "Giọt nước",
    "demoire_tip2018": "Vân moiré",
}

# The degradations are SIMULATED on COCO images; none of the original datasets is used.
DEGRADATION_DESCRIPTIONS = {
    "denoise_sidd": "Nhiễu cảm biến điện thoại, mô phỏng theo bộ SIDD",
    "derain_light_rain200l": "Vệt mưa thưa, mô phỏng theo bộ Rain200L",
    "derain_heavy_rain200h": "Mưa dày kèm màn mờ, mô phỏng theo bộ Rain200H",
    "deraindrop_raindrop800": "Giọt nước bám trên ống kính, mô phỏng theo bộ Raindrop800",
    "demoire_tip2018": "Vân moiré khi chụp màn hình, mô phỏng theo bộ TIP2018",
}


def _add_sidd_noise(img: np.ndarray, rng: np.random.Generator, severity: float = 1.0) -> np.ndarray:
    """Signal-dependent shot + read + chroma smartphone sensor noise (SIDD-like)."""
    h, w, _ = img.shape
    sigma_read = rng.uniform(0.06, 0.13) * severity
    sigma_shot = rng.uniform(0.05, 0.11) * severity

    # Heteroscedastic per-pixel noise variance
    std_map = np.sqrt(np.maximum(img, 0.0) * (sigma_shot ** 2) + (sigma_read ** 2))
    noise = rng.normal(0.0, 1.0, size=img.shape).astype(np.float32) * std_map

    # Low-frequency chroma blotchiness typical of mobile ISP demosaicing
    low_h, low_w = max(8, h // 4), max(8, w // 4)
    chroma_low = rng.normal(0.0, 0.045 * severity, size=(low_h, low_w, 3)).astype(np.float32)
    chroma_low = cv2.resize(chroma_low, (w, h), interpolation=cv2.INTER_LINEAR)

    return np.clip(img + noise + chroma_low, 0.0, 1.0).astype(np.float32)


def _motion_blur_kernel(length: int, angle_deg: float) -> np.ndarray:
    length = max(3, int(length) | 1)
    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[length // 2, :] = 1.0
    center = (length / 2.0 - 0.5, length / 2.0 - 0.5)
    rot = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (length, length))
    s = kernel.sum()
    if s > 0:
        kernel /= s
    return kernel


def _add_rain_streaks(
    img: np.ndarray,
    rng: np.random.Generator,
    heavy: bool = False,
    severity: float = 1.0,
) -> np.ndarray:
    """Synthetic rain streaks matching Rain200L (light) and Rain200H (heavy)."""
    h, w, _ = img.shape
    out = img.copy()

    if heavy:
        num_layers = 3
        densities = [0.0085, 0.0110, 0.0065]
        lengths = [(15, 25), (19, 31), (11, 17)]
        alphas = [(0.38, 0.56), (0.30, 0.46), (0.24, 0.38)]
        veil = rng.uniform(0.06, 0.12) * severity
    else:
        num_layers = 2
        densities = [0.0040, 0.0028]
        lengths = [(13, 21), (17, 27)]
        alphas = [(0.30, 0.46), (0.22, 0.36)]
        veil = rng.uniform(0.01, 0.03) * severity

    base_angle = rng.uniform(62.0, 118.0)
    rain_layer = np.zeros((h, w), dtype=np.float32)

    for layer_idx in range(num_layers):
        density = densities[layer_idx] * severity
        noise = rng.random((h, w), dtype=np.float32)
        drops = (noise < density).astype(np.float32)
        drops *= rng.uniform(0.55, 1.0, size=(h, w)).astype(np.float32)

        length = int(rng.integers(lengths[layer_idx][0], lengths[layer_idx][1] + 1))
        angle = base_angle + rng.uniform(-7.0, 7.0)
        kernel = _motion_blur_kernel(length, angle)
        streaks = cv2.filter2D(drops, -1, kernel)
        if streaks.max() > 1e-6:
            streaks = streaks / (streaks.max() + 1e-6)
        streaks = np.power(np.clip(streaks * 1.7, 0.0, 1.0), 0.85)
        alpha = rng.uniform(alphas[layer_idx][0], alphas[layer_idx][1]) * severity
        rain_layer = np.maximum(rain_layer, streaks * alpha)

    rain_rgb = np.repeat(rain_layer[:, :, None], 3, axis=2)
    # Slight rain-veiling atmospheric glow + screen blending
    if veil > 0:
        out = out * (1.0 - veil) + veil * 0.88
    out = out + rain_rgb * (1.0 - out * 0.45)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _add_raindrops(img: np.ndarray, rng: np.random.Generator, severity: float = 1.0) -> np.ndarray:
    """Adherent raindrops on camera glass/lens (Raindrop800-like, pixel-scale invariant)."""
    h, w, _ = img.shape
    out = img.copy()

    # Pixel-scale invariant bokeh blur so 256x256 tiles match 640x480 full images
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=4.5)
    shifted = np.roll(blurred, shift=3, axis=0)

    area_scale = (h * w) / (256.0 * 256.0)
    num_drops = int(rng.integers(18, 30) * max(1.0, area_scale) * severity)

    drop_mask = np.zeros((h, w), dtype=np.float32)
    rim_mask = np.zeros((h, w), dtype=np.float32)

    for _ in range(num_drops):
        cx = int(rng.integers(0, w))
        cy = int(rng.integers(0, h))
        rx = int(rng.integers(7, 19))
        ry = int(rx * rng.uniform(0.85, 1.35))
        angle = float(rng.uniform(-25.0, 25.0))

        local_mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(local_mask, (cx, cy), (rx, ry), angle, 0, 360, 1.0, -1)
        if rng.random() < 0.45:
            cv2.circle(local_mask, (cx, max(0, cy - ry // 2)), max(3, rx // 2), 1.0, -1)

        soft_mask = cv2.GaussianBlur(local_mask, (0, 0), sigmaX=max(1.2, rx * 0.14))
        drop_mask = np.maximum(drop_mask, soft_mask)

        edge = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(edge, (cx, cy), (rx, ry), angle, 195, 345, 1.0, max(1, rx // 6))
        edge = cv2.GaussianBlur(edge, (0, 0), sigmaX=1.2)
        rim_mask = np.maximum(rim_mask, edge * float(rng.uniform(0.25, 0.50)))

    alpha = np.clip(drop_mask * 0.88, 0.0, 0.92)[:, :, None]
    refract = np.clip(shifted * 1.08 + 0.06, 0.0, 1.0)
    out = out * (1.0 - alpha) + refract * alpha
    out = out + rim_mask[:, :, None] * 0.35
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _add_moire(img: np.ndarray, rng: np.random.Generator, severity: float = 1.0) -> np.ndarray:
    """Chromatic curved screen-capture Moire interference pattern (TIP2018-like, pixel-scale invariant)."""
    h, w, _ = img.shape
    # Pixel-normalized coordinates (256px = 1.0 unit) so 256x256 crops match 640x480 full images
    yy, xx = np.meshgrid(
        (np.arange(h, dtype=np.float32) - h * 0.5) / 128.0,
        (np.arange(w, dtype=np.float32) - w * 0.5) / 128.0,
        indexing="ij",
    )

    cx1, cy1 = rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)
    r1 = np.sqrt((xx - cx1) ** 2 + (yy - cy1) ** 2 + 1e-4)

    freq1 = rng.uniform(18.0, 34.0) * math.pi
    freq2 = rng.uniform(14.0, 28.0) * math.pi
    theta = rng.uniform(0.0, math.pi)
    u = xx * math.cos(theta) + yy * math.sin(theta)
    v = -xx * math.sin(theta) + yy * math.cos(theta)

    warp = 0.08 * np.sin(v * rng.uniform(3.0, 6.0))
    amp = rng.uniform(0.20, 0.30) * severity

    moire = np.zeros((h, w, 3), dtype=np.float32)
    channel_phase = [0.0, 2.094, 4.188]  # 0, 120 deg, 240 deg chromatic shift
    for c in range(3):
        p = channel_phase[c] + rng.uniform(-0.35, 0.35)
        wave_a = np.sin(r1 * freq1 + p)
        wave_b = np.sin((u + warp) * freq2 + p * 0.8)
        moire[:, :, c] = (0.55 * wave_a + 0.45 * wave_b) * amp

    # Subtle color cast + contrast compression like photographing an LCD monitor
    out = img * (0.90 + 0.10 * (1.0 - amp)) + moire * (0.45 + 0.55 * img)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def apply_degradation(
    img_float: np.ndarray,
    degradation_type: str,
    rng: Optional[np.random.Generator] = None,
    severity: float = 1.0,
) -> np.ndarray:
    """
    Apply one of the 5 TAPE degradation types to an RGB float32 image in [0, 1].
    """
    if rng is None:
        rng = np.random.default_rng()

    if degradation_type == "denoise_sidd":
        return _add_sidd_noise(img_float, rng, severity=severity)
    elif degradation_type == "derain_light_rain200l":
        return _add_rain_streaks(img_float, rng, heavy=False, severity=severity)
    elif degradation_type == "derain_heavy_rain200h":
        return _add_rain_streaks(img_float, rng, heavy=True, severity=severity)
    elif degradation_type == "deraindrop_raindrop800":
        return _add_raindrops(img_float, rng, severity=severity)
    elif degradation_type == "demoire_tip2018":
        return _add_moire(img_float, rng, severity=severity)
    else:
        raise ValueError(f"Unknown degradation type: {degradation_type}")
