"""Bounded color correction and persistent, user-tunable quality settings."""
import math

import cv2
import numpy as np


LIMITS = {
    'opacity': (1.0, 0.0, 1.0),
    'sharpness': (0.0, 0.0, 5.0),
    'face_color_match_strength': (1.0, 0.0, 1.0),
    'enhancement_strength': (0.65, 0.0, 1.0),
    'edge_softness': (0.13, 0.05, 0.25),
}
PRESETS = {
    'Natural': dict(enhancer='GPEN-256', enhancement_strength=0.55,
                    face_color_match_strength=0.8, edge_softness=0.13, sharpness=0.0),
    'Low latency': dict(enhancer='None', enhancement_strength=0.0,
                       face_color_match_strength=0.7, edge_softness=0.10, sharpness=0.0),
    'Detail': dict(enhancer='GPEN-512', enhancement_strength=0.7,
                   face_color_match_strength=0.85, edge_softness=0.13, sharpness=0.2),
}


def normalized_settings(state):
    result = {}
    for name, (default, low, high) in LIMITS.items():
        try:
            value = float(state.get(name, default))
            if not math.isfinite(value):
                value = default
        except (TypeError, ValueError):
            value = default
        result[name] = min(high, max(low, value))
    mode = state.get('color_match_method', 'Robust')
    result['color_match_method'] = mode if mode in ('Robust', 'Classic') else 'Robust'
    return result


def robust_color_match(source, target, mask, strength=1.0, keep_chroma=False):
    """Match robust LAB statistics without flattening spatial facial shading.

    Uses paired midtone samples, bounded contrast and bounded channel shifts.
    This is a color-statistics heuristic, not semantic skin segmentation.
    No history is retained, so identities cannot contaminate each other's color.
    """
    amount = float(np.clip(strength, 0.0, 1.0))
    if amount == 0 or not math.isfinite(amount):
        return source
    if source.shape != target.shape or mask.shape != source.shape[:2]:
        return source
    selected = mask > 0
    if np.count_nonzero(selected) < 32:
        return source
    src = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
    dst = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)
    for lab in (src, dst):
        lo, hi = np.percentile(lab[:, :, 0][mask > 0], [10, 90])
        selected &= (lab[:, :, 0] >= lo) & (lab[:, :, 0] <= hi)
    if np.count_nonzero(selected) < 32:
        return source
    corrected = src.copy()
    for channel in range(1 if keep_chroma else 3):
        a, b = src[:, :, channel][selected], dst[:, :, channel][selected]
        med_a, med_b = float(np.median(a)), float(np.median(b))
        # Chroma receives a translation only: rescaling it magnifies colored noise.
        ratio = 1.0
        if channel == 0:
            qa = np.percentile(a, [25, 75])
            qb = np.percentile(b, [25, 75])
            if qa[1] - qa[0] > 4:
                ratio = float(np.clip((qb[1] - qb[0]) / (qa[1] - qa[0]), 0.8, 1.2))
        limit = 32.0 if channel == 0 else 18.0
        shift = np.clip(med_b - med_a, -limit, limit)
        delta = np.clip((src[:, :, channel] - med_a) * (ratio - 1) + shift, -limit, limit)
        corrected[:, :, channel] += delta * amount
    return cv2.cvtColor(np.clip(corrected, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
