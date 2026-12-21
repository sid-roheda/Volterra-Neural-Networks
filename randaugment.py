"""RandAugment for two-stream clips.

Each training clip gets N random changes of strength M (1 to 10). A change keeps its kind and sign for
the whole clip, and its strength drifts smoothly over time, like a moving camera or changing light.

Geometric changes move the frames before optical flow is computed, so RGB and flow stay aligned.
Stored flow gets the same change directly (warp_flow). Color changes apply to RGB only.
"""
import math

import cv2
import numpy as np

GEOMETRIC = ("rotate", "shear_x", "shear_y", "shift_x", "shift_y")
COLOR = ("brightness", "contrast", "saturation", "sharpness", "autocontrast", "equalize")
# At strength 10: 30 degrees, a shear of 0.3, a shift of 20% of the crop, or a color factor of 1 +- 0.9.
DEGREES, SHEAR, SHIFT, FACTOR = 30.0, 0.3, 0.2, 0.9


def draw(count, strength, rng):
    """Choose the changes for one clip: (kind, signed amount, drift)."""
    return [(kind, rng.choice((-1, 1)) * strength / 10, rng.uniform(-0.5, 0.5))
            for kind in rng.choices(GEOMETRIC + COLOR + ("identity",), k=count)]


def _amount(amount, drift, when):
    """Signed amount at a time from 0 (first frame) to 1. A drift of 0.5 goes from 50% to 150%."""
    return amount * (1.0 + drift * (2.0 * when - 1.0))


def transforms(plan, times, size):
    """One 3x3 matrix per time, mapping pixel positions of the original crop to the changed one."""
    center = (size - 1) / 2
    to_center = np.array([[1, 0, -center], [0, 1, -center], [0, 0, 1.0]])
    matrices = np.empty((len(times), 3, 3))
    for i, when in enumerate(times):
        total = np.eye(3)
        for kind, amount, drift in plan:
            level, step = _amount(amount, drift, when), np.eye(3)
            if kind == "rotate":
                angle = math.radians(DEGREES * level)
                step[:2, :2] = [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
            elif kind == "shear_x":
                step[0, 1] = SHEAR * level
            elif kind == "shear_y":
                step[1, 0] = SHEAR * level
            elif kind == "shift_x":
                step[0, 2] = SHIFT * size * level
            elif kind == "shift_y":
                step[1, 2] = SHIFT * size * level
            total = step @ total
        matrices[i] = np.linalg.inv(to_center) @ total @ to_center
    return matrices


def warp(frames, matrices):
    size = frames.shape[2], frames.shape[1]
    return np.stack([cv2.warpAffine(frame, matrix[:2], size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                     for frame, matrix in zip(frames, matrices)])


def warp_flow(flow, matrices, next_matrices):
    """Change stored flow (T, H, W, 2) in pixels the way warp() changes its frames and the frames after them."""
    size = flow.shape[1]
    rows, cols = np.mgrid[:size, :size].astype(np.float64)
    points = np.stack((cols, rows, np.ones_like(rows)), axis=-1)
    changed = np.empty_like(flow)
    for i, (now, later) in enumerate(zip(matrices, next_matrices)):
        origin = (points @ np.linalg.inv(now).T)[..., :2].astype(np.float32)  # where each new pixel came from
        motion = cv2.remap(flow[i], origin, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        # Beyond its border the picture is mirrored, so the motion across that border is mirrored too.
        motion = np.where((origin < 0) | (origin > size - 1), -motion, motion)
        # The pixel ends at origin + motion in the next original frame, which is then changed by its own matrix.
        changed[i] = (origin + motion) @ later[:2, :2].T + later[:2, 2] - points[..., :2]
    return changed


def camera_motion(matrices, next_matrices, size):
    """Displacement (T, H, W, 2) in pixels that the changing transform adds between each frame and the next."""
    rows, cols = np.mgrid[:size, :size].astype(np.float64)
    points = np.stack((cols, rows, np.ones_like(rows)), axis=-1)
    steps = next_matrices @ np.linalg.inv(matrices)
    return (np.einsum("tij,hwj->thwi", steps, points) - points)[..., :2].astype(np.float32)


def change_colors(rgb, plan):
    """Apply the color changes to a float BGR clip (T, H, W, 3) in 0..255."""
    for kind, amount, drift in plan:
        if kind not in COLOR:
            continue
        if kind in ("autocontrast", "equalize"):  # one mapping per channel for the whole clip, so nothing flickers
            levels = np.rint(rgb).astype(np.uint8)
            for c in range(3):
                counts = np.bincount(levels[..., c].ravel(), minlength=256)
                used = np.flatnonzero(counts)
                low, high = used[0], used[-1]
                if high == low:
                    continue
                if kind == "autocontrast":
                    table = (np.arange(256) - low) * (255.0 / (high - low))
                else:
                    below = np.cumsum(counts) - counts[low]
                    table = below * (255.0 / below[-1])
                rgb[..., c] = np.clip(table, 0, 255).astype(np.float32)[levels[..., c]]
            continue
        when = np.arange(len(rgb)) / len(rgb)
        factor = (1.0 + FACTOR * _amount(amount, drift, when)).astype(np.float32)[:, None, None, None]
        if kind == "brightness":
            base = 0.0
        elif kind == "sharpness":
            base = np.stack([cv2.GaussianBlur(frame, (3, 3), 0) for frame in rgb])
        else:
            base = (rgb @ np.array([0.114, 0.587, 0.299], dtype=np.float32))[..., None]
            if kind == "contrast":
                base = base.mean()
        rgb = np.clip(base + factor * (rgb - base), 0, 255, dtype=np.float32)
    return rgb
