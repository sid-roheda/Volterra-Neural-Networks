"""Background mixing: blend a still frame of another video behind the moving subject of a training clip.

The subject is found from the clip's own optical flow. Only the RGB clip changes, so the network
cannot rely on the scene alone and learns more from the action.
"""
import cv2
import numpy as np
import torch


def _foreground(flow):
    """A soft mask of where the clip moves, or None if nothing stands out."""
    # Flow is in units of 20 pixels. Subtract each frame's average motion, which is mostly the camera's.
    vectors = flow.numpy()
    residual = vectors - vectors.mean(axis=(-2, -1), keepdims=True)
    speed = np.hypot(residual[0], residual[1]) * 20.0
    # One mask for the whole clip, from the three fastest frames at each position, so it does not
    # flicker and a single bad flow field matters less.
    k = min(3, speed.shape[0])
    activity = np.partition(speed, -k, axis=0)[-k:].mean(axis=0)
    floor, peak = np.percentile(activity, (50, 95))
    if peak < 0.5 or peak - floor < 0.25:
        return None  # too little local motion, or no clear subject
    strength = np.clip((activity - floor) / float(peak - floor), 0, 1).astype(np.float32)
    # Grow the mask over nearby, slower parts of the subject and soften its edges.
    support = cv2.dilate(strength, np.ones((9, 9), np.uint8))
    return cv2.GaussianBlur(support, (0, 0), 2.5)


def _donor_crop(path, height, width, rng):
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open background video {path}")
        # Every UCF-101 video has at least 17 frames. Staying near the start avoids
        # the files whose headers report more frames than they hold.
        for _ in range(rng.randrange(16)):
            if not capture.grab():
                raise RuntimeError(f"Background video {path} is too short")
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Could not decode background video {path}")
    finally:
        capture.release()
    frame = cv2.resize(frame, (max(width, 171), max(height, 128)))
    top = rng.randrange(frame.shape[0] - height + 1)
    left = rng.randrange(frame.shape[1] - width + 1)
    crop = frame[top:top + height, left:left + width].astype(np.float32)
    crop -= np.array([90.0, 98.0, 102.0], dtype=np.float32)
    return torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(1)


def augment_background(rgb, flow, donor_path, rng):
    """Blend a frame of donor_path into the background of rgb (3, T, H, W), which is mean-subtracted.

    flow (2, T, H, W) locates the subject. The caller chooses the donor, from another action.
    """
    mask = _foreground(flow)
    if mask is None:
        return rgb
    donor = _donor_crop(donor_path, *rgb.shape[-2:], rng)
    # Keep at least 40% of the original background, in case the mask misses part of the subject.
    weight = torch.from_numpy((1.0 - mask) * 0.60)
    return torch.lerp(rgb, donor, weight)
