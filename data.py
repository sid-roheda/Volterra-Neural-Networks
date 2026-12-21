"""UCF-101 clips for the two streams, from the official recognition splits.

Each item is an RGB clip (3, 16, 112, 112), its optical flow (2, 16, 112, 112), the label and the
video's index. Flow is computed with Farneback's method while loading, or read from stored TV-L1
files (tvl1.py). It is given in units of 20 pixels of the 112 x 112 crop.
"""
import math
import os
from pathlib import Path
import random
import re

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

import randaugment
from background import augment_background

# Each loader worker is a process of its own, so more OpenCV threads would only compete for CPUs.
cv2.setNumThreads(1)

SPLIT_SIZES = {1: (9537, 3783), 2: (9586, 3734), 3: (9624, 3696)}  # training and test videos
CLIP_LENGTH = 16
CROP_SIZE = 112
BGR_MEAN = np.array([90.0, 98.0, 102.0], dtype=np.float32)
FLOW_UNIT = 20.0  # pixels


def _read_list(path, class_ids, training):
    records = []
    groups = set()
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        fields = line.split()
        if len(fields) != (2 if training else 1):
            raise ValueError(f"Invalid annotation at {path}:{line_no}")
        relative = fields[0]
        match = re.fullmatch(r"([^/]+)/v_[^/]+_g(\d+)_c\d+\.avi", relative)
        if not match or match[1] not in class_ids:
            raise ValueError(f"Invalid video path at {path}:{line_no}: {relative}")
        label = class_ids[match[1]]
        if training and int(fields[1]) != label + 1:
            raise ValueError(f"Class index mismatch at {path}:{line_no}")
        group = (label, int(match[2]))
        groups.add(group)
        records.append((relative, group))
    return records, groups


def _official_lists(root, split):
    annotations = root / "ucfTrainTestlist"
    class_file = annotations / "classInd.txt"
    class_ids = {}
    for line in class_file.read_text().splitlines():
        index, name = line.split()
        if name in class_ids or not name.isalnum():
            raise ValueError(f"Invalid class name in {class_file}: {name}")
        class_ids[name] = int(index) - 1
    if len(class_ids) != 101 or set(class_ids.values()) != set(range(101)):
        raise ValueError(f"Expected 101 distinct class IDs, numbered from 1, in {class_file}")
    classes = sorted(class_ids, key=class_ids.get)

    train, train_groups = _read_list(annotations / f"trainlist{split:02d}.txt", class_ids, True)
    test, test_groups = _read_list(annotations / f"testlist{split:02d}.txt", class_ids, False)
    if (len(train), len(test)) != SPLIT_SIZES[split]:
        raise ValueError(f"Unexpected split {split} sizes: {len(train)} train, {len(test)} test")
    if train_groups & test_groups:
        raise ValueError(f"The same recording groups appear in training and test in split {split}")
    if {c for c, _ in train_groups} != set(range(101)) or {c for c, _ in test_groups} != set(range(101)):
        raise ValueError(f"Missing classes in split {split}")
    listed = {path for path, _ in train + test}
    if len(listed) != len(train) + len(test):
        raise ValueError(f"Duplicate videos in split {split}")

    # One listing per class folder is much faster than 13,320 file checks on network storage.
    actual = set()
    for name in classes:
        with os.scandir(root / "UCF-101" / name) as entries:
            actual.update(f"{name}/{e.name}" for e in entries if e.name.endswith(".avi") and e.is_file())
    if actual != listed:
        raise ValueError(f"UCF-101 files differ from the official lists: "
                         f"missing {sorted(listed - actual)[:3]}, unexpected {sorted(actual - listed)[:3]}")
    return classes, train, test, train_groups


def _clip_indices(count, training, clip_index, clips):
    """16 frame numbers, up to 4 frames apart. Test clips are spread evenly over the video."""
    stride = min(4, (count - 1) // CLIP_LENGTH)  # the last frame needs a next frame for its flow
    if stride < 1:
        raise ValueError(f"Need at least {CLIP_LENGTH + 1} decodable frames, found {count}")
    if training:
        stride = random.randint(1, stride)
    last_start = count - 1 - CLIP_LENGTH * stride
    if training:
        start = random.randint(0, last_start)
    elif clips == 1:
        start = last_start // 2
    else:
        start = round(last_start * clip_index / (clips - 1))
    return range(start, start + CLIP_LENGTH * stride, stride)


def _random_rectangle(height, width, area_range, max_aspect):
    """A random rectangle with an area share in area_range, drawn only from sizes that fit."""
    ratio = math.exp(random.uniform(-math.log(max_aspect), math.log(max_aspect)))
    area = height * width
    maximum = min(area_range[1] * area, height**2 * ratio, width**2 / ratio)
    target = random.uniform(area_range[0] * area, maximum)
    h = round(math.sqrt(target / ratio))
    w = round(math.sqrt(target * ratio))
    top = random.randint(0, height - h)
    left = random.randint(0, width - w)
    return slice(top, top + h), slice(left, left + w)


def _frame_pairs(frames, indices, stored):
    """The clip's frames, and for each one either the next decoded frame or its stored flow."""
    sources = np.stack([frames[t] for t in indices])
    if stored:
        return sources, stored(indices), indices.step
    destinations = np.stack([frames[t + 1] for t in indices])
    return sources, destinations, indices.step


def _read_flow(source, path, steps, rows, cols):
    """Stored flow, cropped like the frames, in pixels of the final crop."""
    fields = []
    for field in source.read(path, steps):
        height, width = field.shape[:2]
        patch = cv2.resize(field, (171, 128), interpolation=cv2.INTER_AREA)[rows, cols]
        # Resizing a picture also changes how many pixels each motion covers.
        scale = np.float32((171 / width * CROP_SIZE / patch.shape[1], 128 / height * CROP_SIZE / patch.shape[0]))
        fields.append((patch if patch.shape[:2] == (CROP_SIZE, CROP_SIZE) else cv2.resize(patch, (CROP_SIZE, CROP_SIZE))) * scale)
    return np.stack(fields)


def _sample_frames(path, training, clip_index, clips, area=(0.50, 0.90), source=None):
    """Cropped frames, the next frame of each (or with a StoredFlow source, the flow to it), and the stride.

    Frames are resized to 171 x 128. Training takes a random crop of 50% to 90% of that area and resizes
    it to 112 x 112. Testing takes the central 112 x 112.
    """
    if training:
        rows, cols = _random_rectangle(128, 171, area, 1.25)
    else:
        top, left = (128 - CROP_SIZE) // 2, (171 - CROP_SIZE) // 2
        rows, cols = slice(top, top + CROP_SIZE), slice(left, left + CROP_SIZE)

    def cropped(frame):
        patch = cv2.resize(frame, (171, 128))[rows, cols]
        return cv2.resize(patch, (CROP_SIZE, CROP_SIZE)) if training else patch

    stored, usable = None, float("inf")
    if source:
        stored, usable = (lambda steps: _read_flow(source, path, steps, rows, cols)), source.count(path) + 1
    params = [cv2.CAP_PROP_N_THREADS, 1]
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, params)
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open {path}. OpenCV needs FFmpeg support to read the UCF-101 videos")
        count = min(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), usable)
        if count > CLIP_LENGTH:
            indices = _clip_indices(count, training, clip_index, clips)
            if indices.start == 0 or capture.set(cv2.CAP_PROP_POS_FRAMES, indices.start):
                # Decode each frame once, even where the pairs overlap at stride 1.
                needed = set(indices)
                if not stored:
                    needed.update(t + 1 for t in indices)
                frames = {}
                for t in range(indices.start, indices[-1] + 2):
                    if not capture.grab():
                        break
                    if t in needed:
                        ok, frame = capture.retrieve()
                        if not ok:
                            break
                        frames[t] = cropped(frame)
                else:
                    return _frame_pairs(frames, indices, stored)
    finally:
        capture.release()

    # Some UCF-101 files report more frames than they hold. If seeking or decoding failed,
    # read the whole video in order and choose the clip from the frames that were decoded.
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, params)
    decoded = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            decoded.append(cropped(frame).copy())
    finally:
        capture.release()
    if len(decoded) <= CLIP_LENGTH:
        raise RuntimeError(f"Only {len(decoded)} usable frames in {path}")
    indices = _clip_indices(min(len(decoded), usable), training, clip_index, clips)
    return _frame_pairs(decoded, indices, stored)


def clip_and_flow(path, training, clip_index, clips, area=(0.50, 0.90), plan=(), source=None):
    """Cropped BGR frames (T, H, W, 3), their gray versions, and the flow to each next frame (T, H, W, 2).

    The last value is the motion that a RandAugment plan added, or None. The flow is read from source
    (a tvl1.StoredFlow) if there is one, and computed with Farneback's method otherwise.
    """
    frames, following, stride = _sample_frames(path, training, clip_index, clips, area, source)
    if training and random.random() < 0.5:
        frames = frames[:, :, ::-1].copy()
        following = following[:, :, ::-1].copy()
        if source:
            following[..., 0] *= -1.0
    camera = None
    if any(kind in randaugment.GEOMETRIC for kind, _, _ in plan):
        # The next frame is 1/stride of a clip step later, so the added motion is as smooth as a real camera's.
        times = np.arange(CLIP_LENGTH)
        now, later = (randaugment.transforms(plan, (times + delay) / CLIP_LENGTH, CROP_SIZE) for delay in (0, 1 / stride))
        frames = randaugment.warp(frames, now)
        following = randaugment.warp_flow(following, now, later) if source else randaugment.warp(following, later)
        camera = randaugment.camera_motion(now, later, CROP_SIZE) / FLOW_UNIT
    # Flow is computed on the cropped pixels, before any color change.
    gray = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames]
    if source:
        flow = following
    else:
        flow = np.empty((CLIP_LENGTH, CROP_SIZE, CROP_SIZE, 2), dtype=np.float32)
        for i in range(CLIP_LENGTH):
            flow[i] = cv2.calcOpticalFlowFarneback(
                gray[i], cv2.cvtColor(following[i], cv2.COLOR_BGR2GRAY), None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
    flow /= FLOW_UNIT
    return frames, gray, flow, camera


def load_clip(path, training, clip_index, clips, donor=None, plan=(), source=None):
    frames, gray, flow, camera = clip_and_flow(path, training, clip_index, clips, plan=plan, source=source)
    rgb = frames.astype(np.float32)
    if training:
        # One brightness, contrast and saturation change for the whole clip. Flow was already computed.
        brightness = random.uniform(0.9, 1.1)
        contrast = random.uniform(0.9, 1.1)
        saturation = random.uniform(0.9, 1.1)
        luma = np.stack(gray)[..., None].astype(np.float32)
        rgb *= saturation
        rgb += (1.0 - saturation) * luma
        rgb *= contrast
        rgb += (1.0 - contrast) * luma.mean()
        rgb *= brightness
        np.clip(rgb, 0, 255, out=rgb)
        rgb = randaugment.change_colors(rgb, plan)
    rgb -= BGR_MEAN
    rgb = torch.from_numpy(rgb).permute(3, 0, 1, 2)
    flow = torch.from_numpy(flow).permute(3, 0, 1, 2)
    if training and donor is not None:
        # Find the moving subject from the video's own motion, without the motion RandAugment added.
        own_motion = flow if camera is None else flow - torch.from_numpy(camera).permute(3, 0, 1, 2)
        rgb = augment_background(rgb, own_motion, *donor)
    if training and random.random() < 0.2:
        rows, cols = _random_rectangle(CROP_SIZE, CROP_SIZE, (0.02, 0.15), 2.0)
        rgb[:, :, rows, cols] = 0
        flow[:, :, rows, cols] = 0
    return rgb, flow


class UCF101(Dataset):
    """Clips ordered by video. Optionally holds out some recording groups of the training list for validation.

    For testing, set clips to the number of evenly spaced clips per video. In training, a share of clips
    (background) gets the background of another action's video, and randaugment = (N, M) applies N random
    changes of strength M to each clip.
    """

    def __init__(self, root, split, phase, clips=1, val_groups=0, seed=42, background=0.5, randaugment=None):
        root = Path(root).resolve()
        split = int(split)
        if split not in SPLIT_SIZES or phase not in ("train", "val", "test"):
            raise ValueError("Use split 1, 2 or 3 and phase train, val or test")
        if clips < 1 or val_groups < 0 or (phase == "val" and val_groups == 0):
            raise ValueError("clips must be positive, and validation needs val_groups > 0")

        self.classes, train, test, groups = _official_lists(root, split)
        self.phase = phase
        self.clips = clips
        self.background = background
        self.randaugment = randaugment
        self.flow_source = None  # a tvl1.StoredFlow, or None for Farneback flow
        selected = test if phase == "test" else train
        if phase != "test" and val_groups:
            rng = random.Random(seed)
            held_out = set()
            for label, name in enumerate(self.classes):
                candidates = sorted(group for group in groups if group[0] == label)
                if val_groups >= len(candidates):
                    raise ValueError(f"val_groups={val_groups} leaves no training groups for {name}")
                held_out.update(rng.sample(candidates, val_groups))
            selected = [(path, group) for path, group in train
                        if (group in held_out) == (phase == "val")]
        self.videos = [(root / "UCF-101" / path, group[0]) for path, group in selected]

    def __len__(self):
        return len(self.videos) * self.clips

    def __getitem__(self, index):
        video_index, clip_index = divmod(index, self.clips)
        path, label = self.videos[video_index]
        donor, plan = None, ()
        if self.phase == "train":
            # A generator of its own, so these choices do not shift the other random draws of the clip.
            rng = random.Random((torch.initial_seed() << 32) + index)
            if rng.random() < self.background:
                for _ in range(16):
                    donor_path, donor_label = rng.choice(self.videos)
                    if donor_label != label:
                        donor = (donor_path, rng)
                        break
            if self.randaugment:
                plan = randaugment.draw(*self.randaugment, rng)
        rgb, flow = load_clip(path, self.phase == "train", clip_index, self.clips, donor, plan, self.flow_source)
        return rgb, flow, label, video_index
