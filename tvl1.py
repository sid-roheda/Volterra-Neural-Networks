"""Optical flow stored on disk, read with --tvl1 FOLDER instead of computing Farneback flow while loading.

The layout of FOLDER is detected. For the video ApplyEyeMakeup/v_ApplyEyeMakeup_g01_c01.avi it can be:

  archive  FOLDER/ApplyEyeMakeup/v_ApplyEyeMakeup_g01_c01.tvl1.zip, as written by extract_tvl1.py: a
           metadata.json and the flow in chunks of consecutive fields (flow_000000.npy and on), each an
           array of 16-bit integers (chunk, H, W, 2) that holds pixels times the scale in the metadata
  images   FOLDER/v_ApplyEyeMakeup_g01_c01/flow_x_00001.jpg and flow_y_00001.jpg (as from denseflow)
  split    FOLDER/u/v_ApplyEyeMakeup_g01_c01/frame000001.jpg, and the same under FOLDER/v
  array    FOLDER/v_ApplyEyeMakeup_g01_c01.npy, shaped (T, H, W, 2), (T, 2, H, W) or (2, T, H, W)

The class folder in between is optional, and upper and lower case do not matter. x (or u) is the motion
to the right and y (or v) the motion down, in pixels of the stored size. The first field is the motion
from the first frame to the second. Images, and arrays of 8-bit integers, hold -bound..bound as 0..255.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import time
import zipfile

import cv2
import numpy as np

NAME = re.compile(r"(.*?)(\d+)(\.(?:jpe?g|png))", re.IGNORECASE)
COMPONENT = re.compile(r"(?:flow_?)?([xyuv])_?", re.IGNORECASE)
PAIRS = (("u", "v"), ("x", "y"), ("flow_x", "flow_y"))
ASPECT = 4 / 3  # UCF-101 videos are 320 x 240


def video_key(path):
    """Class/name.avi, as in the official lists."""
    return f"{path.parent.name}/{path.name}"


def _locate(folder, keys):
    """Where each video's flow is, directly in folder or in its class folder. Case does not matter."""
    def listing(path):
        with os.scandir(path) as entries:
            return {entry.name.lower(): entry.path for entry in entries}

    top, inside, found = listing(folder), {}, {}
    for key in keys:
        label, name = key.lower().split("/")
        stem = name.removesuffix(".avi")
        if label not in inside:
            inside[label] = listing(top[label]) if label in top and os.path.isdir(top[label]) else {}
        for place in (top, inside[label]):
            match = place.get(stem) or place.get(f"{stem}.npy") or place.get(f"{stem}.tvl1.zip")
            if match:
                found[key] = match
                break
    return found


def _series(folder, names):
    """Numbered images as (path before the number, digits, path after it, first number, count)."""
    parts = [NAME.fullmatch(name).groups() for name in names]
    if len({(before, after) for before, _, after in parts}) != 1:
        raise ValueError(f"Mixed file names in {folder}")
    numbers = sorted(int(number) for _, number, _ in parts)
    if numbers[-1] - numbers[0] + 1 != len(numbers):
        raise ValueError(f"Missing flow images in {folder}: {len(numbers)} files numbered {numbers[0]} to {numbers[-1]}")
    before, _, after = parts[0]
    return [os.path.join(folder, before), min(len(number) for _, number, _ in parts), after, numbers[0], len(numbers)]


def _archive_entry(path):
    """Check an archive's metadata and chunks without reading the flow."""
    with zipfile.ZipFile(path) as archive:
        meta = json.loads(archive.read("metadata.json"))
        count, chunk = meta["pairs"], meta["chunk_size"]
        scale = float(meta["scale"])
        if (meta["layout"] != "THW2" or meta["components"] != ["dx", "dy"]
                or meta["direction"] != "t to t+1" or meta["frames"] != count + 1
                or chunk <= 0 or not np.isfinite(scale) or scale <= 0):
            raise ValueError(f"Invalid flow metadata in {path}")
        for start in range(0, count, chunk):
            archive.getinfo(f"flow_{start:06d}.npy")
    return {"archive": path, "count": count, "chunk": chunk, "scale": scale,
            "height": meta["height"], "width": meta["width"]}


def _read_archive(entry, steps):
    """Flow fields (T, H, W, 2) in pixels. Each chunk is read once, however many of its fields are needed."""
    steps = list(steps)
    shape = (entry["height"], entry["width"], 2)
    fields = np.empty((len(steps), *shape), dtype=np.float32)
    groups = {}
    for position, step in enumerate(steps):
        if not 0 <= step < entry["count"]:
            raise IndexError(f"Flow index {step} outside {entry['archive']}")
        start = step - step % entry["chunk"]
        groups.setdefault(start, []).append((position, step - start))
    with zipfile.ZipFile(entry["archive"]) as archive:
        for start, requests in groups.items():
            name = f"flow_{start:06d}.npy"
            with archive.open(name) as member:
                block = np.load(member, allow_pickle=False)
            length = min(entry["chunk"], entry["count"] - start)
            if block.shape != (length, *shape) or block.dtype != np.dtype("<i2"):
                raise ValueError(f"Unexpected flow shape or dtype in {entry['archive']} / {name}")
            for position, offset in requests:
                fields[position] = block[offset]
    fields /= entry["scale"]
    return fields


def _describe(sources):
    """What to read for one video, and how many flow fields it has."""
    if len(sources) == 1 and sources[0].lower().endswith(".tvl1.zip"):
        return _archive_entry(sources[0])
    if len(sources) == 1 and sources[0].endswith(".npy"):
        shape = np.load(sources[0], mmap_mode="r").shape
        axis = next((a for a in (3, 1, 0) if len(shape) == 4 and shape[a] == 2), None)
        if axis is None:
            raise ValueError(f"{sources[0]} has shape {shape}, expected (T, H, W, 2), (T, 2, H, W) or (2, T, H, W)")
        return {"array": sources[0], "axis": axis, "count": shape[1] if axis == 0 else shape[0]}
    if len(sources) == 2:
        series = [_series(folder, [n for n in os.listdir(folder) if NAME.fullmatch(n)]) for folder in sources]
    else:
        groups = {}
        for name in os.listdir(sources[0]):
            match = NAME.fullmatch(name)
            component = match and COMPONENT.fullmatch(match[1])
            if component:
                groups.setdefault({"u": "x", "v": "y"}.get(component[1].lower(), component[1].lower()), []).append(name)
        if set(groups) != {"x", "y"}:
            raise ValueError(f"No flow_x_* and flow_y_* images in {sources[0]}")
        series = [_series(sources[0], groups[c]) for c in "xy"]
    if series[0][3:] != series[1][3:]:
        raise ValueError(f"x and y images differ in number: {sources[0]}")
    return {"images": series, "count": series[0][4]}


class StoredFlow:
    """Index of the stored flow of every video. read() gives flow fields in pixels of their stored size."""

    def __init__(self, folder, bound, index):
        self.folder, self.bound, self.index = str(folder), float(bound), index

    @classmethod
    def open(cls, folder, bound, videos, threads=32, quiet=False):
        """Find the flow of every video and check that it is complete. videos are paths of .avi files."""
        started = time.monotonic()
        folder = Path(folder).resolve()
        if not folder.is_dir():
            raise ValueError(f"--tvl1 {folder} is not a folder")
        paths = {video_key(path): path for path in videos}
        pair = next((p for p in PAIRS if all((folder / name).is_dir() for name in p)), None)
        places = [_locate(folder / name, paths) for name in pair] if pair else [_locate(folder, paths)]
        missing = [key for key in paths if any(key not in place for place in places)]
        if missing:
            raise ValueError(f"No flow in {folder} for {len(missing)} of {len(paths)} videos, such as {', '.join(missing[:3])}. "
                             f"See the README for the supported layouts")

        def check(key):
            try:
                entry = _describe([place[key] for place in places])
            except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
                return key, None, f"{key}: {error}"
            capture = cv2.VideoCapture(str(paths[key]), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
            frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            capture.release()
            return key, entry, frames

        index, broken, uneven = {}, [], []
        with ThreadPoolExecutor(threads) as pool:
            for key, entry, frames in pool.map(check, paths):
                if entry is None or entry["count"] < 16:
                    broken.append(frames if entry is None else f"{key} has only {entry['count']} flow fields")
                    continue
                index[key] = entry
                if not 0.9 * (frames - 1) <= entry["count"] <= frames + 1:
                    uneven.append(f"{key} ({frames} frames, {entry['count']} flow fields)")
        if broken:
            raise ValueError(f"Incomplete flow for {len(broken)} of {len(paths)} videos:\n  " + "\n  ".join(broken[:10]))
        if len(uneven) > 0.01 * len(paths):
            raise ValueError(f"{len(uneven)} of {len(paths)} videos do not have one flow field per frame:\n  " + "\n  ".join(uneven[:10]))
        stored = cls(folder, bound, index)
        first = next(iter(index.values()))
        kind = "archive" if "archive" in first else "array" if "array" in first else "split" if pair else "images"
        size = stored.read(next(iter(paths.values())), range(1)).shape[1:3]
        if abs(size[1] / size[0] / ASPECT - 1) > 0.05:
            raise ValueError(f"Stored flow is {size[1]} x {size[0]}, which is not the 4:3 shape of the videos. Was it cropped?")
        if not quiet:
            print(f"Flow from {folder}: layout '{kind}', {size[1]} x {size[0]}, {len(index)} videos checked in "
                  f"{time.monotonic() - started:.0f}s" + (f", {len(uneven)} with an unusual length: {', '.join(uneven[:3])}" if uneven else ""),
                  flush=True)
        return stored

    def save(self, path):
        temp = Path(f"{path}.tmp")
        temp.write_text(json.dumps({"folder": self.folder, "bound": self.bound, "index": self.index}))
        os.replace(temp, path)

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))

    def count(self, path):
        return self.index[video_key(path)]["count"]

    def read(self, path, steps):
        """Flow (T, H, W, 2) from each of these frames to the next frame."""
        entry = self.index[video_key(path)]
        if "archive" in entry:
            return _read_archive(entry, steps)
        if "array" in entry:
            data = np.load(entry["array"], mmap_mode="r")
            data = np.moveaxis(data[:, steps] if entry["axis"] == 0 else data[steps], entry["axis"], -1)
            if data.dtype != np.uint8:
                return np.ascontiguousarray(data, dtype=np.float32)
        else:
            fields = []
            for step in steps:
                images = []
                for before, digits, after, first, _ in entry["images"]:
                    name = f"{before}{first + step:0{digits}d}{after}"
                    images.append(cv2.imread(name, cv2.IMREAD_GRAYSCALE))
                    if images[-1] is None:
                        raise RuntimeError(f"Could not read {name}")
                fields.append(cv2.merge(images))
            data = np.stack(fields)
        return data.astype(np.float32) * (2.0 * self.bound / 255.0) - self.bound


def compare_with_farneback(stored, videos, steps=4, size=(171, 128)):
    """Compare the stored flow with Farneback flow of the same frames, and return a short report.

    A wrong bound, swapped axes or flow in other units would otherwise train without any error.
    """
    ours, theirs = [], []
    for path in videos:
        capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        gray = []
        for _ in range(stored.count(path) + 1):
            ok, frame = capture.read()
            if not ok:
                break
            gray.append(cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2GRAY))
        capture.release()
        chosen = np.unique(np.linspace(0, len(gray) - 2, steps).astype(int))
        for step, field in zip(chosen, stored.read(path, list(chosen))):
            farneback = cv2.calcOpticalFlowFarneback(gray[step], gray[step + 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
            field = cv2.resize(field, size, interpolation=cv2.INTER_AREA) * (size[0] / field.shape[1], size[1] / field.shape[0])
            moving = np.hypot(farneback[..., 0], farneback[..., 1]) > 0.5
            ours.append(field[moving])
            theirs.append(farneback[moving])
    ours, theirs = np.concatenate(ours).astype(np.float64), np.concatenate(theirs).astype(np.float64)
    if len(ours) < 1000:
        return "Too little motion in the sampled videos to check the stored flow"
    scale = np.median(np.hypot(*ours.T) / np.hypot(*theirs.T))
    # Archives hold full-resolution TV-L1, which finds large motions that Farneback misses at this size.
    # Compare their directions only, so those few vectors do not dominate, and give little weight to
    # vectors that barely move.
    if all("archive" in stored.index[video_key(path)] for path in videos):
        for vectors in (ours, theirs):
            lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors /= np.maximum(lengths, 0.5)
    # Uncentered correlations between stored (rows) and Farneback (columns) components.
    norms = np.sqrt((ours**2).sum(0))[:, None] * np.sqrt((theirs**2).sum(0))
    match = ours.T @ theirs / np.maximum(norms, 1e-9)
    report = f"agreement with Farneback: x {match[0, 0]:.2f}, y {match[1, 1]:.2f}, size ratio {scale:.2f}"
    if min(match[0, 0], match[1, 1]) < 0.3:
        hint = ""
        if min(match[0, 1], match[1, 0]) > 0.3:
            hint = " The x and y components look swapped."
        elif max(match[0, 0], match[1, 1]) < -0.3:
            hint = " The direction looks reversed."
        raise ValueError(f"The stored flow does not match the videos ({report}).{hint}")
    if not 0.5 < scale < 2.0:
        raise ValueError(f"The stored flow has the wrong size ({report}). Set --tvl1-bound to the limit used when it was extracted")
    return report
