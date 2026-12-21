"""Compute Dual TV-L1 optical flow for every UCF-101 video and store it for train.py --tvl1.

    python extract_tvl1.py --data-root data/UCF101 --output data/ucf101_tvl1 --workers 32

Each video becomes <output>/<class>/<video>.tvl1.zip. The flow goes from each frame to the next, at the
video's own resolution (320 x 240), with OpenCV's default TV-L1 settings. It is stored as 16-bit integers
in units of 1/32 pixel, in compressed chunks of 16 flow fields, next to a metadata.json.

This needs OpenCV with the contrib modules and FFmpeg (pip install opencv-contrib-python-headless).
Run the same command again to continue after an interruption: finished videos are skipped. An existing
archive made from a different video file or with other settings stops the run instead of being replaced.
"""
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # one thread per worker process
    os.environ.setdefault(_name, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
from pathlib import Path
import tempfile
import time
import zipfile

import cv2
import numpy as np

SCALE = 32  # stored values per pixel
CHUNK = 16  # flow fields per .npy file
ALGORITHM = "opencv-dual-tvl1-default-forward-q32-v1"  # recorded in every archive


def extract(task):
    source, output = task
    output.parent.mkdir(parents=True, exist_ok=True)
    st = source.stat()
    identity = dict(source_size=st.st_size, source_mtime_ns=st.st_mtime_ns,
                    algorithm=ALGORITHM, opencv=cv2.__version__)
    if output.exists():
        with zipfile.ZipFile(output) as cached:
            metadata = json.loads(cached.read("metadata.json"))
            if all(metadata.get(k) == v for k, v in identity.items()):
                return "cached", 0
        raise RuntimeError(f"{output} was made from another file or with other settings. Delete it to recompute")
    cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)
    tmp = None
    try:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Cannot decode {source}")
        previous = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow = cv2.optflow.DualTVL1OpticalFlow_create()
        count, block = 0, []
        # Write to a temporary file and rename it at the end, so an archive is always complete.
        with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".partial", delete=False) as handle:
            tmp = Path(handle.name)
            with zipfile.ZipFile(handle, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    current = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    values = np.rint(flow.calc(previous, current, None) * SCALE)
                    if not np.isfinite(values).all() or values.min() < -32768 or values.max() > 32767:
                        raise ValueError(f"Invalid or out-of-range flow in {source}, pair {count}")
                    block.append(values.astype("<i2"))
                    previous = current
                    count += 1
                    if len(block) == CHUNK:
                        write_block(archive, count - len(block), block)
                        block.clear()
                if block:
                    write_block(archive, count - len(block), block)
                if not count:
                    raise RuntimeError(f"No frame pairs in {source}")
                archive.writestr("metadata.json", json.dumps(dict(
                    identity, pairs=count, frames=count + 1, height=previous.shape[0],
                    width=previous.shape[1], scale=SCALE, chunk_size=CHUNK,
                    layout="THW2", direction="t to t+1", components=["dx", "dy"])))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, output)
        return "written", count
    finally:
        cap.release()
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def write_block(archive, start, block):
    """One chunk: the fields from number start on, as an array (fields, H, W, 2)."""
    with archive.open(f"flow_{start:06d}.npy", "w") as member:
        np.save(member, np.stack(block), allow_pickle=False)


def initialize():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("UCF101_ROOT", "data/UCF101")),
                        help="Folder with UCF-101/. Default: $UCF101_ROOT or data/UCF101")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)),
                        help="Processes, one video each. Default: all available CPUs")
    parser.add_argument("--video", type=Path, help="Only this video, given relative to UCF-101/, such as "
                                                    "ApplyEyeMakeup/v_ApplyEyeMakeup_g01_c01.avi")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not cv2.videoio_registry.hasBackend(cv2.CAP_FFMPEG) or not hasattr(cv2, "optflow"):
        parser.error("This needs OpenCV with FFmpeg and the contrib modules: pip install opencv-contrib-python-headless")
    videos = (args.data_root / "UCF-101").resolve()
    out = args.output.resolve()
    paths = [videos / args.video] if args.video else sorted(videos.glob("*/*.avi"))
    if not paths or any(not p.is_file() for p in paths):
        parser.error(f"No videos found in {videos}")
    if not args.video and len(paths) != 13320:
        parser.error(f"Expected 13,320 UCF-101 videos in {videos}, found {len(paths)}")
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".extract.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error(f"Another extraction is writing to {out}")
    print(f"{len(paths)} videos, {args.workers} workers, OpenCV {cv2.__version__}", flush=True)
    tasks = [(p, out / p.relative_to(videos).with_suffix(".tvl1.zip")) for p in paths]
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as pool:
        for i, ((p, _), (status, pairs)) in enumerate(zip(tasks, pool.map(extract, tasks)), 1):
            print(f"{i}/{len(tasks)} {status} {pairs} pairs {p.name} ({time.monotonic() - start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
