"""Train and test VNN on one official UCF-101 split.

    python train.py --data-root data/UCF101 --tvl1 data/ucf101_tvl1     # stored TV-L1 flow
    python train.py --data-root data/UCF101                              # Farneback flow, computed while loading
    python train.py --eval-only runs/vnn_tvl1_split01/last.pt --tvl1 data/ucf101_tvl1

Training runs on one GPU, or on several with torchrun. Every 20 epochs, and after the last one, a copy of
the averaged (EMA) weights is tested in a background process while training continues. Running the same
command again resumes an interrupted run.
"""
import argparse
import copy
import fcntl
import json
import math
import os
import random
import subprocess
import sys
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from data import UCF101
from model import NAME, PARAMETERS, VNN, deployed_state
from tvl1 import StoredFlow, compare_with_farneback
from volterra import compile_model

# Checkpoints from earlier versions of this code leave out settings that had these values.
OMITTED_SETTINGS = {"background_prob": 0.25, "mixup_alpha": 0.2, "randaugment": None,
                    "flow": "farneback", "tvl1_bound": None}
EVAL_SAVE_BATCHES = 100  # a background test saves its progress this often, so it can resume


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("UCF101_ROOT", "data/UCF101")),
                        help="Folder with UCF-101/ and ucfTrainTestlist/. Default: $UCF101_ROOT or data/UCF101")
    parser.add_argument("--tvl1", type=Path, metavar="FOLDER",
                        help="Read optical flow stored in this folder (see the README for the layouts). "
                             "Without it, Farneback flow is computed while loading")
    parser.add_argument("--tvl1-bound", type=float, default=20.0,
                        help="For flow stored as images: the motion in pixels that 0 and 255 stand for. Default: 20")
    parser.add_argument("--split", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--output", type=Path, help="Run folder. Default: runs/vnn_<flow>_split<N>")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--stop-epoch", type=int,
                        help="Pause after this epoch. The learning rate schedule still follows --epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Clips per GPU. Default: 16")
    parser.add_argument("--workers", type=int, default=12, help="Loader processes per GPU. Default: 12")
    parser.add_argument("--lr", type=float, default=5e-4, help="Peak learning rate. Default: 5e-4")
    parser.add_argument("--weight-decay", type=float, default=0.05, help="Default: 0.05")
    parser.add_argument("--clip-norm", type=float, default=10.0, help="Gradient norm limit, 0 for none. Default: 10")
    parser.add_argument("--aux-weight", type=float, default=0.3, help="Weight of each stream's own loss. Default: 0.3")
    parser.add_argument("--background-prob", type=float, default=0.5,
                        help="Share of training clips that get another video's background. Default: 0.5")
    parser.add_argument("--mixup-alpha", type=float, default=0.2,
                        help="Mixup draws its share from Beta(alpha, alpha). Default: 0.2")
    parser.add_argument("--randaugment", type=int, nargs=2, metavar=("N", "M"), default=[2, 5],
                        help="N random changes of strength M (1 to 10) per training clip, or 0 0 for none. Default: 2 5")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-groups", type=int, default=0,
                        help="Hold out this many recording groups per action from the training list, for validation")
    parser.add_argument("--eval-every", type=int, default=20, help="Test every this many epochs, and after the last. Default: 20")
    parser.add_argument("--eval-clips", type=int, default=5, help="Odd number of clips per test video. Default: 5")
    parser.add_argument("--eval-workers", type=int, default=4, help="Loader processes of the background test. Default: 4")
    parser.add_argument("--eval-batch-size", type=int, default=8, help="Clips per batch in the background test. Default: 8")
    parser.add_argument("--eval-only", type=Path, metavar="CHECKPOINT",
                        help="Test the EMA weights of a run's last.pt, or weights saved with --export, and exit")
    parser.add_argument("--export", type=Path, metavar="FILE",
                        help="With --eval-only: also save the tested weights, with calibrated BatchNorm, to FILE")
    parser.add_argument("--compile", action="store_true", help="Compile the model for training (one GPU only, needs a C compiler)")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Check the setup with one training step and one inference pass, without saving anything")
    parser.add_argument("--test-snapshot", type=Path, help=argparse.SUPPRESS)  # used by the background test
    args = parser.parse_args()
    if args.randaugment == [0, 0]:
        args.randaugment = None
    elif not (args.randaugment[0] >= 1 and 1 <= args.randaugment[1] <= 10):
        parser.error("--randaugment needs at least one change and a strength from 1 to 10, or 0 0")
    if args.mixup_alpha <= 0:
        parser.error("--mixup-alpha must be positive")
    if args.tvl1_bound <= 0:
        parser.error("--tvl1-bound must be positive")
    if not 0 <= args.background_prob <= 1:
        parser.error("--background-prob must lie between 0 and 1")
    if args.aux_weight < 0:
        parser.error("--aux-weight cannot be negative")
    if args.stop_epoch is not None and not 1 <= args.stop_epoch <= args.epochs:
        parser.error("--stop-epoch must lie between 1 and --epochs")
    if args.lr <= 0 or args.weight_decay < 0 or args.clip_norm < 0:
        parser.error("Use a positive learning rate, and weight decay and clip norm of at least 0")
    if min(args.epochs, args.batch_size, args.eval_clips) < 1 or args.eval_clips % 2 == 0:
        parser.error("Use positive epochs and batch size, and a positive odd number of test clips")
    if args.eval_workers < 0 or args.eval_batch_size < 1 or args.eval_every < 1:
        parser.error("Use at least 0 test workers, and a positive test batch size and test interval")
    if args.workers < 0 or args.val_groups < 0 or args.seed < 0:
        parser.error("Workers, held-out groups and the seed cannot be negative")
    if args.eval_only and args.smoke_test:
        parser.error("Choose one of --eval-only and --smoke-test")
    if args.export and not args.eval_only:
        parser.error("--export needs --eval-only")
    if args.output is None:
        suffix = f"_val{args.val_groups}" if args.val_groups else ""
        flow = "tvl1" if args.tvl1 else "farneback"
        args.output = Path("runs") / f"vnn_{flow}_split{args.split:02d}{suffix}"
    return args


def seed_process(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def open_flow(args, *datasets, rank=0):
    """With --tvl1, check that every video of the datasets has complete stored flow, and use it."""
    if not args.tvl1:
        return None
    videos = list(dict.fromkeys(path for data in datasets for path, _ in data.videos))
    source = StoredFlow.open(args.tvl1, args.tvl1_bound, videos, quiet=rank != 0)
    if rank == 0:
        sample = random.Random(0).sample(videos, min(24, len(videos)))
        print(f"Stored flow check: {compare_with_farneback(source, sample)}", flush=True)
    for data in datasets:
        data.flow_source = source
    return source


def flow_name(config):
    return "stored TV-L1" if config.get("flow") == "tvl1" else "Farneback"


def loader(dataset, args, sampler):
    return DataLoader(dataset, batch_size=args.batch_size, sampler=sampler,
                      num_workers=args.workers, pin_memory=args.device == "cuda",
                      prefetch_factor=2 if args.workers else None)


def predict(model, rgb, flow, device, **options):
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model(rgb, flow, **options).float()


def mixup(rgb, flow, labels, alpha):
    # RGB and flow share the partner clip and the mixing share.
    lam = float(np.random.beta(alpha, alpha))
    partner = torch.randperm(len(labels), device=labels.device)
    targets = F.one_hot(labels, num_classes=101).float()
    return (torch.lerp(rgb, rgb[partner], lam),
            torch.lerp(flow, flow[partner], lam),
            torch.lerp(targets, targets[partner], lam))


def learning_rate(step, steps_per_epoch, epochs, peak):
    """Linear warmup over 5 epochs, then cosine decay to zero."""
    warmup = min(5, epochs) * steps_per_epoch
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, epochs * steps_per_epoch - warmup - 1)
    return 0.5 * peak * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def update_ema(ema, model):
    for average, current in zip(ema.parameters(), model.parameters(), strict=True):
        average.lerp_(current, 1.0 - 0.999)


def log_progress(message, device):
    readings = []
    if device.type == "cuda":
        used = torch.cuda.memory_allocated(device) / 2**30
        reserved = torch.cuda.memory_reserved(device) / 2**30
        readings.append(f"GPU allocated {used:.2f} GiB, reserved {reserved:.2f} GiB")
    # In a container, memory use includes the loader processes and the file cache.
    try:
        group = Path("/sys/fs/cgroup")
        current = int((group / "memory.current").read_text()) / 2**30
        limit = (group / "memory.max").read_text().strip()
        capacity = "" if limit == "max" else f" / {int(limit) / 2**30:.1f}"
        readings.append(f"cgroup memory {current:.1f}{capacity} GiB")
    except (OSError, ValueError):
        pass
    print(" | ".join([time.strftime("%Y-%m-%d %H:%M:%S %Z"), message, *readings]), flush=True)


@torch.no_grad()
def calibrate_batchnorm(ema, data, args, device):
    """Recompute the BatchNorm statistics of the EMA weights on 256 training videos, without augmentation."""
    clean = copy.copy(data)  # same videos, but loaded like test clips
    clean.phase = "val"
    rng = random.Random(args.seed)
    indices = rng.sample(range(len(clean)), min(256, len(clean)))
    log_progress(f"Calibrating BatchNorm on {len(indices)} training videos", device)
    norms = [m for m in ema.modules() if isinstance(m, torch.nn.BatchNorm3d)]
    for layer in norms:
        layer.reset_running_stats()
        layer.momentum = None  # average over all calibration batches
        layer.train()
    for rgb, flow, _, _ in loader(clean, args, indices):
        predict(ema, rgb.to(device), flow.to(device), device)
    ema.eval()


def train_epoch(model, raw, ema, batches, device, optimizer, args, epoch, rank, tests=None):
    model.train()
    stats = torch.zeros(3, device=device, dtype=torch.float64)  # loss, correct, clips
    norms = torch.zeros(3, device=device, dtype=torch.float64)  # sum, clipped steps, steps
    stream_losses = torch.zeros(2, device=device, dtype=torch.float64)  # RGB, flow
    for step, batch in enumerate(batches, 1):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(epoch * len(batches) + step - 1, len(batches), args.epochs, args.lr)
        optimizer.zero_grad(set_to_none=True)
        inputs = [tensor.to(device, non_blocking=True) for tensor in batch[:3]]
        rgb, flow, targets = mixup(*inputs, args.mixup_alpha)
        # A short last batch would otherwise make torch.compile build a second graph.
        short = args.compile and len(targets) != args.batch_size
        with torch.compiler.set_stance("force_eager" if short else "default"):
            logits, *stream_logits = predict(model, rgb, flow, device)
        separate = torch.stack([F.cross_entropy(s, targets, label_smoothing=0.1) for s in stream_logits])
        stream_losses += separate.detach() * len(targets)
        loss = F.cross_entropy(logits, targets, label_smoothing=0.1)  # reported without the stream losses
        total = loss + args.aux_weight * separate.sum()
        if not total.isfinite():
            raise FloatingPointError(f"Nonfinite training loss at step {step}")
        total.backward()
        if args.smoke_test:
            for name, param in model.named_parameters():
                if param.requires_grad and (param.grad is None or not param.grad.isfinite().all()):
                    raise RuntimeError(f"Missing or nonfinite gradient for {name}")
        if args.clip_norm:
            # Gradients are already averaged over GPUs, so every GPU sees the same norm.
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm, error_if_nonfinite=True)
            norms += torch.stack((norm, norm > args.clip_norm, torch.ones_like(norm)))
        optimizer.step()
        update_ema(ema, raw)
        stats[0] += loss.detach() * len(targets)
        # A prediction counts by the predicted class's share in the Mixup label.
        stats[1] += targets.gather(1, logits.argmax(1, keepdim=True)).sum()
        stats[2] += len(targets)
        if args.smoke_test:
            model.eval()
            with torch.no_grad():
                scores = predict(model, rgb, flow, device)
                assert scores.shape == (len(targets), 101) and scores.isfinite().all()
            break
        if tests and step % 25 == 0:
            tests.poll()
        if rank == 0 and (step == 1 or step % 50 == 0):
            print(f"  step {step}/{len(batches)}  loss {loss.item():.4f}", flush=True)
    if dist.is_initialized():
        dist.all_reduce(stats)
        dist.all_reduce(stream_losses)
    loss_total, correct, count = stats.tolist()
    metrics = {"train_loss": loss_total / count, "train_top1": 100 * correct / count,
               "lr": optimizer.param_groups[0]["lr"]}
    if args.clip_norm:
        norm_total, clipped, steps = norms.tolist()
        metrics.update(grad_norm=round(norm_total / steps, 4), clipped_steps=round(100 * clipped / steps, 1))
    rgb_loss, flow_loss = (stream_losses / count).tolist()
    metrics.update(train_loss_rgb=rgb_loss, train_loss_flow=flow_loss)
    return metrics


@torch.inference_mode()
def evaluate(model, dataset, args, device, rank, world, clips, evaluation_id=None):
    """Average each video's logits over its clips. Each GPU tests whole videos."""
    model.eval()
    if dist.is_initialized():
        for buffer in model.buffers():
            dist.broadcast(buffer, src=0)
    indices = [v * clips + c for v in range(rank, len(dataset.videos), world) for c in range(clips)]
    scores = torch.zeros(len(dataset.videos), 101, device=device)
    centers = torch.zeros_like(scores)  # the middle clip of each video alone
    options, streams = {}, None
    if hasattr(model, "aux"):  # also score each stream on its own
        options, streams = {"streams": True}, torch.zeros(2, *scores.shape, device=device)
    counts = torch.zeros(len(dataset.videos), device=device, dtype=torch.long)
    seen = 0
    prior_seconds = 0.0
    # A background test saves its sums as it goes, under the ID of the weights it tests.
    progress = args.output / "eval_progress.pt" if evaluation_id is not None else None
    if progress is not None and progress.is_file():
        saved = torch.load(progress, map_location="cpu", weights_only=True)
        if saved["evaluation_id"] == evaluation_id:
            seen = saved["seen"]
            prior_seconds = saved["seconds"]
            scores.copy_(saved["scores"])
            centers.copy_(saved["centers"])
            counts.copy_(saved["counts"])
            if streams is not None:
                streams.copy_(saved["streams"])
            if not 0 <= seen <= len(indices) or counts.sum().item() != seen:
                raise RuntimeError("Saved test progress does not add up")
            log_progress(f"Resuming the test after {seen}/{len(indices)} clips", device)
        del saved
    started = time.monotonic()
    if rank == 0 and not seen:
        log_progress(f"{dataset.phase} started, {len(indices)} clips on GPU 0", device)
    last_report = started
    for step, batch in enumerate(loader(dataset, args, indices[seen:]), 1):
        logits = predict(model, batch[0].to(device, non_blocking=True),
                         batch[1].to(device, non_blocking=True), device, **options)
        if not logits.isfinite().all():
            raise FloatingPointError("Nonfinite test logits")
        ids = batch[3].to(device)
        if streams is not None:
            streams.index_add_(1, ids, logits[1:])
            logits = logits[0]
        scores.index_add_(0, ids, logits)
        counts.index_add_(0, ids, torch.ones_like(ids))
        center = torch.arange(seen, seen + len(ids), device=device) % clips == clips // 2
        centers[ids[center]] = logits[center]
        seen += len(ids)
        if progress is not None and (step % EVAL_SAVE_BATCHES == 0 or seen == len(indices)):
            save_atomic(progress, {
                "evaluation_id": evaluation_id, "seen": seen,
                "seconds": prior_seconds + time.monotonic() - started,
                "scores": scores.cpu(), "centers": centers.cpu(), "counts": counts.cpu(),
                **({} if streams is None else {"streams": streams.cpu()}),
            })
        if rank == 0:
            now = time.monotonic()
            if step == 1 or now - last_report >= 10 or seen == len(indices):
                log_progress(f"{dataset.phase} on GPU 0: {seen}/{len(indices)} clips in "
                             f"{prior_seconds + now - started:.1f}s", device)
                last_report = now
    if dist.is_initialized():
        for tensor in (counts, scores, centers, *(() if streams is None else (streams,))):
            dist.all_reduce(tensor)
    if not torch.all(counts == clips):
        raise RuntimeError("Some test videos were not fully tested")
    truth = torch.tensor([label for _, label in dataset.videos], device=device)

    def accuracy(output):
        return 100.0 * (output.argmax(1) == truth).sum().item() / len(truth)

    scores /= clips
    result = {"loss": F.cross_entropy(scores, truth).item(), "videos": len(truth), "clips": clips,
              "single_top1": accuracy(centers), "video_top1": accuracy(scores)}
    if streams is not None:
        result.update(rgb_top1=accuracy(streams[0]), flow_top1=accuracy(streams[1]))
    if prior_seconds:
        result["prior_test_seconds"] = prior_seconds
    return result


def save_atomic(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as stream:
        torch.save(data, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def write_reports(output, history, split):
    """metrics.jsonl with every epoch, and test.json with the latest test."""
    if not history:
        return
    reports = {"metrics.jsonl": "".join(json.dumps(row) + "\n" for row in history)}
    last = next((row for row in reversed(history) if "test_video_top1" in row), None)
    if last is not None:
        test = {"epoch": last["epoch"], "split": split, "weights": "ema",
                "clips": last["test_clips"], "videos": last["test_videos"],
                "single_top1": last["test_single_top1"], "video_top1": last["test_video_top1"],
                "loss": last["test_loss"]}
        test.update({k: last[f"test_{k}"] for k in ("rgb_top1", "flow_top1") if f"test_{k}" in last})
        reports["test.json"] = json.dumps(test, indent=2) + "\n"
    for name, text in reports.items():
        path = output / name
        temp = output / (name + ".tmp")
        temp.write_text(text)
        os.replace(temp, path)


def test_snapshot(args, device):
    """Background test of one saved snapshot, in a process of its own."""
    path = args.test_snapshot
    args.output = path.parent.parent
    # Wait for any test still running from an interrupted earlier start.
    with (args.output / "eval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        job = torch.load(path, map_location="cpu", weights_only=True)
        if "metrics" in job:
            return
        epoch = job["epoch"]
        config = job["config"]
        seed_process(config["seed"])
        args.seed = config["seed"]
        args.split = config["split"]
        args.workers = args.eval_workers
        args.batch_size = config["batch_size"]
        clips = config["eval_clips"]
        started = time.monotonic()
        log_progress(f"Starting the test of epoch {epoch} with {flow_name(config)} flow", device)
        model = VNN().eval()
        load_weights(model, job.pop("ema"))
        model.to(device)
        train = UCF101(args.data_root, args.split, "train", val_groups=config["val_groups"], seed=args.seed)
        test = UCF101(args.data_root, args.split, "test", clips=clips)
        if test.classes != job["classes"]:
            raise ValueError("The snapshot's classes differ from the test data")
        if config.get("flow") == "tvl1":
            train.flow_source = test.flow_source = StoredFlow.load(args.output / "tvl1_index.json")
        calibrate_batchnorm(model, train, args, device)  # with the training batch size
        args.batch_size = args.eval_batch_size
        result = evaluate(model, test, args, device, 0, 1, clips, job["evaluation_id"])
        elapsed = time.monotonic() - started + result.get("prior_test_seconds", 0.0)
        job["metrics"] = {
            "test_single_top1": result["single_top1"], "test_video_top1": result["video_top1"],
            "test_clips": clips, "test_videos": result["videos"], "test_loss": result["loss"],
            "eval_seconds": round(elapsed, 2),
            **{f"test_{k}": result[k] for k in ("rgb_top1", "flow_top1") if k in result},
        }
        # The small result replaces the weights in the same file.
        save_atomic(path, job)
        print(f"Epoch {epoch} test complete", json.dumps(job["metrics"]), flush=True)


class BackgroundTests:
    """Tests EMA snapshots one at a time, in epoch order, in a child process. Results go into history."""

    def __init__(self, args, history):
        self.args = args
        self.history = history
        self.jobs = args.output / "eval_jobs"
        self.jobs.mkdir(exist_ok=True)
        self.process = None
        self.active_epoch = None
        self.failed = set()

    def path(self, epoch):
        return self.jobs / f"epoch_{epoch:04d}.pt"

    def stage(self, metrics, ema, config, classes, evaluation_id):
        # The snapshot is saved before last.pt refers to it.
        epoch = metrics["epoch"]
        metrics["evaluation_id"] = evaluation_id or uuid.uuid4().hex
        save_atomic(self.path(epoch), {
            "epoch": epoch, "evaluation_id": metrics["evaluation_id"],
            "ema": ema.state_dict(), "config": config, "classes": classes,
        })
        print(f"Epoch {epoch} EMA snapshot queued for testing", flush=True)

    def launch(self, epoch):
        args = self.args
        command = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--test-snapshot", str(self.path(epoch)), "--device", args.device,
            "--data-root", str(args.data_root), "--eval-workers", str(args.eval_workers),
            "--eval-batch-size", str(args.eval_batch_size),
        ]
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "TORCHELASTIC_ERROR_FILE"):
            env.pop(key, None)
        with (args.output / "eval.log").open("a") as log:
            self.process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        self.active_epoch = epoch
        print(f"Background test started for epoch {epoch}, PID {self.process.pid}", flush=True)

    def poll(self, wait=False):
        if self.process is not None:
            status = self.process.wait() if wait else self.process.poll()
            if status is None:
                return
            if status:
                self.failed.add(self.active_epoch)
                print(f"The test of epoch {self.active_epoch} exited with code {status}. "
                      "Training continues. See eval.log, and restart to retry.", flush=True)
            self.process = None
        for row in self.history:
            epoch = row["epoch"]
            if "evaluation_id" not in row or "test_video_top1" in row or epoch in self.failed:
                continue
            job = torch.load(self.path(epoch), map_location="cpu", weights_only=True, mmap=True)
            if job["epoch"] != epoch or job["evaluation_id"] != row["evaluation_id"]:
                raise RuntimeError(f"The snapshot of epoch {epoch} does not match the run")
            if "metrics" not in job:
                self.launch(epoch)
                return
            row.update(job["metrics"])
            write_reports(self.args.output, self.history, self.args.split)
            print(f"Epoch {epoch} background result", json.dumps(job["metrics"]), flush=True)

    def finish(self):
        while self.process is not None:
            self.poll(wait=True)
        if self.failed:
            raise RuntimeError(f"Training is saved. Restart to retry the failed tests {sorted(self.failed)}. See eval.log.")

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


def run_config(args, world):
    """The settings that a resumed run must share with the saved one."""
    return {"model": NAME, "split": args.split, "val_groups": args.val_groups, "seed": args.seed,
            "batch_size": args.batch_size, "world_size": world, "epochs": args.epochs,
            "eval_clips": args.eval_clips, "lr": args.lr, "weight_decay": args.weight_decay,
            "clip_norm": args.clip_norm, "aux_weight": args.aux_weight,
            "background_prob": args.background_prob, "mixup_alpha": args.mixup_alpha,
            "randaugment": args.randaugment, "flow": "tvl1" if args.tvl1 else "farneback",
            "tvl1_bound": args.tvl1_bound if args.tvl1 else None}


def load_weights(model, weights):
    """load_state_dict, with a plain message when the weights belong to another model."""
    expected = model.state_dict().keys()
    missing, unexpected = sorted(expected - weights.keys()), sorted(weights.keys() - expected)
    if missing or unexpected:
        raise ValueError(f"These weights don't fit {NAME}: {len(missing)} tensors missing, {len(unexpected)} "
                         f"unexpected, such as {(missing or unexpected)[0]}")
    model.load_state_dict(weights)


def test_checkpoint(model, config, test, args, device, rank, world):
    state = torch.load(args.eval_only, map_location="cpu", weights_only=True)
    saved = state["config"]
    if saved["split"] != args.split or state["classes"] != test.classes:
        raise ValueError("The checkpoint's split or classes differ from the test data")
    if flow_name(saved) != flow_name(config):
        raise ValueError(f"This checkpoint was trained with {flow_name(saved)} flow. "
                         f"{'Add' if saved.get('flow') == 'tvl1' else 'Leave out'} --tvl1 to match")
    if "ema" in state:  # a run's last.pt
        if not state["history"] or state["history"][-1]["epoch"] != state["epoch"]:
            raise ValueError("This run has an epoch waiting for its test. Resume it first")
        load_weights(model, state["ema"])
        row = state["history"][-1]
        calibrate = "evaluation_id" in row or "test_video_top1" not in row
    else:  # weights saved with --export, already calibrated
        load_weights(model, state["model"])
        calibrate = False
    if rank == 0 and calibrate:
        # Calibrate BatchNorm as the background test does, on the run's own training videos.
        calibration_args = copy.copy(args)
        calibration_args.seed = saved["seed"]
        calibration_args.batch_size = saved["batch_size"]
        calibration_data = UCF101(args.data_root, args.split, "train", val_groups=saved["val_groups"],
                                  seed=calibration_args.seed)
        open_flow(args, calibration_data)
        model.eval()
        calibrate_batchnorm(model, calibration_data, calibration_args, device)
    if rank == 0 and args.export:
        weights = {name: value.cpu() for name, value in model.state_dict().items()}
        exported = {"model": weights, "config": {**saved, "model": NAME}, "classes": state["classes"]}
        torch.save(exported, args.export)
        print(f"Saved the weights to {args.export}", flush=True)
    open_flow(args, test, rank=rank)
    metrics = evaluate(model, test, args, device, rank, world, args.eval_clips)
    if rank == 0:
        print("Test (EMA weights)", json.dumps(metrics), flush=True)


def run(args, device, rank, world):
    seed_process(args.seed)
    model = VNN().to(device)
    params = sum(p.numel() for p in deployed_state(dict(model.named_parameters())).values())
    extra = sum(p.numel() for p in model.parameters()) - params
    if params != PARAMETERS:
        raise RuntimeError(f"Expected {PARAMETERS:,} parameters, found {params:,}")
    config = run_config(args, world)
    test = UCF101(args.data_root, args.split, "test", clips=args.eval_clips)
    if args.eval_only:
        test_checkpoint(model, config, test, args, device, rank, world)
        return

    train = UCF101(args.data_root, args.split, "train", val_groups=args.val_groups, seed=args.seed,
                   background=args.background_prob, randaugment=args.randaugment)
    val = None
    if args.val_groups:
        val = UCF101(args.data_root, args.split, "val", val_groups=args.val_groups, seed=args.seed)
    flow_source = open_flow(args, train, test, *([val] if val else []), rank=rank)
    sampler = DistributedSampler(train, num_replicas=world, rank=rank, seed=args.seed)
    batches = loader(train, args, sampler)
    if rank == 0:
        print(f"{NAME}  {params:,} parameters  split {args.split}  train {len(train)}  "
              f"validation {len(val) if val else 0}  batch {world * args.batch_size}", flush=True)
        print(f"Recipe: {args.epochs} epochs, peak learning rate {args.lr:g}, weight decay {args.weight_decay:g}, "
              f"gradient clipping {args.clip_norm or 'off'}, Mixup Beta({args.mixup_alpha:g}, {args.mixup_alpha:g})", flush=True)
        print(f"Optical flow: {flow_name(config)}", flush=True)
        print(f"Background mixing on {100 * args.background_prob:g}% of training clips", flush=True)
        if args.randaugment:
            print("RandAugment: {} changes per clip at strength {}".format(*args.randaugment), flush=True)
        print(f"Stream losses: weight {args.aux_weight:g} each, from {extra:,} parameters used only in training", flush=True)
        if args.stop_epoch:
            print(f"Pausing after epoch {args.stop_epoch} of {args.epochs}", flush=True)
        print(f"Training accuracy is weighted by the Mixup labels. EMA weights are tested every {args.eval_every} "
              f"epochs and after the last: {len(test.videos)} videos, {args.eval_clips} clips each.", flush=True)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    groups = [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    last = args.output / "last.pt"
    history = []
    pending = None
    evaluation_id = None
    if not args.smoke_test:
        if rank == 0:
            args.output.mkdir(parents=True, exist_ok=True)
            lock = (args.output / "train.lock").open("a")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # one trainer per run folder
            if flow_source:
                flow_source.save(args.output / "tvl1_index.json")  # for the background tests
        if world > 1:
            dist.barrier()
        if last.exists():
            state = torch.load(last, map_location="cpu", weights_only=True)
            # The model is checked by its weights below, so a run saved under another name still resumes.
            saved = {**OMITTED_SETTINGS, **state["config"], "model": NAME}
            if saved != config or state["classes"] != train.classes:
                raise ValueError("These settings differ from the saved run's. Use a new --output folder.")
            load_weights(model, state["model"])
            load_weights(ema, state["ema"])
            optimizer.load_state_dict(state["optimizer"])
            history, pending = state["history"], state["pending"]
            if pending is not None and world == 1:
                # An epoch saved before its validation finished. Give its test a fixed ID.
                evaluation_id = state.get("evaluation_id") or f"resumed-{last.stat().st_mtime_ns}-{state['epoch']}"
            if state["epoch"] != len(history) + int(pending is not None):
                raise ValueError("The checkpoint's epoch and history disagree")
            config = state["config"]  # keep saving it as it was
            del state
            if rank == 0:
                print(f"Resumed after {len(history)} epochs", flush=True)

    def checkpoint(epoch, pending_metrics):
        return {"config": config, "epoch": epoch, "classes": train.classes,
                "model": model.state_dict(), "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(), "history": history, "pending": pending_metrics}

    if args.compile:
        if world > 1:
            raise ValueError("--compile works on one GPU only")
        compile_model(model)  # the EMA copy stays uncompiled
    wrapped = model
    if world > 1:
        device_ids = [device.index] if device.type == "cuda" else None
        wrapped = DistributedDataParallel(model, device_ids=device_ids)
    tests = BackgroundTests(args, history) if rank == 0 and not args.smoke_test else None
    try:
        if tests:
            # Collect a finished or interrupted test, even if training is already done.
            tests.poll()
            write_reports(args.output, history, args.split)
        end = args.stop_epoch or args.epochs
        for epoch in range(len(history), 1 if args.smoke_test else end):
            sampler.set_epoch(epoch)
            seed_process(args.seed + world * epoch + rank)
            evaluate_now = (epoch + 1) % args.eval_every == 0 or epoch + 1 == end
            if pending is None:
                evaluation_id = None
                if rank == 0:
                    print(f"Training epoch {epoch+1}/{args.epochs}", flush=True)
                begin = time.monotonic()
                metrics = train_epoch(wrapped, model, ema, batches, device, optimizer, args, epoch, rank, tests)
                metrics.update(epoch=epoch + 1, train_seconds=round(time.monotonic() - begin, 2))
                if args.smoke_test:
                    if rank == 0:
                        print("Smoke test passed", json.dumps(metrics), flush=True)
                    return
                if rank == 0 and evaluate_now and val is not None:
                    save_atomic(last, checkpoint(epoch + 1, metrics))
            else:
                metrics, pending = pending, None

            improved = False
            metrics["seconds"] = metrics["train_seconds"]
            if evaluate_now:
                if val is not None:
                    # Validation accuracy decides which checkpoint becomes best.pt.
                    begin = time.monotonic()
                    if rank == 0:
                        calibrate_batchnorm(ema, train, args, device)
                    holdout = evaluate(ema, val, args, device, rank, world, 1)
                    metrics.update(val_top1=holdout["video_top1"], val_loss=holdout["loss"])
                    metrics["seconds"] += round(time.monotonic() - begin, 2)
                    improved = metrics["val_top1"] > max(
                        (m["val_top1"] for m in history if "val_top1" in m), default=-1
                    )
                if tests:
                    tests.stage(metrics, ema, config, train.classes, evaluation_id)
            history.append(metrics)
            if rank == 0:
                completed = checkpoint(epoch + 1, None)
                if improved:
                    save_atomic(args.output / "best.pt", completed)
                save_atomic(last, completed)
                write_reports(args.output, history, args.split)
                print(json.dumps(metrics), flush=True)
                tests.poll()
            if world > 1:
                dist.barrier()

        if tests:
            tests.finish()
            save_atomic(last, checkpoint(len(history), None))
    finally:
        if tests:
            tests.close()


class Tee:
    """Write to the console and to a log file."""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def main():
    args = parse_args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if not cv2.videoio_registry.hasBackend(cv2.CAP_FFMPEG):
        raise SystemExit("OpenCV needs FFmpeg support to read the UCF-101 videos")
    if args.device == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("Training uses BF16, which this GPU does not support")
    else:
        device = torch.device("cpu")
    if args.test_snapshot is not None:
        test_snapshot(args, device)
        return
    if rank == 0 and not (args.eval_only or args.smoke_test):
        args.output.mkdir(parents=True, exist_ok=True)
        log = (args.output / "train.log").open("a", buffering=1)
        sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        run(args, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
