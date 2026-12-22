# VNN: A two stream Volterra Neural Network for Action Recognition

Volterra neural networks (VNNs) replace the usual convolution followed by a fixed activation with
Volterra filters: each layer adds learned products of pairs of convolutions to its linear part, so the
nonlinearity itself is learned from the data. This repository trains a two-stream VNN for RGB and
optical flow on UCF-101 **from scratch**, without pretraining on ImageNet or Kinetics.

## Results

UCF-101, TV-L1 optical flow, one training run per split, weights after 200 epochs.

| Split | Test videos | Top-1, 5 clips | Top-1, 1 clip | RGB stream alone | Flow stream alone |
|---|---|---|---|---|---|
| 1 | 3,783 | 87.8 | 85.0 | 71.3 | 82.1 |
| 2 | 3,734 | 87.5 | 84.3 | 71.3 | 85.1 |
| 3 | 3,696 | 88.2 | 84.9 | 73.3 | 84.8 |
| Mean | | 87.8 | 84.7 | 72.0 | 84.0 |

These are the official results, and the training and testing commands below reproduce them. The
single-stream numbers come from a small classifier that each stream has during training only.

## Requirements

- Python 3.10 or newer, PyTorch 2.6 or newer
- A GPU with BF16 support (NVIDIA Ampere or newer). Training takes about 12 GB of GPU memory.
- OpenCV with FFmpeg support, plus the contrib modules for TV-L1 extraction

```bash
pip install -r requirements.txt
```

Training takes about 5.5 hours on one A100 with 14 loader processes (measured with Farneback flow).
Loading is CPU-heavy, so give the loader as many cores as you can (`--workers`).

## Data

Download UCF-101 and the action recognition splits from the
[official page](https://www.crcv.ucf.edu/data/UCF101.php), and unpack them like this:

```
data/UCF101/
    UCF-101/ApplyEyeMakeup/v_ApplyEyeMakeup_g01_c01.avi
    UCF-101/...
    ucfTrainTestlist/classInd.txt
    ucfTrainTestlist/trainlist01.txt
    ucfTrainTestlist/testlist01.txt
    ...
```

`--data-root` defaults to `data/UCF101`, or to `$UCF101_ROOT` if that is set.

## Optical flow

The model is trained and evaluated with TV-L1 flow, computed once and stored:

```bash
python extract_tvl1.py --data-root data/UCF101 --output data/ucf101_tvl1 --workers 32
```

This uses OpenCV's Dual TV-L1 with default settings, from each frame to the next at the videos' own
320 x 240 resolution. It runs on the CPU and takes roughly 0.5 to 0.8 seconds per frame pair per core,
so about 350 to 550 core-hours for the 2.5 million frame pairs of UCF-101. Each video becomes a zip of
16-bit flow values, and the whole dataset takes on the order of 100 GB. Run the same command again to
continue after an interruption. Each archive records the OpenCV version that made it.

Before training starts, the code checks that every video has complete flow, and compares the flow of 24
videos with Farneback flow of the same frames. Swapped x and y, reversed motion, or flow that is too large
or small by 2 times or more stops the run with an explanation. The log shows the comparison, for example
`agreement with Farneback: x 0.95, y 0.84, size ratio 0.95`, and the size ratio should be close to 1.

**Without stored flow.** If you can't run the extraction, leave out `--tvl1` and the loader
computes Farneback flow for each clip instead. This needs no preparation, but Farneback flow is less
accurate, so expect lower accuracy than the results above.

## Training

```bash
bash train.sh --data-root data/UCF101 --tvl1 data/ucf101_tvl1 --compile --workers 16
```

Leaving out `--tvl1` trains with Farneback flow instead, which may lower accuracy (see
[Optical flow](#optical-flow)). `--compile` needs a C compiler. See `python train.py --help`
for every option. The defaults are the settings behind the results above.

The run's folder, `runs/vnn_tvl1_split01` by default (or `--output`), gets:

- `train.log` and `metrics.jsonl`: training loss and accuracy per epoch. The training accuracy is
  weighted by the Mixup labels, so it stays below 100%.
- `eval.log` and `test.json`: every 20 epochs and after the last one, the EMA weights are tested in a
  background process while training continues. `--eval-workers` sets its loader processes.
- `last.pt`: the latest checkpoint. Running the same command again resumes from it.

**Splits.** UCF-101 has three official train and test splits, and results are often reported as their
average. `--split 1`, `--split 2` or `--split 3` selects one (1 by default). Each split trains in its own
folder, such as `runs/vnn_tvl1_split02`, and a run cannot be resumed or tested with another split.

To train on several GPUs of one machine, set
`GPUS`, for example `GPUS=4 bash train.sh ...` (without `--compile`). `--batch-size` is per GPU.

## Testing

```bash
python train.py --data-root data/UCF101 --tvl1 data/ucf101_tvl1 \
    --eval-only runs/vnn_tvl1_split01/last.pt
```

For a run on split 2 or 3, add the same `--split`.

This recalibrates BatchNorm as the training run does, then reports the accuracy with 5 clips per video
(`--eval-clips` changes this), with the middle clip alone, and for each stream alone. Add
`--export vnn.pt` to also save the tested weights to a small file, ready to share.

## Pretrained weights

| Optical flow | Split | Top-1, 5 clips | Download |
|---|---|---|---|
| TV-L1 | 1 | 87.8 | [vnn_tvl1_split01.pt](vnn_tvl1_split01.pt) |

The weights are in this repository. To test them:

```bash
python train.py --data-root data/UCF101 --tvl1 data/ucf101_tvl1 --eval-only vnn_tvl1_split01.pt
```

To use the weights in your own code:

```python
import torch
from model import VNN, deployed_state

state = torch.load("vnn_tvl1_split01.pt", map_location="cpu", weights_only=True)
model = VNN(stream_losses=False).eval()
model.load_state_dict(deployed_state(state["model"]))
logits = model(rgb, flow)  # rgb (B, 3, 16, 112, 112) and flow (B, 2, 16, 112, 112), prepared as in data.py
```

## Files

| File | Contents |
|---|---|
| `model.py` | The two-stream VNN |
| `volterra.py` | Volterra layers, with a custom backward pass that saves memory |
| `classifierhead.py` | The Volterra classifier head |
| `data.py` | UCF-101 clips, cropping, and Farneback flow when no stored flow is given |
| `background.py`, `randaugment.py` | Background mixing and RandAugment |
| `tvl1.py` | Reading and checking stored flow |
| `extract_tvl1.py` | TV-L1 extraction |
| `train.py`, `train.sh` | Training and testing |

## Citation

If you use this code, please cite:

```bibtex
@article{roheda2024volterra,
  title   = {Volterra Neural Networks ({VNNs})},
  author  = {Roheda, Siddharth and Krim, Hamid and Jiang, Bo},
  journal = {Journal of Machine Learning Research},
  volume  = {25},
  number  = {182},
  pages   = {1--29},
  year    = {2024},
  url     = {http://jmlr.org/papers/v25/21-1082.html}
}

@inproceedings{roheda2020conquering,
  title     = {Conquering the {CNN} Over-Parameterization Dilemma: A {Volterra} Filtering Approach for Action Recognition},
  author    = {Roheda, Siddharth and Krim, Hamid},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {34},
  number    = {07},
  pages     = {11948--11956},
  year      = {2020},
  doi       = {10.1609/aaai.v34i07.6870}
}
```

## License

MIT. See [LICENSE](LICENSE).
