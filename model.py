"""VNN: a two-stream Volterra neural network for action recognition (11,510,027 parameters).

RGB (3 channels) and optical flow (2 channels) clips of 16 x 112 x 112 each pass through their own
stream: four Volterra layers, then two residual Volterra layers (Q = 2). The 192 joined channels pass
through two residual Volterra layers that both streams share, one 1x3x3 and one 3x1x1 (Q = 1), and a
1x1x1 Volterra fusion layer. A Volterra classifier head (classifierhead.py) gives the class scores.

For training, each stream also has a small classifier of its own, under `aux`. These add a loss per
stream and report each stream's accuracy. They are not part of the model's 11.5M parameters, and
VNN(stream_losses=False) leaves them out.
"""
import torch
from torch import nn

from classifierhead import ClassifierHead
from volterra import PointFusion, Stream, VolterraBlock

NAME = "VNN"  # stored in checkpoints
PARAMETERS = 11_510_027  # without the stream classifiers


class StreamClassifier(nn.Module):
    """Linear classifier on one stream's average-pooled features, used only in training."""

    def __init__(self, channels):
        super().__init__()
        self.dropout = nn.Dropout(0.5)
        self.classifier = nn.Linear(channels, 101)
        nn.init.zeros_(self.classifier.weight)  # start at chance level
        nn.init.zeros_(self.classifier.bias)

    def forward(self, features):
        return self.classifier(self.dropout(features.mean(dim=(2, 3, 4))))


class VNN(nn.Module):
    width = 96  # channels per stream

    def __init__(self, stream_losses=True):
        super().__init__()
        self.rgb = Stream(3)
        self.flow = Stream(2)
        self.rgb_depth = nn.Sequential(VolterraBlock(self.width, 2), VolterraBlock(self.width, 2))
        self.flow_depth = nn.Sequential(VolterraBlock(self.width, 2), VolterraBlock(self.width, 2))
        self.fusion = PointFusion(2 * self.width, 256)
        self.head = ClassifierHead()
        self.stream_losses = stream_losses
        if stream_losses:
            self.aux = nn.ModuleDict({"rgb": StreamClassifier(self.width), "flow": StreamClassifier(self.width)})
        self.shared = nn.Sequential(VolterraBlock(2 * self.width, 1, (1, 3, 3)),
                                    VolterraBlock(2 * self.width, 1, (3, 1, 1)))

    def forward(self, rgb, flow, streams=False):
        """Logits (B, 101). In training, or with streams=True, the fused, RGB-only and flow-only logits stacked."""
        rgb_features, flow_features = self.rgb_depth(self.rgb(rgb)), self.flow_depth(self.flow(flow))
        logits = self.head(self.fusion(self.shared(torch.cat((rgb_features, flow_features), dim=1))))
        if not self.stream_losses or not (self.training or streams):
            return logits
        return torch.stack((logits, self.aux["rgb"](rgb_features), self.aux["flow"](flow_features)))


def deployed_state(state):
    """A state dict without the stream classifiers, which loads into VNN(stream_losses=False)."""
    return {name: value for name, value in state.items() if not name.startswith("aux.")}
