"""Volterra classifier head: from the fused features (B, 256, 4, 7, 7) to 101 class scores.

A 3x1x1 residual Volterra layer mixes the four time steps, and dropout follows in training. A 1x1x1
Volterra layer then gives class scores at every position of the clip, each a linear plus a quadratic
function of the features there, and the head averages them over the clip.
"""
from torch import nn

from volterra import PointFusion, VolterraBlock


class PointClassifier(PointFusion):
    """A 1x1x1 Volterra layer (Q = 1) from features to class scores at each position, averaged over the clip."""

    def __init__(self, channels, classes):
        super().__init__(channels, classes)
        self.pool1 = nn.Identity()  # scores at every position, not pooled first

    def forward(self, x):
        return super().forward(x).mean(dim=(2, 3, 4))


class ClassifierHead(nn.Module):
    """Classify fused features of shape (B, 256, 4, 7, 7) into 101 actions. 670,147 parameters."""

    def __init__(self, channels=256, classes=101):
        super().__init__()
        self.temporal = VolterraBlock(channels, 1, (3, 1, 1))
        self.dropout = nn.Dropout(0.5)
        self.classifier = PointClassifier(channels, classes)

    def forward(self, features):
        return self.classifier(self.dropout(self.temporal(features)))
