"""Volterra layers.

A second-order Volterra layer adds a quadratic term to a convolution:

    y = BN(W * x) + BN(sum_q (A_q * x) (B_q * x))

where W, A_q and B_q are convolutions. The nonlinearity is learned from the data instead of
being a fixed activation. Before the product, each factor is scaled to unit RMS over its
channels. The RMS is one number per position, so it comes out of the sum over q:

    sum_q (a_q / rms(a)) (b_q / rms(b)) = (sum_q a_q b_q) / (rms(a) rms(b))

All the convolutions of a layer that share a kernel size run as one, and a custom autograd
function forms the products without storing intermediate copies.
"""
import torch
import torch.nn.functional as F
from torch import nn

EPS = 1e-6


def wide_dtype(tensor):
    """Accumulate in 32-bit when the tensor itself is BF16."""
    return torch.promote_types(tensor.dtype, torch.float32)


def mean_square(factor):
    norm = torch.linalg.vector_norm(factor, dim=1, keepdim=True, dtype=wide_dtype(factor))
    return norm.square_().div_(factor.shape[1]).add_(EPS)


class VolterraSplit(torch.autograd.Function):
    """Map joined channels [linear | a_1..a_Q | b_1..b_Q] to (linear, normalized sum_q a_q b_q)."""

    @staticmethod
    def forward(ctx, joined, channels):
        linear, factors = joined[:, :channels], joined[:, channels:]
        left, right = factors.chunk(2, dim=1)
        terms = left.shape[1] // channels
        total = left[:, :channels] * right[:, :channels]
        for q in range(1, terms):
            part = slice(q * channels, (q + 1) * channels)
            total.addcmul_(left[:, part], right[:, part])
        left_ms, right_ms = mean_square(left), mean_square(right)
        scale = left_ms.rsqrt() * right_ms.rsqrt()
        total.mul_(scale.to(total.dtype))
        ctx.channels, ctx.terms = channels, terms
        ctx.save_for_backward(joined, total, scale, left_ms, right_ms)
        return linear.clone(), total

    @staticmethod
    def backward(ctx, linear_grad, total_grad):
        joined, total, scale, left_ms, right_ms = ctx.saved_tensors
        channels, terms = ctx.channels, ctx.terms
        left, right = joined[:, channels:].chunk(2, dim=1)
        grad = torch.empty_like(joined)
        grad[:, :channels] = linear_grad
        left_grad, right_grad = grad[:, channels:].chunk(2, dim=1)
        scaled = total_grad * scale.to(total_grad.dtype)
        # The two RMS values add one coefficient per position to the gradient of each factor.
        inner = (total_grad * total).sum(dim=1, keepdim=True, dtype=wide_dtype(total)).div_(-left.shape[1])
        torch.mul(left, (inner / left_ms).to(left.dtype), out=left_grad)
        torch.mul(right, (inner / right_ms).to(right.dtype), out=right_grad)
        for q in range(terms):
            part = slice(q * channels, (q + 1) * channels)
            left_grad[:, part].addcmul_(scaled, right[:, part])
            right_grad[:, part].addcmul_(scaled, left[:, part])
        return grad, None


def plain_split(joined, channels):
    """The same as VolterraSplit in ordinary operations, which torch.compile fuses better."""
    left, right = joined[:, channels:].chunk(2, dim=1)
    total = sum(a * b for a, b in zip(left.split(channels, 1), right.split(channels, 1)))
    wide = wide_dtype(left)
    scale = [(z.to(wide).square().mean(1, keepdim=True) + EPS).rsqrt() for z in (left, right)]
    return joined[:, :channels], total * (scale[0] * scale[1]).to(total.dtype)


def joined_conv(x, layers):
    """Run convolutions with the same kernel as one, and return their joined output channels."""
    weight = torch.cat([layer.weight for layer in layers])
    bias = torch.cat([layer.bias for layer in layers])
    return F.conv3d(x, weight, bias, padding=layers[0].padding)


def volterra(x, linear, linear_norm, quad, quad_norm, split):
    first, second = split(joined_conv(x, (linear, quad)), linear.out_channels)
    return linear_norm(first) + quad_norm(second)


class Stream(nn.Module):
    """Four Volterra layers (Q = 4) that turn a 16 x 112 x 112 clip into 96 x 4 x 14 x 14 features.

    This is the stream of the original two-stream VNN, with time pooled only twice. The weight names
    follow that code: convN* is the linear part of layer N and conv2N its quadratic factors. The first
    layer joins three groups of 8 channels, two 3x3x3 and one 1x1x1.
    """

    def __init__(self, inputs):
        super().__init__()
        self.conv11_5 = nn.Conv3d(inputs, 8, 3, padding=1)
        self.conv11_3 = nn.Conv3d(inputs, 8, 3, padding=1)
        self.conv11_1 = nn.Conv3d(inputs, 8, 1)
        self.bn11 = nn.BatchNorm3d(24)
        self.conv21_5 = nn.Conv3d(inputs, 64, 3, padding=1)
        self.conv21_3 = nn.Conv3d(inputs, 64, 3, padding=1)
        self.conv21_1 = nn.Conv3d(inputs, 64, 1)
        self.pool1 = nn.MaxPool3d(2)
        self.bn21 = nn.BatchNorm3d(24)
        self.conv12 = nn.Conv3d(24, 32, 3, padding=1)
        self.bn12 = nn.BatchNorm3d(32)
        self.conv22 = nn.Conv3d(24, 256, 3, padding=1)
        self.pool2 = nn.MaxPool3d((1, 2, 2))
        self.bn22 = nn.BatchNorm3d(32)
        self.conv13 = nn.Conv3d(32, 64, 3, padding=1)
        self.bn13 = nn.BatchNorm3d(64)
        self.conv23 = nn.Conv3d(32, 512, 3, padding=1)
        self.bn23 = nn.BatchNorm3d(64)
        self.conv14 = nn.Conv3d(64, 96, 3, padding=1)
        self.bn14 = nn.BatchNorm3d(96)
        self.conv24 = nn.Conv3d(64, 768, 3, padding=1)
        self.pool4 = nn.MaxPool3d(2)
        self.bn24 = nn.BatchNorm3d(96)
        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(module.weight)
        self.compiled = False

    def forward(self, x):
        split = plain_split if self.compiled else VolterraSplit.apply
        wide = joined_conv(x, (self.conv11_5, self.conv21_5, self.conv11_3, self.conv21_3))
        n5, n3, n1 = (layer.out_channels for layer in (self.conv11_5, self.conv11_3, self.conv11_1))
        part5, part3 = wide.split((n5 + self.conv21_5.out_channels, n3 + self.conv21_3.out_channels), dim=1)
        point = joined_conv(x, (self.conv11_1, self.conv21_1))
        parts = [split(part, n) for part, n in ((part5, n5), (part3, n3), (point, n1))]
        x = self.pool1(self.bn11(torch.cat([p[0] for p in parts], 1)) + self.bn21(torch.cat([p[1] for p in parts], 1)))
        x = self.pool2(volterra(x, self.conv12, self.bn12, self.conv22, self.bn22, split))
        x = volterra(x, self.conv13, self.bn13, self.conv23, self.bn23, split)
        return self.pool4(volterra(x, self.conv14, self.bn14, self.conv24, self.bn24, split))


class VolterraBlock(nn.Module):
    """A residual Volterra layer with Q terms.

    Each Volterra layer doubles the polynomial degree, so the residual path and a small starting
    scale keep a deep stack close to a shallow one early in training.
    """

    def __init__(self, channels, terms, kernel=(3, 3, 3)):
        super().__init__()
        padding = tuple(size // 2 for size in kernel)
        self.conv1 = nn.Conv3d(channels, channels, kernel, padding=padding)
        self.bn1 = nn.BatchNorm3d(channels)
        self.conv2 = nn.Conv3d(channels, 2 * terms * channels, kernel, padding=padding)
        self.bn2 = nn.BatchNorm3d(channels)
        self.scale = nn.Parameter(torch.full((channels,), 0.1))  # a vector, so it gets no weight decay
        for layer in (self.conv1, self.conv2):
            nn.init.kaiming_normal_(layer.weight)
        self.compiled = False

    def forward(self, x):
        split = plain_split if self.compiled else VolterraSplit.apply
        branch = volterra(x, self.conv1, self.bn1, self.conv2, self.bn2, split)
        return x + self.scale.view(-1, 1, 1, 1) * branch


class PointFusion(nn.Module):
    """A 1x1x1 Volterra layer (Q = 1) on the joined streams, then 2x2 spatial pooling.

    Its products multiply RGB features with flow features at every position.
    """

    def __init__(self, channels, outputs):
        super().__init__()
        self.conv11 = nn.Conv3d(channels, outputs, 1)
        self.bn11 = nn.BatchNorm3d(outputs)
        self.conv21 = nn.Conv3d(channels, 2 * outputs, 1)
        self.bn21 = nn.BatchNorm3d(outputs)
        self.pool1 = nn.MaxPool3d((1, 2, 2))
        for layer in (self.conv11, self.conv21):
            nn.init.kaiming_normal_(layer.weight)
        self.compiled = False

    def forward(self, x):
        split = plain_split if self.compiled else VolterraSplit.apply
        return self.pool1(volterra(x, self.conv11, self.bn11, self.conv21, self.bn21, split))


def compile_model(model):
    """Compile for training. Needs a C compiler."""
    for module in model.modules():
        if hasattr(module, "compiled"):
            module.compiled = True
    model.compile()
