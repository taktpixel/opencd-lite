"""MultiDiffNet: multi-level difference fusion with U-Net attention.

Reference:
    T. Tamaki and T. Nagao, "Deep Learning Classification Model for Print
    Inspection Using Multi Difference Fusion Layer Utilizing Attention
    Architecture," Journal of Printing Science and Technology, vol. 59,
    no. 6, pp. 308-315, 2022. https://doi.org/10.11413/nig.59.308

MultiDiffNet is a purely convolutional siamese network proposed for
print inspection, where the differences of interest between the master
image and the inspected image are small and thin. Shared-weight
convolution blocks extract features at several resolutions; a
*difference fusion layer* combines the two feature sets at every
resolution; a U-Net shaped attention section predicts one spatial
attention map per resolution, which gates the fused features before
they are merged. This lets the network extract features regardless of
the spatial extent of a difference, and the attention maps show which
regions the decision is based on.

Unlike the other models in this package, MultiDiffNet is **not** part of
upstream Open-CD. It is ported from the authors' Keras implementation
(developed at Taktpixel Co., Ltd., where the model was called
``ChangeDCNetV3``), which is an image-level *classifier* (global pooling
+ dense layer on top of the fused features), as in the paper. This port
keeps the feature extraction section, the difference fusion layers, the
attention section, the attention gating and the multi-scale merge, and
rearranges the classification section for dense prediction:

* the three pooled convolution blocks and the global-pooling classifier
  are replaced by the same blocks *without* pooling, so the trunk stays
  at 1/4 resolution;
* a light refinement stage upsamples the trunk output and combines it
  with the gated full-resolution difference features, so the final
  logits are predicted at the input resolution;
* the attention maps are returned as (pre-sigmoid) logits next to the
  final prediction, so they can be deeply supervised like the auxiliary
  outputs of IFN.

There are consequently no published checkpoints, and weights of the
Keras classifier cannot be loaded. The accuracy reported in the paper
refers to the classification model, not to this dense-prediction
variant.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .registry import register_model

#: Keras ``BatchNormalization`` defaults (``epsilon=1e-3``,
#: ``momentum=0.99``) expressed in PyTorch terms.
_BN_EPS = 1e-3
_BN_MOMENTUM = 0.01
#: The encoder halves the resolution four times.
_SIZE_DIVISOR = 16


def make_norm(channels: int) -> nn.BatchNorm2d:
    """Create the normalization layer used throughout MultiDiffNet."""
    return nn.BatchNorm2d(channels, eps=_BN_EPS, momentum=_BN_MOMENTUM)


class SqueezeExcite(nn.Module):
    """Squeeze-and-excitation channel gate (bias-free, as in the original)."""

    def __init__(self, channels: int, ratio: int = 16) -> None:
        super().__init__()
        hidden = max(4, channels // ratio)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1, bias=False)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        scale = x.mean(dim=(2, 3), keepdim=True)
        scale = torch.sigmoid(self.fc2(F.relu(self.fc1(scale))))
        return x * scale


class ConvBlock(nn.Module):
    """Conv3x3 -> ReLU -> (MaxPool 2x2) -> BatchNorm -> (SqueezeExcite).

    The layer order (normalization *after* activation and pooling) follows
    the original implementation.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        kernel_size: Convolution kernel size.
        pool: Halve the resolution with a 2x2 max pooling.
        squeeze: Append a squeeze-and-excitation gate.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        pool: bool = True,
        squeeze: bool = False,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.pool: nn.Module = nn.MaxPool2d(2) if pool else nn.Identity()
        self.bn = make_norm(out_channels)
        self.se: nn.Module = SqueezeExcite(out_channels) if squeeze else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.se(self.bn(self.pool(F.relu(self.conv(x)))))


class SiameseEncoder(nn.Module):
    """Shared-weight encoder applied to each temporal image.

    Four pooled convolution blocks build a pyramid at 1/2 ... 1/16
    resolution; each level is projected to ``middle_channels`` with a
    1x1 convolution. The raw input is passed through as the finest
    (full-resolution) level.

    Args:
        in_channels: Number of image channels.
        channels: Width of the four convolution blocks.
        middle_channels: Width of the projected pyramid levels.
    """

    def __init__(
        self,
        in_channels: int = 3,
        channels: Sequence[int] = (32, 64, 128, 256),
        middle_channels: int = 32,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList()
        self.projections = nn.ModuleList()
        previous = in_channels
        for width in channels:
            self.blocks.append(ConvBlock(previous, width))
            self.projections.append(nn.Conv2d(width, middle_channels, kernel_size=1))
            previous = width

    def forward(self, x: Tensor) -> list[Tensor]:
        outs = [x]
        for block, projection in zip(self.blocks, self.projections, strict=True):
            x = block(x)
            outs.append(F.relu(projection(x)))
        return outs


def fuse_subtract(feat_a: Tensor, feat_b: Tensor) -> Tensor:
    """Fuse bi-temporal features as ``[a, a - b, b - a, b]`` (4x channels).

    Both signed differences are kept (rather than an absolute difference)
    so that the direction of a change stays available downstream.
    """
    return torch.cat([feat_a, feat_a - feat_b, feat_b - feat_a, feat_b], dim=1)


class AttentionUNet(nn.Module):
    """U-Net producing one spatial attention map per pyramid level.

    The encoder path injects the fused features of each level; the
    decoder path mirrors it with transposed convolutions. Level 1 is the
    full resolution, level 5 is 1/16.

    Args:
        in_channels: Channels of the five fused inputs, fine to coarse.
        depth: Base width; level ``i`` uses ``depth * 2**(i - 1)``.

    Forward returns:
        Five single-channel attention **logits** (apply a sigmoid to get
        the attention maps), fine to coarse.
    """

    def __init__(self, in_channels: Sequence[int], depth: int = 32) -> None:
        super().__init__()
        if len(in_channels) != 5:
            raise ValueError("AttentionUNet expects exactly 5 input levels")
        widths = [depth * 2**i for i in range(5)]

        # Encoder: conv{i} consumes [fused level i, pooled conv{i-1}].
        self.conv1 = nn.Conv2d(in_channels[0], widths[0], 3, padding=1)
        self.bn1 = make_norm(widths[0])
        self.conv2 = nn.Conv2d(in_channels[1] + widths[0], widths[1], 3, padding=1)
        self.bn2 = make_norm(widths[1])
        self.conv3 = nn.Conv2d(in_channels[2] + widths[1], widths[2], 3, padding=1)
        self.bn3 = make_norm(widths[2])
        self.conv4 = nn.Conv2d(in_channels[3] + widths[2], widths[3], 3, padding=1)
        self.bn4 = make_norm(widths[3])
        # The bottleneck has no normalization in the original.
        self.conv5 = nn.Conv2d(in_channels[4] + widths[3], widths[4], 3, padding=1)
        self.pool = nn.MaxPool2d(2)

        # Decoder: up{i} doubles the resolution, conv{i} merges the skip.
        self.up6 = nn.ConvTranspose2d(widths[4], widths[3], 2, stride=2)
        self.conv6 = nn.Conv2d(widths[3] * 2, widths[3], 3, padding=1)
        self.bn6 = make_norm(widths[3])
        self.up7 = nn.ConvTranspose2d(widths[3], widths[2], 2, stride=2)
        self.conv7 = nn.Conv2d(widths[2] * 2, widths[2], 3, padding=1)
        self.bn7 = make_norm(widths[2])
        self.up8 = nn.ConvTranspose2d(widths[2], widths[1], 2, stride=2)
        self.conv8 = nn.Conv2d(widths[1] * 2, widths[1], 3, padding=1)
        self.bn8 = make_norm(widths[1])
        self.up9 = nn.ConvTranspose2d(widths[1], widths[0], 2, stride=2)
        self.conv9 = nn.Conv2d(widths[0] * 2, widths[0], 3, padding=1)
        self.bn9 = make_norm(widths[0])

        self.attention1 = nn.Conv2d(widths[0], 1, kernel_size=1)
        self.attention2 = nn.Conv2d(widths[1], 1, kernel_size=1)
        self.attention3 = nn.Conv2d(widths[2], 1, kernel_size=1)
        self.attention4 = nn.Conv2d(widths[3], 1, kernel_size=1)
        self.attention5 = nn.Conv2d(widths[4], 1, kernel_size=1)

    def forward(self, inputs: Sequence[Tensor]) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        in1, in2, in3, in4, in5 = inputs

        conv1 = self.bn1(F.relu(self.conv1(in1)))
        conv2 = self.bn2(F.relu(self.conv2(torch.cat([in2, self.pool(conv1)], dim=1))))
        conv3 = self.bn3(F.relu(self.conv3(torch.cat([in3, self.pool(conv2)], dim=1))))
        conv4 = self.bn4(F.relu(self.conv4(torch.cat([in4, self.pool(conv3)], dim=1))))
        conv5 = F.relu(self.conv5(torch.cat([in5, self.pool(conv4)], dim=1)))

        conv6 = self.bn6(F.relu(self.conv6(torch.cat([self.up6(conv5), conv4], dim=1))))
        conv7 = self.bn7(F.relu(self.conv7(torch.cat([self.up7(conv6), conv3], dim=1))))
        conv8 = self.bn8(F.relu(self.conv8(torch.cat([self.up8(conv7), conv2], dim=1))))
        conv9 = self.bn9(F.relu(self.conv9(torch.cat([self.up9(conv8), conv1], dim=1))))

        return (
            self.attention1(conv9),
            self.attention2(conv8),
            self.attention3(conv7),
            self.attention4(conv6),
            self.attention5(conv5),
        )


def _gate(feature: Tensor, attention_logits: Tensor) -> Tensor:
    """Residual attention gating: ``[f + f * a, a]`` with ``a = sigmoid``."""
    attention = torch.sigmoid(attention_logits)
    return torch.cat([feature + feature * attention, attention], dim=1)


@register_model("MultiDiffNet")
class MultiDiffNet(nn.Module):
    """Attention-gated convolutional change detection network.

    See the module docstring for how this dense-prediction port relates
    to the original classification model.

    Args:
        in_channels: Number of channels of each temporal image.
        encoder_channels: Widths of the four siamese encoder blocks.
        middle_channels: Width of the projected encoder pyramid levels.
        attention_channels: Base width of the attention U-Net.
        branch_channels: Width each gated level is reduced to before the
            multi-scale merge at 1/4 resolution.
        trunk_channels: Width of the convolution blocks after the merge.
        num_trunk_blocks: Number of those blocks.
        refine_channels: Width of the full-resolution refinement block.
        out_channels: Number of output channels of the final prediction
            (1 for a sigmoid change map).

    Forward inputs:
        t1, t2: Bi-temporal image tensors of shape ``(B, C, H, W)``,
            preprocessed as described in :mod:`opencd_lite.transforms`.
            ``H`` and ``W`` must be divisible by 16.

    Forward returns:
        Tuple ``(att5, att4, att3, att2, att1, out)``. ``att5`` ...
        ``att1`` are the single-channel attention logits at scales 1/16,
        1/8, 1/4, 1/2 and 1/1 (deep supervision outputs); ``out`` (last
        element) is the primary full-resolution prediction.
    """

    def __init__(
        self,
        in_channels: int = 3,
        encoder_channels: Sequence[int] = (32, 64, 128, 256),
        middle_channels: int = 32,
        attention_channels: int = 32,
        branch_channels: int = 64,
        trunk_channels: int = 256,
        num_trunk_blocks: int = 3,
        refine_channels: int = 32,
        out_channels: int = 1,
    ) -> None:
        super().__init__()
        if len(encoder_channels) != 4:
            raise ValueError("MultiDiffNet expects exactly 4 encoder stages")
        if num_trunk_blocks < 1:
            raise ValueError("num_trunk_blocks must be at least 1")

        self.encoder = SiameseEncoder(in_channels, encoder_channels, middle_channels)
        # Fused channels per level: the raw images at full resolution,
        # the projected pyramid levels below.
        fused = [in_channels * 4] + [middle_channels * 4] * 4
        self.attention = AttentionUNet(fused, depth=attention_channels)

        # Each gated level ([feature, attention map]) is brought to
        # branch_channels at 1/4 resolution: levels 1-2 by pooled blocks,
        # level 3 as is, levels 4-5 by bilinear upsampling.
        half = max(branch_channels // 2, 1)
        self.branch1 = nn.Sequential(
            ConvBlock(fused[0] + 1, half, squeeze=True),
            ConvBlock(half, branch_channels, squeeze=True),
        )
        self.branch2 = ConvBlock(fused[1] + 1, branch_channels, squeeze=True)
        self.branch3 = nn.Conv2d(fused[2] + 1, branch_channels, kernel_size=1)
        self.branch4 = nn.Conv2d(fused[3] + 1, branch_channels, kernel_size=1)
        self.branch5 = nn.Conv2d(fused[4] + 1, branch_channels, kernel_size=1)
        self.fusion_se = SqueezeExcite(branch_channels * 5)

        # The original pools after each of these blocks and ends in a
        # global-pooling classifier; for dense prediction the resolution
        # is kept instead.
        trunk: list[nn.Module] = []
        previous = branch_channels * 5
        for _ in range(num_trunk_blocks):
            trunk.append(ConvBlock(previous, trunk_channels, pool=False, squeeze=True))
            previous = trunk_channels
        self.trunk = nn.Sequential(*trunk)

        # Full-resolution refinement: the upsampled trunk output is
        # combined with the gated full-resolution difference features.
        self.reduce = nn.Conv2d(trunk_channels, branch_channels, kernel_size=1)
        self.refine = ConvBlock(
            branch_channels + fused[0] + 1, refine_channels, pool=False, squeeze=True
        )
        self.classifier = nn.Conv2d(refine_channels, out_channels, kernel_size=1)

        self._init_weights()

    def _init_weights(self) -> None:
        """Reproduce the Keras initializers of the original implementation."""
        for module in self.modules():
            if isinstance(module, SqueezeExcite):
                nn.init.kaiming_normal_(module.fc1.weight)
                nn.init.kaiming_normal_(module.fc2.weight)
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)) and module.bias is not None:
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self, t1: Tensor, t2: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        # Four 2x poolings are mirrored by 2x upsamplings; other sizes
        # would only fail later with an opaque concatenation error. The
        # check is skipped while tracing (ONNX export), where it would be
        # baked in as a constant anyway.
        if not torch.jit.is_tracing():
            height, width = t1.shape[-2:]
            if height % _SIZE_DIVISOR or width % _SIZE_DIVISOR:
                raise ValueError(
                    f"MultiDiffNet needs an input height and width divisible by "
                    f"{_SIZE_DIVISOR}, got {height}x{width}. Pad or crop the images "
                    f"(ChangeDetector.predict pads automatically)."
                )
        feats1 = self.encoder(t1)
        feats2 = self.encoder(t2)
        fused = [fuse_subtract(a, b) for a, b in zip(feats1, feats2, strict=True)]

        att1, att2, att3, att4, att5 = self.attention(fused)

        gated1 = _gate(fused[0], att1)
        dist1 = self.branch1(gated1)
        dist2 = self.branch2(_gate(fused[1], att2))
        dist3 = F.relu(self.branch3(_gate(fused[2], att3)))
        dist4 = F.relu(self.branch4(_gate(fused[3], att4)))
        dist5 = F.relu(self.branch5(_gate(fused[4], att5)))
        dist4 = F.interpolate(dist4, scale_factor=2, mode="bilinear", align_corners=False)
        dist5 = F.interpolate(dist5, scale_factor=4, mode="bilinear", align_corners=False)

        x = self.fusion_se(torch.cat([dist1, dist2, dist3, dist4, dist5], dim=1))
        x = self.trunk(x)

        x = F.relu(self.reduce(x))
        x = F.interpolate(x, scale_factor=4, mode="bilinear", align_corners=False)
        out = self.classifier(self.refine(torch.cat([x, gated1], dim=1)))

        return (att5, att4, att3, att2, att1, out)
