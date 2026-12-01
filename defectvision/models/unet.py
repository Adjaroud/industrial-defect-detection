"""A four-level U-Net for RGB inputs and binary segmentation logits."""

from math import gcd

import torch
from torch import nn


def _double_conv(in_channels, out_channels):
    groups = gcd(8, out_channels)
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(groups, out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(groups, out_channels),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, base_channels=16):
        super().__init__()
        if base_channels < 1:
            raise ValueError('base_channels must be positive')
        widths = [base_channels * 2**depth for depth in range(5)]
        self.encoder = nn.ModuleList(_double_conv(source, target)
                                     for source, target in zip([3, *widths[:3]], widths[:4]))
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = _double_conv(widths[3], widths[4])
        pairs = list(zip(reversed(widths[1:]), reversed(widths[:4])))
        self.upconvs = nn.ModuleList(nn.ConvTranspose2d(source, target, 2, stride=2) for source, target in pairs)
        self.decoder = nn.ModuleList(_double_conv(2 * target, target) for _, target in pairs)
        self.output = nn.Conv2d(base_channels, 1, 1)

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 3 or any(size < 16 or size % 16 for size in image.shape[-2:]):
            raise ValueError('Expected N×3×H×W with positive H and W divisible by 16')
        skips = []
        for encoder in self.encoder:
            skip = encoder(image)
            skips.append(skip)
            image = self.pool(skip)
        image = self.bottleneck(image)
        for upconv, decoder, skip in zip(self.upconvs, self.decoder, reversed(skips)):
            image = decoder(torch.cat((upconv(image), skip), dim=1))
        return self.output(image)
