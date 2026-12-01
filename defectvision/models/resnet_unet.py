"""U-Net with the feature stages of TorchVision ResNet18 and a project-native decoder."""

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from defectvision.models.unet import _double_conv

IMAGENET_WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        widths = (512, 256, 128, 64, 32, 16)
        skip_widths = (256, 128, 64, 64, 3)
        self.upconvs = nn.ModuleList(nn.ConvTranspose2d(source, target, 2, stride=2)
                                     for source, target in zip(widths, widths[1:]))
        self.blocks = nn.ModuleList(_double_conv(target + skip, target) for target, skip in zip(widths[1:], skip_widths))
        self.output = nn.Conv2d(widths[-1], 1, 1)

    def forward(self, features, skips):
        for up, block, skip in zip(self.upconvs, self.blocks, skips):
            features = block(torch.cat((up(features), skip), dim=1))
        return self.output(features)


class ResNetUNet(nn.Module):
    """Accept [0, 1] RGB with black padding and return one logit per input pixel."""

    def __init__(self, *, encoder_weights: ResNet18_Weights | None = None, amp_dtype=torch.float16):
        super().__init__()
        self.amp_dtype = amp_dtype
        # Initialize both branches identically before optionally replacing the encoder state.
        self.encoder = resnet18(weights=None)
        self.encoder.avgpool = nn.Identity()
        self.encoder.fc = nn.Identity()
        self.decoder = _Decoder()
        self.register_buffer('input_mean', torch.tensor(IMAGENET_MEAN).reshape(1, 3, 1, 1), persistent=False)
        self.register_buffer('input_std', torch.tensor(IMAGENET_STD).reshape(1, 3, 1, 1), persistent=False)
        if encoder_weights is not None:
            source = encoder_weights.get_state_dict(progress=False, check_hash=True)
            self.encoder.load_state_dict({key: value for key, value in source.items() if not key.startswith('fc.')})

    def normalize(self, image):
        return (image - self.input_mean) / self.input_std

    def encode(self, normalized):
        encoder = self.encoder
        stem = encoder.relu(encoder.bn1(encoder.conv1(normalized)))
        layer1 = encoder.layer1(encoder.maxpool(stem))
        layer2 = encoder.layer2(layer1)
        layer3 = encoder.layer3(layer2)
        bottleneck = encoder.layer4(layer3)
        return bottleneck, (layer3, layer2, layer1, stem, normalized)

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 3 or any(size < 32 or size % 32 for size in image.shape[-2:]):
            raise ValueError('Expected N×3×H×W with positive H and W divisible by 32')
        features, skips = self.encode(self.normalize(image))
        return self.decoder(features, skips)
