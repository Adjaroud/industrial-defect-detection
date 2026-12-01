"""Train the controlled ResNet18 U-Net comparison on the frozen split."""

import argparse
from hashlib import file_digest
from pathlib import Path
from time import perf_counter
from urllib.parse import urlparse

import torch
import torchvision

from defectvision.augmentation import add_photometric_arguments, photometric_from_args
from defectvision.data import create_dataloaders
from defectvision.integrity import FROZEN_MANIFEST_SHA256
from defectvision.losses import LOSS_NAMES
from defectvision.models.resnet_unet import IMAGENET_MEAN, IMAGENET_STD, IMAGENET_WEIGHTS, ResNetUNet
from defectvision.reproducibility import seed_everything
from defectvision.training import model_sha256, prepare_training, write_json
from scripts.train_unet import fit, micro_overfit


def imagenet_provenance(encoder):
    """Check every encoder tensor supplied by the verified TorchVision weights."""
    source = IMAGENET_WEIGHTS.get_state_dict(progress=False, check_hash=True)
    expected = {name: value for name, value in source.items() if not name.startswith('fc.')}
    actual = encoder.state_dict()
    if not all(torch.equal(actual[name], value) for name, value in expected.items()):
        raise ValueError('Encoder state does not match the ImageNet source tensors')
    filename = Path(urlparse(IMAGENET_WEIGHTS.url).path).name
    cache_file = Path(torch.hub.get_dir()) / 'checkpoints' / filename
    with cache_file.open('rb') as stream:
        digest = file_digest(stream, 'sha256').hexdigest()
    if not digest.startswith(filename.removesuffix('.pth').rsplit('-', 1)[-1]):
        raise ValueError('The cached ImageNet file has an unexpected SHA-256')
    return dict(weights=IMAGENET_WEIGHTS.name, source_url=IMAGENET_WEIGHTS.url,
                file_sha256=digest, encoder_tensors_verified=len(expected))


def initialization_metadata(model, use_imagenet):
    return dict(encoder_sha256=model_sha256(model.encoder), decoder_sha256=model_sha256(model.decoder),
                imagenet=imagenet_provenance(model.encoder) if use_imagenet else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('micro', 'train'))
    parser.add_argument('--variant', choices=('e4a', 'e4b'), required=True)
    parser.add_argument('--root', type=Path, default=Path('data/raw/KolektorSDD2'))
    parser.add_argument('--manifest', type=Path, default=Path('artifacts/data/split_manifest.csv'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42, help='Initialization and data-loader seed (split stays frozen)')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--amp-dtype', choices=('float16', 'bfloat16'), default='bfloat16')
    parser.add_argument('--resume', type=Path)
    add_photometric_arguments(parser)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error('--seed must be in [0, 2**32)')
    epochs = args.epochs if args.epochs is not None else (50 if args.phase == 'micro' else 15)
    if min(epochs, args.batch_size) < 1 or (args.phase == 'micro' and args.resume):
        parser.error('Epochs and batch size must be positive. Resume is available for train only.')
    if args.photometric_augmentation and (args.phase != 'train' or args.variant != 'e4b'):
        parser.error('E5b uses photometric augmentation with the ImageNet encoder')
    try:
        augmentation = photometric_from_args(args)
    except ValueError as error:
        parser.error(str(error))
    if args.output.exists():
        parser.error(f'Run directory already exists: {args.output}')
    device = torch.device(args.device)
    amp = device.type == 'cuda'
    if amp and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    if amp and args.amp_dtype == 'bfloat16' and not torch.cuda.is_bf16_supported():
        parser.error('CUDA BF16 is unavailable on this setup')

    experiment = 'E4a' if args.variant == 'e4a' else 'E4b'
    pretrained = experiment == 'E4b'
    if augmentation is not None:
        experiment = 'E5b'
    print(f'{experiment}: verifying the frozen manifest and official train pairs.', flush=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    seed_everything(args.seed)
    started = perf_counter()
    train, validation = create_dataloaders(args.root, args.manifest, batch_size=args.batch_size, num_workers=0, seed=args.seed,
                                           train_native_transform=augmentation)
    integrity_seconds = perf_counter() - started
    model = ResNetUNet(encoder_weights=IMAGENET_WEIGHTS if pretrained and not args.resume else None,
                       amp_dtype=getattr(torch, args.amp_dtype))
    if args.resume:
        previous = torch.load(args.resume, map_location='cpu', weights_only=True)
        initialization = previous['config']['initialization']
        del previous
    else:
        initialization = initialization_metadata(model, pretrained)
    model, optimizer, scaler, criterion = prepare_training(model, device, amp)

    config = dict(experiment=experiment, phase=args.phase, epochs=epochs, amp=amp, initialization=initialization,
                  resumed_from=str(args.resume) if args.resume else None, root=str(args.root), manifest=str(args.manifest),
                  integrity_seconds=integrity_seconds, trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  encoder_parameters=sum(p.numel() for p in model.encoder.parameters() if p.requires_grad),
                  decoder_parameters=sum(p.numel() for p in model.decoder.parameters() if p.requires_grad),
                  environment=dict(torch=str(torch.__version__), torchvision=str(torchvision.__version__), cuda=torch.version.cuda,
                                   gpu=torch.cuda.get_device_name(device) if amp else None),
                  training=dict(architecture='resnet18_unet', encoder_initialization=IMAGENET_WEIGHTS.name if pretrained else 'random',
                                seed=args.seed, batch_size=args.batch_size, device=args.device, amp=amp, amp_dtype=args.amp_dtype if amp else None,
                                num_workers=0, augmentations=augmentation.config() if augmentation else False,
                                optimizer='AdamW', loss=LOSS_NAMES['bce'], lr=1e-3, weight_decay=1e-4,
                                cpu_threads=2, memory_format='channels_last', cudnn_deterministic=True, cudnn_benchmark=False,
                                batch_norm='train_running_stats_and_affine; eval_running_stats',
                                normalization=dict(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD), padding_rgb=[0., 0., 0.]),
                                manifest_sha256=FROZEN_MANIFEST_SHA256))
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'config.json', config)
    if args.phase == 'micro':
        micro_overfit(args.output, train.dataset, model, optimizer, scaler, criterion, device, config)
        return

    loaders = {'train': train, 'validation': validation}
    history, best_epoch, best_ap = fit(args.output, loaders, model, optimizer, scaler, criterion, device, config,
                                     resume=args.resume)
    from scripts.unet_reporting import evaluate_best

    evaluate_best(args.output, model, validation, criterion, device, amp, history, best_epoch, best_ap,
                  experiment=experiment, loss_name=LOSS_NAMES['bce'])


if __name__ == '__main__':
    main()
