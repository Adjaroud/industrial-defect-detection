import pytest
import torch
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

from defectvision.losses import masked_bce
from defectvision.models.resnet_unet import IMAGENET_MEAN, IMAGENET_STD, IMAGENET_WEIGHTS, ResNetUNet
from defectvision.reproducibility import seed_everything
from defectvision.training import load_checkpoint, model_sha256, prepare_training, run_epoch, save_checkpoint


@pytest.fixture(scope='module', autouse=True)
def limit_cpu_threads():
    original = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(original)


def test_transfer_shapes_parameter_counts_and_black_padding_normalization():
    model = ResNetUNet().eval()
    shapes = []

    def record_decoder(_module, args):
        bottleneck, skips = args
        shapes.extend(tensor.shape for tensor in (bottleneck, *skips))

    model.decoder.register_forward_pre_hook(record_decoder)
    with torch.inference_mode():
        logits = model(torch.zeros(2, 3, 672, 256))
    assert logits.shape == (2, 1, 672, 256)
    assert shapes == [(2, 512, 21, 8), (2, 256, 42, 16), (2, 128, 84, 32),
                      (2, 64, 168, 64), (2, 64, 336, 128), (2, 3, 672, 256)]
    count = lambda block: sum(p.numel() for p in block.parameters() if p.requires_grad)
    assert (count(model.encoder), count(model.decoder), count(model)) == (11_176_512, 3_065_201, 14_241_713)
    torch.testing.assert_close(model.normalize(torch.zeros(1, 3, 1, 1)).flatten(),
                               -torch.tensor(IMAGENET_MEAN) / torch.tensor(IMAGENET_STD))


def test_pretrained_initialization_only_changes_encoder_tensors(monkeypatch):
    official = resnet18(weights=None).state_dict()
    official['conv1.weight'].fill_(.125)
    official['bn1.running_mean'].fill_(.25)

    def fake_source(weights, *, progress, check_hash):
        assert weights is IMAGENET_WEIGHTS and not progress and check_hash
        return official

    monkeypatch.setattr(ResNet18_Weights, 'get_state_dict', fake_source)
    seed_everything(42)
    random_model = ResNetUNet()
    random_state = torch.get_rng_state()
    seed_everything(42)
    pretrained = ResNetUNet(encoder_weights=IMAGENET_WEIGHTS)
    assert torch.equal(random_state, torch.get_rng_state())
    assert model_sha256(random_model.decoder) == model_sha256(pretrained.decoder)
    assert model_sha256(random_model.encoder) != model_sha256(pretrained.encoder)
    for name, tensor in pretrained.encoder.state_dict().items():
        assert torch.equal(tensor, official[name])
    assert all(parameter.requires_grad for parameter in pretrained.parameters())


def test_transfer_backward_with_mask_and_train_only_batchnorm_updates():
    model = ResNetUNet().train()
    image = torch.rand(2, 3, 64, 64)
    mask = torch.zeros(2, 1, 64, 64)
    mask[0, :, 12:20, 10:18] = 1
    valid = torch.ones_like(mask, dtype=torch.bool)
    valid[..., -3:] = False
    loss = masked_bce()(model(image), mask, valid)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert torch.count_nonzero(model.encoder.conv1.weight.grad) > 0
    assert model.encoder.bn1.num_batches_tracked.item() == 1
    before = model.encoder.bn1.running_mean.clone()
    with torch.inference_mode():
        model.eval()(torch.zeros_like(image))
    assert model.encoder.bn1.num_batches_tracked.item() == 1
    torch.testing.assert_close(model.encoder.bn1.running_mean, before, rtol=0, atol=0)


def test_transfer_checkpoint_replays_optimizer_batchnorm_and_batch_order(tmp_path):
    seed_everything(42)
    dataset = []
    for i in range(4):
        mask = torch.zeros(1, 32, 32)
        mask[:, 8:18, 8:18] = i % 2
        dataset.append(dict(image=torch.rand(3, 32, 32), mask=mask, valid_mask=torch.ones_like(mask),
                            positive=i % 2, image_id=str(i)))
    loader = DataLoader(dataset, batch_size=2, shuffle=True, generator=torch.Generator().manual_seed(42))
    loaders = {'train': loader}
    device = torch.device('cpu')
    model, optimizer, scaler, criterion = prepare_training(ResNetUNet(), device, False)

    def train():
        return run_epoch(model, loader, criterion, device, False, optimizer=optimizer, scaler=scaler)

    train()
    checkpoint = tmp_path / 'last.pt'
    save_checkpoint(checkpoint, model=model, optimizer=optimizer, scaler=scaler, loaders=loaders, device=device,
                    config={'architecture': 'resnet18_unet'}, history=[{'epoch': 1}], best_epoch=1, best_ap=.5)
    expected = train()
    expected_weights = model_sha256(model)
    states = load_checkpoint(checkpoint, model=model, optimizer=optimizer, scaler=scaler, loaders=loaders, device=device)
    assert states['epoch'] == 1 and model.encoder.bn1.num_batches_tracked.item() == 2
    restored = train()
    assert restored['order_sha256'] == expected['order_sha256']
    assert restored['loss'] == expected['loss'] and model_sha256(model) == expected_weights
