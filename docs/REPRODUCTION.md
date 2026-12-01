# Reproducing Industrial Defect Detection

Run the commands from the repository root. The import package remains `defectvision`, the name used during development. The sealed paths and artifacts remain the same.

## CPU

Python 3.12 is the reference version. On Linux, activate the environment with `source .venv/bin/activate`. On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1`.

```bash
python -m venv .venv
# Activate the virtual environment before installing.
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-unet.txt -r requirements-baseline.txt
python -m pip check
python -m pytest -q --basetemp=./.pytest_tmp
python -m scripts.verify_public_results
```

On macOS, use the matching Torch and TorchVision builds from the default index according to the official wheel instructions. The project requirements install NumPy, Pillow and pytest, plus Matplotlib, scikit-learn and OpenCV headless. Both experiment requirements include the shared audit dependencies. The CI job uses Python 3.12 and the CPU wheel pair on Ubuntu. The public CPU tests use synthetic samples and three tracked metadata files: `artifacts/audit/train_manifest.csv`, `artifacts/data/split_manifest.csv`, and `artifacts/data/split_summary.json`. The real-batch test is skipped when dataset images are absent. [PyTorch wheels](https://pytorch.org/get-started/previous-versions/) · [CPU workflow](../.github/workflows/cpu.yml)

## Windows CUDA

The original GPU experiments used Windows, an RTX 3050 Laptop GPU and the CUDA 12.8 wheel pair. Start with a driver that supports CUDA 12.8 and verify device visibility. The exact final evaluator also checks NumPy, OpenCV, TorchVision and the GPU name against the sealed environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-unet.txt -r requirements-baseline.txt numpy==2.5.5
nvidia-smi
python -c "import torch, torchvision, numpy, cv2; print(torch.__version__, torchvision.__version__, numpy.__version__, cv2.__version__); assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(0))"
```

The sealed versions are PyTorch `2.9.1+cu128`, TorchVision `0.24.1+cu128`, NumPy `2.5.5` and OpenCV `4.13.0`. FP16 is used by E1–E3 and E5a. BF16 is used by E4a, E4b and E5b. [Historical environment and preprocessing](../artifacts/final_evaluation/final_protocol.json)

## Download and reconstruct the development manifests

Obtain KolektorSDD2 from ViCoS Lab under its dataset terms. Extract the official layout under `data/raw/KolektorSDD2/`, with PNG images and `<stem>_GT.png` masks in the supplied `train/` and `test/` directories. The development commands read only `train/`. Rebuild into scratch locations, then verify the approved split checksum. [Dataset source and terms](https://www.vicos.si/resources/kolektorsdd2/)

```bash
python -m scripts.audit_dataset --root data/raw/KolektorSDD2 --output runs/reconstructed_audit
python -m scripts.prepare_kolektor --root data/raw/KolektorSDD2 --output runs/reconstructed_split
python -c "from hashlib import sha256; from pathlib import Path; print(sha256(Path('runs/reconstructed_split/split_manifest.csv').read_bytes()).hexdigest())"
python -m defectvision.integrity --root data/raw/KolektorSDD2
```

The reconstructed split should match SHA-256 `31d51c549418c57446ba01e5bc96cf5874f199a3df0369df46dbfaab1e86037e`. The protected working copy is `artifacts/data/split_manifest.csv`. The audit fingerprints the decoded RGB image and binary mask. The training pipeline verifies those fingerprints before starting a run.

## Reproduce development experiments

These are historical recipes for independent reproduction. Keep outputs under ignored `runs/` paths. E1 was first trained to epoch 5 and then resumed to epoch 15. E2 and E3 record their five-epoch milestones. Transfer-learning runs use the same split and batch order. E5 uses native photometric augmentation only during training.

```bash
python -m scripts.run_baseline --output runs/e0
python -m scripts.train_unet train --loss bce --seed 42 --epochs 5 --output runs/e1_initial
python -m scripts.train_unet train --loss bce --seed 42 --epochs 15 --resume runs/e1_initial/last.pt --output runs/e1
python -m scripts.train_unet train --loss bce_dice --seed 42 --epochs 15 --milestone 5 --output runs/e2
python -m scripts.train_unet train --loss focal --seed 42 --epochs 15 --milestone 5 --output runs/e3
python -m scripts.train_transfer train --variant e4a --seed 42 --epochs 15 --amp-dtype bfloat16 --output runs/e4a
python -m scripts.train_transfer train --variant e4b --seed 42 --epochs 15 --amp-dtype bfloat16 --output runs/e4b
python -m scripts.train_unet train --loss bce --seed 42 --epochs 15 --photometric-augmentation --output runs/e5a
python -m scripts.train_transfer train --variant e4b --seed 42 --epochs 15 --amp-dtype bfloat16 --photometric-augmentation --output runs/e5b
```

Repeat E1, E4a and E4b from fresh initializations for seeds 123 and 2026. For these additional E1 runs use a fresh 15-epoch command without `--resume`. Group them under `runs/seed_study/seed_123/{e1,e4a,e4b}` and the corresponding seed-2026 paths if running the seed analysis below. TorchVision retrieves `IMAGENET1K_V1` for E4b and E5b and the script checks its provenance. Set `TORCH_HOME` to an available weight cache when working offline. The `best.pt` file supplies the validation-selected weights. A resume starts from `last.pt` with the same configuration and uses the sibling `best.pt` if the best epoch precedes the saved epoch. [Experiments and benchmark](EXPERIMENTS.md) · [Augmentation](ROBUSTNESS_STUDY.md#photometric-training-augmentation)

## Auxiliary validation analyses

These are historical recipes for the validation studies. Scoring and diagnostics require the corresponding local assets. Use fresh output directories. For mixed-source comparisons, stage the expected run layout in a separate workspace.

```bash
python -m scripts.train_unet micro --epochs 50 --output runs/e1_micro
python -m scripts.train_transfer micro --variant e4a --amp-dtype bfloat16 --output runs/e4a_micro
python -m scripts.train_transfer micro --variant e4b --amp-dtype bfloat16 --output runs/e4b_micro
python -m scripts.diagnose_e1 --original-run runs/e1_initial --output runs/e1_precision
python -m scripts.compare_losses --runs runs/loss_runs --original-run runs/e1_initial --output runs/loss_analysis
python -m scripts.compare_transfer --e0 runs/e0 --loss-runs runs/loss_runs --transfer-runs runs/transfer_runs --output runs/transfer_analysis
python -m scripts.analyze_seed_study --runs runs/seed_study --original-e1 runs/e1_initial --e1-42 runs/e1 --transfer-42 runs/transfer_runs --output runs/seed_analysis
python -m scripts.benchmark_inference --e1-run runs/e1 --e4b-run runs/e4b --output runs/full_latency
python -m scripts.benchmark_inference --e1-run runs/e1 --e4b-run runs/e4b --cpu-only --output runs/cpu_latency
python -m scripts.evaluate_robustness --artifacts artifacts --output runs/robustness_evaluation
python -m scripts.evaluate_augmentation --artifacts artifacts --runs artifacts/augmentation_study --output runs/augmentation_evaluation
```

`runs/loss_runs` is a parent with `e1/`, `e2/` and `e3/` subdirectories and their required initial or milestone exports. `runs/transfer_runs` contains seed-42 `e4a/` and `e4b/`. The final two commands use the original validation run paths and need the private checkpoints and original data. Use `--root` for a different data location. For augmentation, the additional flags `--augmentation-clean-probability` and `--augmentation-{noise,blur,brightness,contrast} MIN MAX` control the training policy. Evaluation uses the historical ranges.

## Render the documentation figures

```bash
python -m scripts.render_presentation
```

The renderer reads existing CSV exports and writes only `docs/figures/`. It requires Matplotlib and NumPy and does not load model weights or dataset images. Historical reports and original figures remain in the local development archive.

## Verify exports or rerun sealed inference

**Export verification** needs just this repository and the CPU dependencies. Run `python -m scripts.verify_public_results` to validate the 68 source hashes and recompute image AP and confusion statistics from the recorded scores. The verifier checks the official pixel counts, Dice, IoU, size-specific recall, Wilson intervals and multi-seed summaries. It integrates the exported PR points to verify pixel AP. These checks use the recorded scores and counts.

**Sealed inference** loads the original test PNGs and recomputes scores. Place each private `best.pt` at the relative path in the frozen protocol. The 13 files must match the recorded SHA-256 values. A newly trained or converted checkpoint is a distinct file and cannot stand in for the sealed artifact. Execute the following commands in the historical CUDA environment with a new output directory.

```bash
python -m scripts.verify_public_results --require-checkpoints
python -m scripts.evaluate_final evaluate --sha256 0f88f7c1f4b4040c7b7d99d2ed71f54449056308ca1ea1f5e2ec6a142f913249 --output runs/final_reproduction
```

The protocol was sealed before evaluating the official test. Keep its file, paths and SHA-256 unchanged. The repository marks referenced sources and all included artifacts as non-normalized in Git to preserve their bytes across checkouts. [Final evaluation protocol and results](FINAL_EVALUATION.md) · [License scope](../NOTICE.md)
