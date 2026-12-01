"""Seal the final development protocol, then explicitly evaluate the official holdout."""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import torchvision

from defectvision.baseline import MorphologicalBaseline
from defectvision.data import PADDED_SIZE
from defectvision.final_evaluation import (
    EXPECTED_TEST, audit_official_test, describe_image_predictions, evaluate_fixed, read_sealed_protocol,
    sha256_file, verify_artifacts,
)
from defectvision.integrity import FROZEN_MANIFEST_SHA256, read_verified_manifest
from defectvision.models.resnet_unet import IMAGENET_MEAN, IMAGENET_STD, ResNetUNet
from defectvision.models.unet import UNet
from defectvision.robustness import native_scores
from defectvision.training import write_csv, write_json
from scripts.benchmark_inference import pad_rgb
from scripts.final_evaluation_figures import examples, overview

DEVELOPMENT = Path('artifacts/data/split_manifest.csv')
MODELS = {'E0': (None,), 'E1': (42, 123, 2026), 'E2': (42,), 'E3': (42,),
          'E4a': (42, 123, 2026), 'E4b': (42, 123, 2026), 'E5a': (42,), 'E5b': (42,)}
ROLES = {'E4b-42': 'principal_detection', 'E1-42': 'reference_compacte', 'E5a-42': 'variante_exploratoire'}
CODE = ('scripts/evaluate_final.py', 'scripts/final_evaluation_figures.py', 'scripts/audit_dataset.py',
        'scripts/benchmark_inference.py', 'defectvision/final_evaluation.py', 'defectvision/metrics.py',
        'defectvision/robustness.py', 'defectvision/evaluation.py', 'defectvision/baseline.py',
        'defectvision/data.py', 'defectvision/integrity.py', 'defectvision/models/unet.py', 'defectvision/models/resnet_unet.py')
AGG_METRICS = ('image_ap', 'pixel_ap_exact', 'tn', 'fp', 'fn', 'tp', 'recall', 'precision', 'f1', 'fpr',
               'dice', 'iou', 'positive_dice', 'recall_q1', 'recall_q2', 'recall_q3', 'recall_q4')


def _read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _artifact(project, relative):
    return dict(path=relative.as_posix(), sha256=sha256_file(project / relative))


def _directory(model, seed):
    suffix = model.lower()
    if seed not in (None, 42):
        return Path('artifacts/reproducibility_study') / f'seed_{seed}' / suffix
    if model == 'E0':
        return Path('artifacts/e0')
    family = 'loss_comparison' if model in ('E1', 'E2', 'E3') else (
        'transfer_learning' if model in ('E4a', 'E4b') else 'augmentation_study')
    return Path('artifacts') / family / suffix


def _versions():
    return dict(torch=str(torch.__version__), torchvision=str(torchvision.__version__), cuda=torch.version.cuda,
                opencv=cv2.__version__, numpy=np.__version__, gpu=torch.cuda.get_device_name())


def _validation_metrics(path, validation, report, cuts):
    predicted = {r['image_id']: r for r in _read_csv(path)}
    if set(predicted) != {r['image_id'] for r in validation} or len(predicted) != len(validation):
        raise ValueError(f'Validation IDs differ from the frozen split: {path}')
    records = []
    for row in validation:
        old = predicted[row['image_id']]
        score, target = float(old['score']), int(row['positive'])
        decision = int(score >= report['image_threshold'])
        if target != int(old['target']) or decision != int(old['predicted']):
            raise ValueError(f'Validation output disagrees with frozen threshold or label: {path}')
        records.append(dict(target=target, score=score, predicted=decision, defect_fraction=float(row['defect_fraction'])))
    scores, sizes, _ = describe_image_predictions(records, report['image_threshold'], cuts)
    if not math.isclose(scores['image_ap'], report['image']['average_precision'], abs_tol=1e-12):
        raise ValueError(f'Validation AP differs: {path}')
    cm = [[scores['tn'], scores['fp']], [scores['fn'], scores['tp']]]
    if cm != report['image']['confusion_matrix']:
        raise ValueError(f'Validation confusion matrix differs: {path}')
    pixel = report['pixel']
    return dict(metrics=dict(**scores, pixel_ap_exact=pixel['average_precision'], dice=pixel['dice'],
                             iou=pixel['iou'], positive_dice=pixel['mean_positive_dice']),
                recall_by_size=sizes)


def _freeze_run(project, model, seed, validation, cuts):
    path = _directory(model, seed)
    report = _read_json(project / path / 'metrics.json')
    if report['experiment'] != model:
        raise ValueError(f'Unexpected experiment for {path}')
    sources = {key: _artifact(project, path / filename) for key, filename in
               (('metrics', 'metrics.json'), ('validation_predictions', 'validation_predictions.csv'))}
    checkpoint, epoch = None, None
    if model == 'E0':
        if report['manifest_sha256'] != FROZEN_MANIFEST_SHA256:
            raise ValueError('E0 report is from a different development split')
        config = dict(architecture='opencv_top_hat_black_hat', selected_kernels=report['selected_kernels'],
                      kernel_study=report['kernel_study'])
        inference = 'opencv_uint8_float64'
        report = report['validation']
    else:
        sources.update(config=_artifact(project, path / 'config.json'), history=_artifact(project, path / 'history.csv'))
        config = _read_json(project / path / 'config.json')
        training = config['training']
        is_resnet = model in ('E4a', 'E4b', 'E5b')
        inference = 'amp_bfloat16' if is_resnet else 'amp_float16'
        historical_dtype = 'torch.bfloat16' if is_resnet else 'torch.float16'
        if (training['seed'] != seed or training['batch_size'] != 2 or not report['evaluation_amp']
                or report.get('evaluation_dtype', 'torch.float16') != historical_dtype
                or training['manifest_sha256'] != FROZEN_MANIFEST_SHA256 or report['checkpoint'] != 'best.pt'):
            raise ValueError(f'Development configuration differs for {path}')
        history = _read_csv(project / path / 'history.csv')
        best = max(history, key=lambda row: float(row['validation_image_ap']))
        epoch = report['best_epoch']
        checkpoint = _artifact(project, path / 'best.pt')
        state = torch.load(project / checkpoint['path'], map_location='cpu', weights_only=True)
        if (int(best['epoch']) != epoch or state['best_epoch'] != epoch or state['epoch'] != epoch
                or state['config']['training'] != training
                or not math.isclose(float(best['validation_image_ap']), report['image']['average_precision'], abs_tol=1e-12)
                or not math.isclose(state['best_ap'], report['best_history_image_ap'], abs_tol=1e-12)):
            raise ValueError(f'Best checkpoint differs from validation selection for {path}')
    thresholds = {kind: report[f'{kind}_threshold'] for kind in ('image', 'pixel')}
    if not all(math.isfinite(value) for value in thresholds.values()):
        raise ValueError(f'Non-finite frozen threshold: {path}')
    key = f'{model}-{seed}' if seed is not None else model
    return dict(run_id=key, model=model, seed=seed, epoch=epoch, role=ROLES.get(key), inference=inference,
                thresholds=thresholds, configuration=config, checkpoint=checkpoint, sources=sources,
                validation=_validation_metrics(project / sources['validation_predictions']['path'], validation, report, cuts))


def freeze(project, output):
    """Write the pre-registration using only development exports and source files."""
    if output.exists():
        raise FileExistsError(output)
    development = read_verified_manifest(project / DEVELOPMENT)
    validation = [r for r in development if r['split'] == 'validation']
    areas = [float(r['defect_fraction']) for r in development if r['split'] == 'train' and r['positive'] == '1']
    cuts = np.quantile(areas, [.25, .5, .75]).tolist()
    torch.set_num_threads(2)
    runs = [_freeze_run(project, model, seed, validation, cuts) for model, seeds in MODELS.items() for seed in seeds]
    protocol = dict(schema=1, sealed_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                    dataset='KolektorSDD2 official test', development=_artifact(project, DEVELOPMENT),
                    expected_test=dict(zip(('total', 'positive', 'negative'), EXPECTED_TEST)), roles=ROLES,
                    historical_reference_seed=42, train_positive_area_quartiles=cuts, versions=_versions(),
                    code=[_artifact(project, Path(name)) for name in CODE], runs=runs,
                    preprocessing=dict(decoded_input='native RGB uint8', test_augmentations=False,
                                       e0='native grayscale, max Top Hat/Black Hat with replicate border, uint8 / 255',
                                       network_input='float32 RGB / 255, bottom/right zero padding, channels_last',
                                       padded_height_width=list(PADDED_SIZE), resnet_imagenet_mean=IMAGENET_MEAN,
                                       resnet_imagenet_std=IMAGENET_STD, evaluation_batch_size=2,
                                       sigmoid='float32 after autocast logits', tf32=False, cudnn_deterministic=True),
                    metrics=dict(image_score='maximum native valid pixel score', decision='score >= validation threshold',
                                 operating_threshold_source='development validation only',
                                 image=['AP', 'TN', 'FP', 'FN', 'TP', 'recall', 'precision', 'F1', 'FPR'],
                                 pixel=['exact AP', 'global Dice', 'IoU', 'mean Dice over GT positives'],
                                 ap='recall increments with grouped score ties, float32 disk spool for pixels',
                                 empty_rates='zero for empty precision/recall/FPR; positive Dice and group recall null if no positives',
                                 size_groups='Q1 <= q25; Q2 (q25,q50]; Q3 (q50,q75]; Q4 > q75',
                                 confidence_intervals='two-sided Wilson 95%, assumes independent images',
                                 across_seeds='mean and empirical sample standard deviation (ddof=1)'),
                    anomalies=dict(blocking='missing/ambiguous PNG pairs, nonbinary masks, unreadable files, invalid shape or counts',
                                   duplicate_policy='report all exact decoded image matches, retain official pairs with valid annotations',
                                   selection='no model, seed, checkpoint or threshold choice based on test',
                                   visual_examples='top two FP and TP scores, bottom two FN scores, ties sorted by ID'))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(protocol, indent=2, allow_nan=False) + '\n')
    print(f'Sealed {len(runs)} configurations. SHA-256 {sha256_file(output)}', flush=True)


def _scorer(project, run):
    if run['model'] == 'E0':
        baseline = MorphologicalBaseline(run['configuration']['selected_kernels'])
        return lambda images: [baseline.score_map(image) for image in images]

    is_resnet = run['inference'] == 'amp_bfloat16'
    dtype = torch.bfloat16 if is_resnet else torch.float16
    model = ResNetUNet() if is_resnet else UNet(run['configuration']['training']['base_channels'])
    checkpoint = run['checkpoint']
    verify_artifacts(project, [checkpoint])
    state = torch.load(project / checkpoint['path'], weights_only=True, map_location='cpu')
    model.load_state_dict(state['model'])
    model.eval().to('cuda', memory_format=torch.channels_last)

    def score(images):
        shapes = [image.shape[:2] for image in images]
        inputs = torch.cat([pad_rgb(image)[0] for image in images]).to('cuda', memory_format=torch.channels_last)
        with torch.autocast('cuda', dtype=dtype):
            logits = model(inputs)
        return native_scores(logits.float().sigmoid().cpu().numpy(), shapes)

    return score


def _aggregate(results):
    rows = []
    for model in ('E1', 'E4a', 'E4b'):
        selected = [r for r in results.values() if r['model'] == model]
        for split in ('validation', 'test'):
            for metric in AGG_METRICS:
                values = [r[split][metric] for r in selected if r[split][metric] is not None]
                rows.append(dict(model=model, split=split, metric=metric, n=len(values),
                                 mean=float(np.mean(values)) if values else None,
                                 std=float(np.std(values, ddof=1)) if len(values) > 1 else None))
    return rows


def _flatten(detail, sizes):
    return dict(**detail, **{f'recall_{row["group"].lower()}': row['recall'] for row in sizes})


@torch.inference_mode()
def evaluate(project, root, protocol_path, expected_sha, output):
    if output.exists():
        raise FileExistsError(output)
    protocol = read_sealed_protocol(protocol_path, expected_sha)
    identities = [(run['model'], run['seed']) for run in protocol['runs']]
    if (protocol['schema'] != 1 or protocol['roles'] != ROLES
            or identities != [(model, seed) for model, seeds in MODELS.items() for seed in seeds]):
        raise ValueError('Unexpected frozen protocol or run list')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or _versions() != protocol['versions']:
        raise RuntimeError('The sealed evaluation requires the frozen inference environment and CUDA AMP modes')
    sources = protocol['code'] + [protocol['development']]
    for run in protocol['runs']:
        sources.extend(run['sources'].values())
        if run['checkpoint'] is not None:
            sources.append(run['checkpoint'])
    verify_artifacts(project, sources)
    development = read_verified_manifest(project / protocol['development']['path'],
                                         expected_sha256=protocol['development']['sha256'])
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=False)

    opened = datetime.now(timezone.utc).isoformat(timespec='seconds')
    print(f'Opening the official test after verifying manifest {expected_sha}.', flush=True)
    try:
        records, samples, audit = audit_official_test(root, development)
    except (ValueError, OSError) as exc:
        write_json(output / 'test_audit.json', dict(status='blocked', error=str(exc), protocol_sha256=expected_sha,
                                                   first_access_utc=opened))
        raise
    write_json(output / 'test_audit.json', dict(status='passed', protocol_sha256=expected_sha,
                                               first_access_utc=opened, **audit))
    write_csv(output / 'test_manifest.csv', records)
    print(f'Audit: {audit["total"]} pairs, {audit["positive"]} positive, '
          f'{len(audit["cross_development_duplicate_groups"])} exact cross-split duplicate groups.', flush=True)

    cuts, batch_size = protocol['train_positive_area_quartiles'], protocol['preprocessing']['evaluation_batch_size']
    results, rows, sizes, predictions, examples_summary, visible = {}, [], [], [], {}, {}
    with (output / 'precision_recall.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('run_id', 'level', 'threshold', 'precision', 'recall'))
        for run in protocol['runs']:
            began = perf_counter()
            key, thresholds = run['run_id'], run['thresholds']
            score = _scorer(project, run)
            test, groups, predicted, curves = evaluate_fixed(records, samples, score, thresholds, cuts, output,
                                                            batch_size=batch_size)
            for level, curve in curves.items():
                writer.writerows((key, level, threshold, precision, recall) for threshold, precision, recall
                                 in zip(curve.thresholds, curve.precision, curve.recall))
            if key in protocol['roles']:
                visible[key] = curves
                examples_summary[key] = examples(output, key, records, samples, predicted, score, thresholds,
                                                 batch_size=batch_size)
            meta = {name: run[name] for name in ('run_id', 'model', 'seed', 'epoch', 'role', 'inference')}
            validation = run['validation']
            results[key] = dict(**meta, thresholds=thresholds,
                                validation=_flatten(validation['metrics'], validation['recall_by_size']),
                                test=_flatten(test, groups), seconds=perf_counter() - began)
            rows.append(dict(**meta, image_threshold=thresholds['image'], pixel_threshold=thresholds['pixel'],
                             **{f'{part}_{metric}': value for part in ('validation', 'test')
                                for metric, value in results[key][part].items()}))
            sizes.extend(dict(**meta, split=part, **group) for part, subset in
                         (('validation', validation['recall_by_size']), ('test', groups)) for group in subset)
            predictions.extend(dict(run_id=key, **pred) for pred in predicted)
            print(f'{key}: AP image {test["image_ap"]:.6f}, AP pixel {test["pixel_ap_exact"]:.6f}, '
                  f'{results[key]["seconds"]:.1f} s', flush=True)
            del score
    aggregate = _aggregate(results)
    for name, records in (('metrics', rows), ('multi_seed', aggregate), ('recall_by_size', sizes), ('predictions', predictions)):
        write_csv(output / f'{name}.csv', records)
    overview(output, results, {key: visible[key] for key in protocol['roles']})
    verify_artifacts(project, sources)
    read_sealed_protocol(protocol_path, expected_sha)
    write_json(output / 'results.json', dict(protocol_sha256=expected_sha, official_test_manifest_sha256=sha256_file(
        output / 'test_manifest.csv'), n_images=audit['total'], roles=protocol['roles'], results=results,
        multi_seed=aggregate, recall_by_size=sizes, plotted_examples=examples_summary, historical_sources_verified=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    seal = commands.add_parser('freeze')
    seal.add_argument('--protocol', type=Path, default=Path('artifacts/final_evaluation/final_protocol.json'))
    test = commands.add_parser('evaluate')
    test.add_argument('--protocol', type=Path, default=Path('artifacts/final_evaluation/final_protocol.json'))
    test.add_argument('--sha256', required=True)
    test.add_argument('--root', type=Path, default=Path('data/raw/KolektorSDD2'))
    test.add_argument('--output', type=Path, default=Path('artifacts/final_evaluation/official_test'))
    args = parser.parse_args()
    if args.command == 'freeze':
        freeze(Path('.'), args.protocol)
    else:
        evaluate(Path('.'), args.root, args.protocol, args.sha256, args.output)


if __name__ == '__main__':
    main()
