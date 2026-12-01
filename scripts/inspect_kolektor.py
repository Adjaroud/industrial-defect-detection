"""Inspect the audited official training images and rank visually similar pairs."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scripts.audit_dataset import audit


def inspect_images(train, rows):
    image_formats, mask_formats, png_info = Counter(), Counter(), Counter()
    mask_values = set()
    thumbnail_rgb, thumbnail_texture = [], []
    luminance_weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    for row in rows:
        with Image.open(train / row['image']) as image:
            image_formats[f'{image.format}/{image.mode}/{np.asarray(image).dtype}'] += 1
            png_info.update(f'image:{key}' for key in image.info)
            rgb = np.asarray(
                image.convert('RGB').resize((24, 64), Image.Resampling.LANCZOS),
                dtype=np.float32,
            ) / 255
            thumbnail_rgb.append(rgb)
            gray = rgb @ luminance_weights
            texture = np.concatenate([np.diff(gray, axis=axis).ravel() for axis in (0, 1)])
            thumbnail_texture.append(texture)
        with Image.open(train / row['mask']) as mask:
            pixels = np.asarray(mask)
            mask_formats[f'{mask.format}/{mask.mode}/{pixels.dtype}'] += 1
            png_info.update(f'mask:{key}' for key in mask.info)
            mask_values.update(np.unique(pixels).tolist())

    sizes = [(row['height'], row['width']) for row in rows]
    ids = [Path(row['image']).stem for row in rows]
    summary = dict(
        image_formats=dict(image_formats), mask_formats=dict(mask_formats),
        mask_values=sorted(mask_values),
        png_info_key_counts=dict(png_info), height_range=[min(h for h, _ in sizes), max(h for h, _ in sizes)],
        width_range=[min(w for _, w in sizes), max(w for _, w in sizes)], unique_sizes=len(set(sizes)),
        id_range=[min(ids), max(ids)], id_lengths=dict(Counter(map(len, ids))),
        all_ids_numeric=all(value.isdecimal() for value in ids),
    )
    return summary, ids, np.stack(thumbnail_rgb), np.stack(thumbnail_texture)


def pairwise_rmse(thumbnails):
    flat = thumbnails.reshape(len(thumbnails), -1)
    flat = flat / np.sqrt(flat.shape[1], dtype=np.float32)
    norms = np.einsum('ij,ij->i', flat, flat)
    squared = norms[:, None] + norms[None, :] - 2 * (flat @ flat.T)
    return np.sqrt(np.maximum(squared, 0))


def review_pairs(train, image_files, pairs, output):
    """Save a ranked contact sheet with full frames and matched native-pixel crops."""
    if not pairs:
        return
    sheet = Image.new('RGB', (4 * 172, ((len(pairs) + 1) // 2) * 225), '#f1f4f7')
    draw = ImageDraw.Draw(sheet)
    for index, pair in enumerate(pairs):
        x, y = index % 2 * 344, index // 2 * 225
        draw.text((x + 8, y + 3), f"{pair['image_id_a']} / {pair['image_id_b']}", fill='#152331')
        draw.text((x + 8, y + 18), f"RGB {pair['rgb_rmse']:.5f}  Grad {pair['gradient_rmse']:.5f}  r {pair['gradient_correlation']:.4f}", fill='#152331')
        for column, key in enumerate(('image_id_a', 'image_id_b')):
            with Image.open(train / image_files[pair[key]]) as image:
                frame = image.convert('RGB')
                frame.thumbnail((68, 180))
                sheet.paste(frame, (x + 8 + column * 172, y + 36))
                cx, cy = image.width // 2, image.height // 2
                crop = image.crop((cx - 44, cy - 75, cx + 44, cy + 101)).convert('RGB')
                sheet.paste(crop, (x + 80 + column * 172, y + 36))
    sheet.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/raw/KolektorSDD2'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/data/inspection'))
    args = parser.parse_args()

    train = args.root / 'train'
    rows, audit_summary = audit(train)
    summary, ids, rgb, texture = inspect_images(train, rows)
    image_files = {image_id: row['image'] for image_id, row in zip(ids, rows)}
    args.output.mkdir(parents=True, exist_ok=True)
    left, right = np.triu_indices(len(rows), k=1)
    rgb_distance = pairwise_rmse(rgb)[left, right]
    gradient_distance = pairwise_rmse(texture)[left, right]
    centered = texture - texture.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    unit = np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 0)
    gradient_correlation = (unit @ unit.T)[left, right].clip(-1, 1)
    # Rank each score independently so a match on any one score can be reviewed.
    closest_rgb = np.argsort(rgb_distance, kind='stable')[:100]
    closest_gradient = np.argsort(gradient_distance, kind='stable')[:100]
    closest_correlation = np.argsort(-gradient_correlation, kind='stable')[:100]
    candidates = dict.fromkeys(np.concatenate([closest_rgb, closest_gradient, closest_correlation]))
    pairs = {}
    for index in candidates:
        a, b = left[index], right[index]
        pairs[index] = dict(
            image_id_a=ids[a], image_id_b=ids[b], positive_a=rows[a]['positive'],
            positive_b=rows[b]['positive'], rgb_rmse=round(float(rgb_distance[index]), 8),
            gradient_rmse=round(float(gradient_distance[index]), 8),
            gradient_correlation=round(float(gradient_correlation[index]), 8),
        )
    with (args.output / 'nearest_pairs.csv').open('w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=list(next(iter(pairs.values()))))
        writer.writeheader()
        writer.writerows(pairs.values())
    for name, scores in [('rgb', closest_rgb), ('gradient', closest_gradient), ('correlation', closest_correlation)]:
        review_pairs(train, image_files, [pairs[i] for i in scores[:12]], args.output / f'closest_{name}.png')

    def quantiles(values):
        if not len(values):
            return None
        return dict(zip(['min', 'p01', 'p05', 'median', 'max'], np.quantile(values, [0, .01, .05, .5, 1]).tolist()))

    adjacent = np.array([a.isdecimal() and b.isdecimal() and abs(int(b) - int(a)) == 1 for a, b in zip(ids, ids[1:])])
    summary.update(
        total=len(rows), positive=audit_summary['positive'],
        exact_duplicate_groups=audit_summary['exact_duplicate_groups'],
        total_pairs=len(left), rgb_rmse=quantiles(rgb_distance), gradient_rmse=quantiles(gradient_distance),
        gradient_correlation=quantiles(gradient_correlation),
        adjacent_numeric_id_pairs=int(adjacent.sum()),
        adjacent_rgb_rmse=quantiles(rgb_distance[right == left + 1][adjacent]),
        adjacent_gradient_rmse=quantiles(gradient_distance[right == left + 1][adjacent]),
        candidate_pairs=len(pairs),
    )
    result = json.dumps(summary, indent=2)
    (args.output / 'summary.json').write_text(result + '\n', encoding='utf-8')
    print(result)


if __name__ == '__main__':
    main()
