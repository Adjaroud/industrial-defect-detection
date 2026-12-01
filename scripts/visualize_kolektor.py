"""Create a local contact sheet from the frozen training partition."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from defectvision.data import KolektorDataset


def make_contact_sheet(dataset, output):
    positive = sorted(
        (record.defect_fraction, index)
        for index, record in enumerate(dataset.records) if record.positive
    )
    negative = next(index for index, record in enumerate(dataset.records) if not record.positive)
    examples = [('Sans anomalie', negative)]
    for quantile in (25, 50, 75):
        _, index = positive[round((len(positive) - 1) * quantile / 100)]
        examples.append((f'Positif P{quantile}', index))

    sheet = Image.new('RGB', (666, 1552), '#edf1f4')
    draw = ImageDraw.Draw(sheet)
    draw.text((20, 12), 'KolektorSDD2 | Sous-ensemble train | Padding 672 x 256', fill='#192634', font_size=19)
    headers = ('Image', 'Masque binaire', 'Superposition', 'Pixels valides')
    for column, header in enumerate(headers):
        draw.text((20 + 166 * column, 50), header, fill='#192634', font_size=15)

    for row, (label, index) in enumerate(examples):
        record, sample = dataset.records[index], dataset[index]
        image = np.rint(sample['image'].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        rgb = Image.fromarray(image.squeeze(axis=2) if image.shape[2] == 1 else image).convert('RGB')
        mask, valid = [Image.fromarray(sample[key][0].numpy().astype(np.uint8) * 255) for key in ('mask', 'valid_mask')]
        red = Image.new('RGB', rgb.size, '#ff473e')
        overlay = Image.composite(Image.blend(rgb, red, 0.65), rgb, mask)
        y = 78 + row * 366
        caption = f'{record.image_id}   {label}   {record.height} x {record.width}   Aire du masque {record.defect_fraction:.3%}'
        draw.text((20, y), caption, fill='#192634', font_size=15)
        for col, (panel, resample) in enumerate(zip((rgb, mask, overlay, valid), (
            Image.Resampling.LANCZOS, Image.Resampling.NEAREST,
            Image.Resampling.LANCZOS, Image.Resampling.NEAREST,
        ))):
            x = 20 + 166 * col
            draw.rectangle((x - 1, y + 24, x + 128, y + 361), outline='#a0adb9')
            sheet.paste(panel.resize((128, 336), resample), (x, y + 25))

    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/raw/KolektorSDD2'))
    parser.add_argument('--manifest', type=Path, default=Path('artifacts/data/split_manifest.csv'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/data/train_examples.png'))
    args = parser.parse_args()
    make_contact_sheet(KolektorDataset(args.root, args.manifest, 'train'), args.output)
    print(args.output)


if __name__ == '__main__':
    main()
