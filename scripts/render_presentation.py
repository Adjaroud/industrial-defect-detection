"""Rebuild English presentation figures from existing exports. No model or dataset is loaded."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import PercentFormatter
import numpy as np

ARTIFACTS = Path('artifacts')
OUTPUT = Path('docs/figures')
INK = '#182637'
MUTED = '#4c6074'
COLORS = ('#165b9e', '#06775f', '#b24b24', '#7255a3')
MODEL_COLORS = {'E0': '#52647a', 'E1': COLORS[0], 'E4a': COLORS[3], 'E4b': COLORS[1],
                'E5a': COLORS[2], 'E5b': '#8d4a75'}
MODELS = {'E4b-42': 'ResNet18 U-Net · E4b', 'E1-42': 'Compact U-Net · E1',
          'E5a-42': 'Augmented compact U-Net · E5a'}
PERTURBATIONS = (('noise', 'Gaussian noise · SD (8-bit levels)', 0.),
                 ('blur', 'Gaussian blur · SD (px)', 0.),
                 ('brightness', 'Brightness factor', 1.), ('contrast', 'Contrast factor', 1.))
ROBUSTNESS_METRICS = (('image_ap', 'Image AP'), ('image_recall', 'Image recall'),
                      ('image_fpr', 'False-positive rate'), ('dice', 'Global Dice'),
                      ('positive_dice', 'Mean Dice on positives'))


def rows(path):
    with (ARTIFACTS / path).open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def save(fig, name):
    fig.savefig(OUTPUT / f'{name}.png', dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def axes_style(axes):
    for ax in np.asarray(axes).flat:
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.28, color='#8fa3b6')
        ax.spines[['right', 'top']].set_visible(False)


def pr(path, name, title, labels=None):
    data = rows(path)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for ax, level in zip(axes, ('image', 'pixel')):
        for run, label in labels.items() if labels else [(None, None)]:
            curve = [r for r in data if r['level'] == level and (run is None or r['run_id'] == run)]
            ax.step([float(r['recall']) for r in curve], [float(r['precision']) for r in curve],
                    where='pre', lw=1.6, color=MODEL_COLORS[run.split('-')[0]] if run else COLORS[0], label=label)
        ax.set(title=level.capitalize(), xlabel='Recall', ylabel='Precision', xlim=(-.01, 1.01), ylim=(0, 1.03))
        if labels:
            ax.legend(loc='lower left', fontsize=8)
    axes_style(axes)
    fig.suptitle(title, fontweight='bold')
    save(fig, name)


def confusion():
    data = {r['run_id']: r for r in rows('final_evaluation/official_test/metrics.csv')}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), layout='constrained')
    for ax, (run, label) in zip(axes, MODELS.items()):
        counts = np.array([int(data[run][f'test_{key}']) for key in ('tn', 'fp', 'fn', 'tp')]).reshape(2, 2)
        fraction = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(fraction, vmin=0, vmax=1, cmap='Blues')
        for i, j in np.ndindex(2, 2):
            ax.text(j, i, f'{counts[i,j]}\n{fraction[i,j]:.1%}', ha='center', va='center',
                    color='white' if fraction[i,j] > .50 else INK)
        ax.set(title=label.replace(' · ', '\n'), xlabel='Prediction', ylabel='Ground truth',
               xticks=(0, 1), yticks=(0, 1),
               xticklabels=('Negative', 'Positive'), yticklabels=('Negative', 'Positive'))
    fig.suptitle('Official test · thresholds fixed on validation', fontweight='bold')
    save(fig, 'official-test-confusion')


def seed_plots():
    data = rows('reproducibility_study/analysis/per_seed.csv')
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6), layout='constrained')
    for ax, (key, label) in zip(axes.flat, (('image_ap', 'Image AP'), ('pixel_ap_exact', 'Exact pixel AP'),
                                           ('image_recall', 'Image recall'), ('image_fpr', 'False-positive rate'))):
        x = np.arange(3)
        values = np.array([[float(next(r[key] for r in data if r['experiment'] == model and r['seed'] == seed))
                            for seed in ('42','123','2026')] for model in ('E1','E4a','E4b')])
        for i, seed in enumerate(('42','123','2026')):
            ax.scatter(x + (i-1)*.14, values[:,i], color=COLORS[i], label=f'Seed {seed}', zorder=3)
        ax.errorbar(x, values.mean(axis=1), yerr=values.std(axis=1, ddof=1),
                    color=INK, fmt='_', ms=14, capsize=4, label='Mean ± sample SD', zorder=2)
        if key == 'image_fpr':
            ax.axhline(.05, color=MUTED, ls='--', lw=1.1, label='5% target')
            ax.set_ylim(bottom=0)
        ax.set(title=label, xticks=x, xticklabels=('E1', 'E4a', 'E4b'))
        if key in ('image_fpr', 'image_recall'):
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc='outside lower center', ncols=4, fontsize=9)
    fig.suptitle('Three training seeds · development validation', fontweight='bold')
    axes_style(axes)
    save(fig, 'validation-seeds')

    data = rows('reproducibility_study/analysis/paired_differences.csv')
    fig, ax = plt.subplots(figsize=(7, 3.6), layout='constrained')
    x = np.arange(len(data))
    for i, (key, label) in enumerate((('image_ap', 'Image AP'), ('pixel_ap_exact', 'Exact pixel AP'))):
        ax.bar(x + (i-.5)*.32, [float(r[key]) for r in data], width=.30, color=COLORS[i], label=label)
    ax.set(title='ImageNet initialization · E4b minus E4a on validation', xlabel='Matched training seed',
           ylabel='Average precision difference', xticks=x, xticklabels=[r['seed'] for r in data])
    ax.legend()
    axes_style(ax)
    save(fig, 'paired-transfer')


def training_figures():
    data = rows('e1_run_01/history.csv')
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), layout='constrained')
    steps = [int(r['epoch']) for r in data]
    for i, (field, label) in enumerate((('train_bce', 'Training'), ('validation_bce', 'Validation'))):
        axes[0].plot(steps, [float(r[field]) for r in data], 'o-', color=COLORS[i], label=label)
    axes[0].set(ylabel='Masked BCE')
    axes[0].legend()
    axes[1].plot(steps, [float(r['validation_image_ap']) for r in data], 'o-', color=COLORS[0])
    axes[1].set(ylabel='Validation image AP')
    for ax in axes:
        ax.set(xlabel='Epoch', xticks=steps)
    axes_style(axes)
    fig.suptitle('Initial compact U-Net run · five epochs', fontweight='bold')
    save(fig, 'initial-unet-learning')

    fig, ax = plt.subplots(figsize=(7.8, 3.8), layout='constrained')
    for i, (run, label) in enumerate((('e1', 'E1 · BCE'), ('e2', 'E2 · BCE + Dice'), ('e3', 'E3 · focal'))):
        data = rows(f'loss_comparison/{run}/history.csv')
        ax.plot([int(r['epoch']) for r in data], [float(r['validation_image_ap']) for r in data],
                'o-', ms=3, color=COLORS[i], label=label)
    ax.set(title='Loss comparison · development validation', xlabel='Epoch', ylabel='Image AP')
    ax.legend()
    axes_style(ax)
    save(fig, 'validation-losses')

    data = rows('transfer_learning/analysis/comparison.csv')
    fig, ax = plt.subplots(figsize=(8, 3.9), layout='constrained')
    x = np.arange(len(data))
    for i, (key, label) in enumerate((('image_ap', 'Image AP'), ('pixel_ap_exact', 'Exact pixel AP'))):
        ax.bar(x+(i-.5)*.34, [float(r[key]) for r in data], width=.32, color=COLORS[i], label=label)
    ax.set(title='E0–E4 · development validation', ylabel='Average precision', xticks=x,
           xticklabels=[r['experiment'] for r in data], ylim=(0,1))
    ax.legend()
    axes_style(ax)
    save(fig, 'validation-transfer')


def latency():
    data = rows('reproducibility_study/latency/latency.csv')
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), layout='constrained')
    for ax, device in zip(axes, ('cpu', 'cuda')):
        group = [r for r in data if r['device'] == device]
        labels = list(dict.fromkeys((r['experiment'], r['precision']) for r in group))
        x = np.arange(len(labels))
        for i, (stage, label) in enumerate((('forward','Forward'), ('pipeline','Full pipeline'))):
            measure = { (r['experiment'], r['precision']): float(r['median_ms']) for r in group if r['stage'] == stage }
            ax.bar(x+(i-.5)*.35, [measure[k] for k in labels], width=.32, color=COLORS[i], label=label)
        ax.set(title=device.upper(), ylabel='Median latency (ms)', xticks=x,
               xticklabels=[f'{model}\n{precision}' for model, precision in labels])
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=2)
    fig.suptitle('Batch-one latency · development validation', fontweight='bold')
    axes_style(axes)
    save(fig, 'validation-latency')


def perturbation_grid(path, name, title, models):
    data = rows(path)
    fig, axes = plt.subplots(5, 4, figsize=(11, 10.2), sharey='row', sharex='col', layout='constrained')
    for col, (family, unit, reference) in enumerate(PERTURBATIONS):
        for row, (field, metric) in enumerate(ROBUSTNESS_METRICS):
            ax = axes[row,col]
            for model in models:
                clean = next(r for r in data if r['model'] == model and r['family'] == 'clean')
                points = [(reference, float(clean[field]))]
                points += [(float(r['level']), float(r[field])) for r in data if r['model'] == model
                           and r['family'] == family and r.get('noise_seed') != '2026']
                x, y = zip(*sorted(points))
                ax.plot(x, y, 'o-', ms=3, lw=1.2, color=MODEL_COLORS[model], label=model)
            ax.axvline(reference, color='#a0afbd', ls=':', lw=1)
            if field == 'image_fpr':
                ax.axhline(.05, color=MUTED, ls='--', lw=1)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_ylim(-.03,1.04)
            if not col:
                ax.set_ylabel(metric)
            if row == 4:
                ax.set_xlabel(unit)
    fig.suptitle(title, fontweight='bold')
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc='outside lower center', ncols=4)
    axes_style(axes)
    save(fig, name)


def noise_seeds():
    data = rows('augmentation_study/evaluation/metrics.csv')
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout='constrained')
    metrics = (('image_ap', 'Image AP'), ('image_recall', 'Image recall'), ('image_fpr', 'False-positive rate'))
    for panels, seed in zip(axes, ('42', '2026')):
        for ax, (metric, label) in zip(panels, metrics):
            for model in ('E1', 'E5a', 'E4b', 'E5b'):
                points = sorted((float(r['level']), float(r[metric])) for r in data
                                if r['family'] == 'noise' and r['model'] == model and r['noise_seed'] == seed)
                x, y = zip(*points)
                ax.plot(x, y, 'o-', color=MODEL_COLORS[model], label=model)
            if metric == 'image_fpr':
                ax.axhline(.05, color=MUTED, ls='--', lw=1, label='5% target')
            if metric != 'image_ap':
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set(title=f'{label} · seed {seed}', xlabel='Gaussian noise SD (8-bit levels)',
                   xticks=(5, 15, 25), ylim=(-.025, 1.04))
    fig.legend(*axes[0, 2].get_legend_handles_labels(), loc='outside lower center', ncols=5, fontsize=8)
    fig.suptitle('Noise-seed check · thresholds fixed on development validation', fontweight='bold')
    axes_style(axes)
    save(fig, 'noise-seed-check')


def canvas(width, height, size):
    fig = plt.figure(figsize=size, facecolor='#f6f9fc')
    ax = fig.add_axes((0,0,1,1), xlim=(0,width), ylim=(0,height))
    ax.axis('off')
    return fig, ax


def box(ax, x, y, w, h, title, detail, *, fill='#ffffff', edge='#c2d0df', fontsize=10):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.18,rounding_size=1',
                                ec=edge, fc=fill, lw=1.2))
    ax.text(x+w/2, y+h*.67, title, ha='center', va='center', fontweight='bold', fontsize=fontsize, color=INK)
    ax.text(x+w/2, y+h*.31, detail, ha='center', va='center', fontsize=fontsize-1.6, color=MUTED)


def arrow(ax, x1, y1, x2, y2, *, skip=False):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2), arrowstyle='-|>', shrinkA=0, shrinkB=0,
                                 mutation_scale=11, lw=1.4, linestyle='--' if skip else '-',
                                 color=COLORS[1] if skip else MUTED))


def architecture():
    fig, ax = canvas(110, 108, (11, 8.2))
    ax.text(5,102,'ResNet18 U-Net (E4b)',fontsize=18,fontweight='bold',color=INK)
    ax.text(5,97,'ImageNet initialization  ·  full fine-tuning  ·  14,241,713 trainable parameters  ·  masked BCE',
            fontsize=10,color=MUTED)
    x, w, d, dw, h = 5, 34, 65, 40, 8.2
    ec, dc = x+w/2, d+dw/2
    box(ax,x,84,w,h,'Padded RGB input','N × 3 × 672 × 256 · RGB in [0, 1]', fill='#e8f2fb')
    box(ax,d,84,dw,h,'1 × 1 convolution · output','16 → 1 channel · N × 1 × 672 × 256 logits', fill='#e6f4ef')
    ax.text(ec,81,'RESNET18 ENCODER',ha='center',va='center',color=COLORS[0],fontsize=9,fontweight='bold')
    ax.text(dc,81,'CUSTOM U-NET DECODER',ha='center',va='center',color=COLORS[1],fontsize=9,fontweight='bold')
    positions = (71,59,47,35,23)
    left = [('ImageNet normalization','3 × 672 × 256'),
            ('Stem · stride 2','64 × 336 × 128'),
            ('Max pool → layer 1','64 × 168 × 64'),
            ('Layer 2 · stride 2','128 × 84 × 32'),
            ('Layer 3 · stride 2','256 × 42 × 16')]
    right = [('Up 5 · 32 → 16, concat +3','19 → 16 channels · 672 × 256'),
             ('Up 4 · 64 → 32, concat +64','96 → 32 channels · 336 × 128'),
             ('Up 3 · 128 → 64, concat +64','128 → 64 channels · 168 × 64'),
             ('Up 2 · 256 → 128, concat +128','256 → 128 channels · 84 × 32'),
             ('Up 1 · 512 → 256, concat +256','512 → 256 channels · 42 × 16')]
    for y, (lt,ld), (rt,rd) in zip(positions,left,right):
        box(ax,x,y,w,h,lt,ld,fill='#edf5fc')
        box(ax,d,y,dw,h,rt,rd,fill='#edf8f4')
        arrow(ax,x+w,y+h/2,d,y+h/2,skip=True)
        ax.text((x+w+d)/2,y+h/2+.8,'channel concat',ha='center',fontsize=8,color=COLORS[1])
    # Leave the column headings clear while showing the first and last transitions.
    arrow(ax,ec,84,ec,82.5)
    arrow(ax,ec,80,ec,79.2)
    arrow(ax,dc,79.2,dc,80)
    arrow(ax,dc,82.5,dc,84)
    for top, bottom in zip(positions,positions[1:]):
        arrow(ax,ec,top,ec,bottom+h)
        arrow(ax,dc,bottom+h,dc,top)
    box(ax,x,11,w,h,'Layer 4 · bottleneck','512 × 21 × 8 · stride 2',fill='#e8f2fb')
    arrow(ax,ec,23,ec,11+h)
    ax.plot([x+w,dc],[11+h/2]*2,color=MUTED,lw=1.4)
    arrow(ax,dc,11+h/2,dc,23)
    ax.text(6,7.3,'Up: 2 × 2 transposed convolution, stride 2; then concatenate, then two 3 × 3 convolutions '
            '(GroupNorm + ReLU).',fontsize=8.5,color=MUTED)
    ax.text(6,3.8,'Shapes are channels × height × width unless N (batch) is shown. '
            'The full-resolution skip uses the normalized RGB input.',fontsize=8.5,color=MUTED)
    save(fig,'resnet18-unet')


def decision_pipeline():
    fig, ax = canvas(112, 47, (10, 3.5))
    ax.text(4,42,'Two decisions from one score map',fontsize=17,fontweight='bold',color=INK)
    for x, title, label in ((4,'RGB image','Pad to 672 × 256'),(26,'Segmentation model','One logit per pixel'),
                            (48,'Sigmoid','Pixel scores in [0, 1]')):
        box(ax,x,18,18,11,title,label,fill='#edf5fc',fontsize=9)
    arrow(ax,22,23.5,26,23.5)
    arrow(ax,44,23.5,48,23.5)
    box(ax,74,28,34,10,'Pixel threshold','Compare each valid score → segmentation mask',fill='#edf8f4')
    box(ax,74,9,34,10,'Image threshold','Maximum valid score → compare → defect flag',fill='#edf8f4')
    ax.plot([66,70,70],[23.5,23.5,33],color=MUTED,lw=1.4)
    ax.plot([70,70],[23.5,14],color=MUTED,lw=1.4)
    arrow(ax,70,33,74,33)
    arrow(ax,70,14,74,14)
    ax.text(4,4,'Padding is excluded from the loss, metrics and image score. Both thresholds are fixed on validation.',
            fontsize=9,color=MUTED)
    save(fig,'decision-pipeline')


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'text.color':INK, 'axes.labelcolor':INK, 'axes.titlecolor':INK,
                         'xtick.color':MUTED, 'ytick.color':MUTED, 'axes.edgecolor':'#718498',
                         'figure.facecolor':'#ffffff', 'axes.facecolor':'#ffffff', 'font.size':10})
    pr('final_evaluation/official_test/precision_recall.csv','official-test-pr','Official test · precision–recall', MODELS)
    pr('e0/precision_recall.csv','validation-opencv-pr','OpenCV baseline · development validation')
    pr('e1_run_01/precision_recall.csv','initial-unet-pr','Initial compact U-Net · development validation')
    confusion()
    seed_plots()
    training_figures()
    latency()
    perturbation_grid('robustness_study/evaluation/metrics.csv','validation-perturbations',
                      'Acquisition perturbations · development validation', ('E0','E1','E4a','E4b'))
    perturbation_grid('augmentation_study/evaluation/metrics.csv','validation-augmentation',
                      'Training augmentation · development validation', ('E1','E5a','E4b','E5b'))
    noise_seeds()
    architecture()
    decision_pipeline()


if __name__ == '__main__':
    main()
