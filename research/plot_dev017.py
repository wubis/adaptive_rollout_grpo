"""Plot verified arithmetic learning curves and paired terminal contrasts."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

def verified_runs(directory, analysis):
    expected = {(seed, arm) for seed in analysis['seeds'] for arm in analysis['arms']}
    hashes, runs = set(), {}
    for path in directory.glob('*.zip'):
        with zipfile.ZipFile(path) as archive:
            run = json.loads(archive.read('result.json'))
        if run.get('preflight'):
            continue
        key = (run['seed'], run['arm'])
        if key in runs or key not in expected or any(run[k] != v for k, v in analysis['proof'].items()):
            raise ValueError('Unverified or duplicate curve identity')
        runs[key] = run
        hashes.add(hashlib.sha256(path.read_bytes()).hexdigest())
    if set(runs) != expected or hashes != set(analysis['archive_sha256']):
        raise ValueError('Curve archives differ from verified analysis')
    return runs


def plot(directory, analysis_path, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    analysis = json.loads(analysis_path.read_text())
    if not analysis['raw_draws_independently_verified']:
        raise ValueError('Plot only reconciled learning trajectories')
    runs = verified_runs(directory, analysis)
    arms = analysis['arms']; seeds = analysis['seeds']
    labels = {'fixed8': 'Fixed-8', 'uniform': 'Uniform priority', 'mixed': 'Mixed priority',
              'random': 'Random depth', 'coba': 'CoBA adaptation'}
    colors = {'fixed8': '#333333', 'uniform': '#0072B2', 'mixed': '#009E73',
              'random': '#CC79A7', 'coba': '#D55E00'}
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    figure, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.1), gridspec_kw={'width_ratios': [1.25, 1]})
    for arm in arms:
        curves = np.array([[point['expected'] * 100 for point in runs[seed, arm]['curve']] for seed in seeds])
        tokens = [point['train_tokens'] for point in runs[seeds[0], arm]['curve']]
        left.plot(tokens, curves.mean(axis=0), color=colors[arm], marker='o', markersize=3,
                  label=labels[arm], linewidth=1.6)
        for curve in curves:
            left.plot(tokens, curve, color=colors[arm], alpha=.18, linewidth=.7)
    left.set(xlabel='Cumulative generated training tokens', ylabel='Exact one-action success probability (%)',
             title='Learning at matched actual spend', xticks=tokens)
    left.grid(axis='y', color='.9', linewidth=.6)
    left.legend(frameon=False, fontsize=8)
    comparisons = [arm for arm in arms if arm != 'fixed8']
    for i, arm in enumerate(comparisons):
        result = analysis['comparisons'][arm]
        values = result['paired_seed_differences_pp']
        offsets = np.linspace(-.12, .12, len(values))
        right.scatter(i + offsets, values, s=21, color=colors[arm], zorder=3)
        right.plot([i - .2, i + .2], [result['mean_pp']] * 2, color=colors[arm], linewidth=2)
    right.axhline(0, color='.5', linewidth=.8)
    right.axhline(3, color='.6', linestyle='--', linewidth=.7)
    right.annotate('3 pp effect threshold', xy=(.98, 3), xycoords=('axes fraction', 'data'),
                   xytext=(0, 4), textcoords='offset points', ha='right', fontsize=7, color='.4')
    right.set(xticks=range(len(comparisons)), xticklabels=[labels[a].replace(' ', '\n') for a in comparisons],
              ylabel='Terminal gain over Fixed-8 (percentage points)', title='Paired seed differences')
    right.grid(axis='y', color='.9', linewidth=.6)
    figure.text(.5, .01, 'Three paired seeds; thin curves/dots are individual seeds. Exploratory one-action arithmetic task.',
                ha='center', fontsize=8, color='.3')
    figure.tight_layout(rect=(0, .055, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=190)
    plt.close(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', type=Path)
    parser.add_argument('analysis', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    plot(args.archives, args.analysis, args.output)
