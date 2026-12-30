"""Reproduce the 500-passage punctuation study from public counts, without model weights."""
import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from classical.core import read_jsonl
from scripts.ablation180 import GROUPS, PAIRS, metrics

FOLDER = ROOT / 'reports' / 'validation' / 'ablation500'
CATEGORIES = '经史子集'
LENGTHS = ('short', 'medium', 'long')


def load(folder=FOLDER):
    protocol = json.loads((folder / 'protocol.json').read_text(encoding='utf8'))
    path = folder / 'samples.jsonl'
    raw = path.read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(raw).hexdigest() != protocol['sample_sha256']:
        raise ValueError('Published sample checksum differs')
    rows = list(read_jsonl(path))
    validate(rows, protocol)
    return rows, protocol


def validate(rows, protocol):
    spec = protocol['selection']
    if [r['id'] for r in rows] != [f'G{i:03d}' for i in range(1, 501)]:
        raise ValueError('Missing, duplicate or reordered passage')
    if len({r['input_sha256'] for r in rows}) != 500:
        raise ValueError('Duplicate input and reference')
    books = {b: c for c, titles in spec['category_books'].items() for b in titles}
    if Counter(books.values()) != dict(zip(CATEGORIES, (12, 13, 13, 12))):
        raise ValueError('Unexpected book selection')
    counts = defaultdict(Counter)
    blocks = set()
    for r in rows:
        source = r['source']
        block = source['pageid'], source['block_id']
        if block in blocks or source['shard'] not in spec['shards']:
            raise ValueError('Duplicate block or unknown source shard')
        blocks.add(block)
        book, bucket = r['book'], r['length_bucket']
        if book not in books or r['suite'] != books[book]:
            raise ValueError('Book and category disagree')
        low, high = spec['length_ranges'][bucket]
        if not low <= r['length'] <= high or not 0 < r['boundaries'] <= r['typed']:
            raise ValueError('Invalid reference or length')
        counts[book][bucket] += 1
        if set(r['results']) != set(GROUPS):
            raise ValueError('Missing or unknown group')
        for g in GROUPS:
            metrics(r, g)  # Same strict scoring and constraint checks as the regression set.
    if set(counts) != set(books) or any(v != spec['per_book'] for v in counts.values()):
        raise ValueError('Incorrect length quotas')
    if sum(not r['reference_in_grammar'] for r in rows) != spec['reference_not_in_grammar']:
        raise ValueError('Inconsistent reference grammar flags')


def summarize(rows):
    result = {}
    for g in GROUPS:
        values = [metrics(r, g) for r in rows]
        result[g] = {k: statistics.fmean(v[k] for v in values) for k in values[0]}
        result[g]['kept'] = sum(v['preserved'] for v in values)
        result[g]['copied'] = sum(r['results'][g]['edits'] == r['results'][g]['boundaries'] == 0
                                  for r in rows)
    return result


def contrasts(row):
    values = {g: metrics(row, g)['score'] for g in GROUPS}
    changes = {f'{a}-{b}': values[a] - values[b] for a, b in PAIRS}
    changes['(D-C)-(B-A)'] = changes['D-C'] - changes['B-A']
    return changes


def paired(rows, protocol, intervals=False):
    """Use the same book draws for all comparisons, keeping the four strata fixed."""
    labels = protocol['contrasts']
    category = {r['book']: r['suite'] for r in rows}
    books = sorted(category)
    deltas = defaultdict(list)
    for r in rows:
        deltas[r['book']].append(contrasts(r))
    if intervals:
        import numpy as np

        spec = protocol['inference']
        rng = np.random.default_rng(spec['seed'])
        draws = []
        for c in CATEGORIES:
            indices = [i for i, b in enumerate(books) if category[b] == c]
            draws.append(rng.choice(indices, size=(spec['draws'], len(indices)), replace=True))
        draws = np.hstack(draws)
    results = {}
    for label in labels:
        means = [statistics.fmean(x[label] for x in deltas[b]) for b in books]
        # All 50 books contribute ten passages each.
        total = sum(means)
        dropped = [(total - v) / (len(books) - 1) for v in means]
        stat = dict(delta=statistics.fmean(means), wins=sum(v > 1e-12 for v in means),
                    losses=sum(v < -1e-12 for v in means), leave_one_out=(min(dropped), max(dropped)))
        if intervals:
            sampled = np.asarray(means)[draws].mean(axis=1)
            stat['ci95'] = tuple(map(float, np.quantile(sampled, [.025, .975], method='linear')))
        results[label] = stat
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--intervals', action='store_true', help='Recreate 95%% bootstrap intervals using NumPy')
    args = cli.parse_args()
    rows, protocol = load()
    for g, x in summarize(rows).items():
        print(f"{g} n={len(rows)} strict={x['score']:.4f} boundary={x['boundary_f1']:.4f} "
              f"typed={x['typed_f1']:.4f} kept={x['kept']} copied={x['copied']} "
              f"CER={x['cer']:.3%} seconds={x['seconds']:.2f} prompt={x['prompt']:.1f}")
    for key in (*CATEGORIES, *LENGTHS, 'inside', 'outside'):
        subset = [r for r in rows if key in (r['suite'], r['length_bucket'],
                                              'inside' if r['reference_in_grammar'] else 'outside')]
        scores = summarize(subset)
        print(f"{key} n={len(subset)}", ' '.join(f"{g}={scores[g]['score']:.4f}" for g in GROUPS))
    for name, info in paired(rows, protocol, args.intervals).items():
        lo, hi = info['leave_one_out']
        msg = (f"{name} delta={info['delta']:+.4f} books W/L={info['wins']}/{info['losses']} "
               f"leave-one-book-out=[{lo:+.4f}, {hi:+.4f}]")
        if 'ci95' in info:
            lo, hi = info['ci95']
            msg += f" CI95=[{lo:+.4f}, {hi:+.4f}]"
        print(msg)


if __name__ == '__main__':
    main()
