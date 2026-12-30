"""Recompute the 180-passage punctuation study, or replay it with local Q8 assets."""
import argparse
import json
import hashlib
import random
import statistics
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from classical.constraints import compile_punctuation
from classical.core import (INSTRUCTIONS, body, digest, edit_distance, file_digest,
                            messages, punctuation_positions, read_jsonl)

FOLDER = ROOT / 'reports' / 'validation' / 'ablation180'
GROUPS = 'ABCDE'
CONSTRAINED = 'BDE'
PAIRS = ('CA', 'DB', 'BA', 'DC', 'DE', 'EB')


def private_codes(text):
    return [f'U+{ord(c):04X}' for c in text if unicodedata.category(c) == 'Co']


def passage(item):
    source, target = item['input'], item['reference']
    if not body(source) or body(source) != body(target):
        raise ValueError('Reference and source must have the same body')
    return dict(id=item['id'], suite=item['suite'], input_sha256=digest([source, target]),
                private=private_codes(source), length=len(body(source)),
                boundaries=len(punctuation_positions(target)),
                typed=len(punctuation_positions(target, True)))


def measure(item, result, group):
    source, target, prediction = item['input'], item['reference'], result['text']
    if result.get('error') or result['finish_reason'] != 'stop':
        raise ValueError(f"Incomplete generation {item['id']}/{group}")
    if group in CONSTRAINED:
        rule = compile_punctuation(source)
        if not rule.accepts(prediction) or not result['constraint']['complete']:
            raise ValueError(f"Constraint failure {item['id']}/{group}")
    pred = punctuation_positions(prediction)
    typed = punctuation_positions(prediction, True)
    return dict(edits=edit_distance(body(source), body(prediction)), boundaries=len(pred),
                matches=len(pred & punctuation_positions(target)), typed=len(typed),
                typed_matches=len(typed & punctuation_positions(target, True)),
                private=private_codes(prediction), prompt=result['prompt_tokens'],
                generated=result['completion_tokens'], seconds=round(result['batch_seconds'], 6),
                output_sha256=digest(prediction))


def f1(matches, predicted, expected):
    if not 0 <= matches <= min(predicted, expected):
        raise ValueError('Invalid number of matching marks')
    return 2 * matches / (predicted + expected) if predicted + expected else 1.0


def metrics(row, group):
    r = row['results'][group]
    counts = [row['boundaries'], row['typed'], r['edits'], r['boundaries'], r['typed'],
              r['matches'], r['typed_matches']]
    if any(type(x) is not int or x < 0 for x in counts) or row['length'] <= 0:
        raise ValueError('Invalid metric counts')
    kept = r['edits'] == 0
    if group in CONSTRAINED and (not kept or row['private'] != r['private']):
        raise ValueError(f"Original text changed in {row['id']}/{group}")
    boundary = f1(r['matches'], r['boundaries'], row['boundaries'])
    typed = f1(r['typed_matches'], r['typed'], row['typed'])
    return dict(score=boundary if kept else 0.0, boundary_f1=boundary,
                typed_f1=typed if kept else 0.0, preserved=int(kept),
                cer=r['edits']/row['length'], seconds=r['seconds'], prompt=r['prompt'])


def validate(rows, protocol):
    if [r['id'] for r in rows] != protocol['ids'] or len(set(protocol['ids'])) != 180:
        raise ValueError('Missing, duplicate or reordered passage')
    if Counter(r['suite'] for r in rows) != {'bench': 90, 'ood': 90}:
        raise ValueError('Expected 90 bench and 90 OOD passages')
    if {r['id']: r['private'] for r in rows if r['private']} != protocol['private_use']:
        raise ValueError('Private-use set differs')
    for row in rows:
        if set(row['results']) != set(GROUPS):
            raise ValueError('Missing or unknown comparison group')
        for g in GROUPS:
            metrics(row, g)


def paired_change(deltas):
    # Same integer order-statistic indices as in the original paired run.
    rng = random.Random(24)
    n = len(deltas)
    boot = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(10000))
    return statistics.fmean(deltas), boot[250], boot[9749]


def report(rows, protocol):
    validate(rows, protocol)
    scores = {}
    for suite in ('all', 'bench', 'ood'):
        group_values = {}
        selected = [r for r in rows if suite == 'all' or r['suite'] == suite]
        for g in GROUPS:
            values = {r['id']: metrics(r, g) for r in selected}
            group_values[g] = {k: x['score'] for k, x in values.items()}
            means = {m: statistics.fmean(x[m] for x in values.values()) for m in next(iter(values.values()))}
            scores[suite, g] = means
            print(f"{suite:5} {g} n={len(selected)} strict={means['score']:.4f} "
                  f"boundary={means['boundary_f1']:.4f} typed={means['typed_f1']:.4f} "
                  f"kept={means['preserved']:.2%} CER={means['cer']:.3%} "
                  f"seconds={means['seconds']:.2f} prompt={means['prompt']:.1f}")
        if suite == 'all':
            ids = sorted(group_values['A'])
            comparisons = {f'{a}-{b}': [group_values[a][k] - group_values[b][k] for k in ids]
                           for a, b in PAIRS}
            comparisons['(D-C)-(B-A)'] = [x-y for x, y in zip(comparisons['D-C'], comparisons['B-A'])]
            for name, values in comparisons.items():
                delta, lo, hi = paired_change(values)
                print(f"{name} strict delta {delta:+.4f} CI [{lo:+.4f}, {hi:+.4f}]")
    return scores


def replay(rows, protocol, args):
    from classical.native import NativeEngine
    validate(rows, protocol)
    path = ROOT / 'data' / 'prepared' / 'test.jsonl'
    if file_digest(path) != protocol['test_sha256']:
        raise ValueError('Different local evaluation file')
    selected = [r for r in rows if not args.private_only or r['private']]
    ids = {r['id'] for r in selected}
    items = {item['id']: item for item in read_jsonl(path) if item['id'] in ids}
    fewshot = json.loads((FOLDER.parent / 'base-q8-two-shot-selection.json').read_text(encoding='utf8'))['fewshot']
    if fewshot['ids'] != protocol['example_ids']:
        raise ValueError('Different few-shot examples')
    engine = NativeEngine(args.port)
    groups = 'ABE' if args.model == 'base' else 'CD'
    if engine.model_name != protocol['groups'][groups[0]][0]:
        raise ValueError('Start the corresponding Q8 model before replay')
    for group in groups:
        engine.constrain = group in CONSTRAINED
        if engine.fingerprint() != protocol['fingerprints'][group]:
            raise ValueError('Model, native backend or grammar policy differs')
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    matched = 0
    total = 0
    with args.output.open('x', encoding='utf8') as f:
        for row in selected:
            item = items[row['id']]
            if passage(item) != {k: v for k, v in row.items() if k != 'results'}:
                raise ValueError('Source or reference changed')
            i = protocol['ids'].index(item['id']) % len(groups)
            for group in groups[i:] + groups[:i]:
                engine.constrain = group in CONSTRAINED
                prompt = fewshot['instruction'] if group == 'E' else INSTRUCTIONS['punctuate']
                request = dict(task='punctuate', input=item['input'], instruction=prompt)
                if digest(messages(dict(request, input=''))) != protocol['prompt_sha256'][group]:
                    raise ValueError('Prompt template differs')
                output = engine.generate_reader(request, max_new_tokens=512)
                values = measure(item, output, group)
                same = values['output_sha256'] == row['results'][group]['output_sha256']
                matched += int(same)
                total += 1
                print(json.dumps(dict(id=row['id'], group=group, same_output=same, metrics=values),
                                 ensure_ascii=False), file=f, flush=True)
                print(row['id'], group, 'identical' if same else 'different', flush=True)
    print(f'{matched}/{total} identical generations')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model', choices=('base', 'tuned'), help='With a local server, replay this model')
    cli.add_argument('--port', type=int, default=11436)
    cli.add_argument('--private-only', action='store_true', help='Only replay the five private-use inputs')
    cli.add_argument('--output', type=Path, help='New local JSONL destination for replay')
    args = cli.parse_args()
    protocol = json.loads((FOLDER / 'protocol.json').read_text(encoding='utf8'))
    samples = FOLDER / 'samples.jsonl'
    if hashlib.sha256(samples.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != protocol['sample_sha256']:
        raise ValueError('Published metric data differs from protocol')
    rows = list(read_jsonl(samples))
    if args.model:
        if not args.output:
            cli.error('--model requires --output')
        replay(rows, protocol, args)
    else:
        if args.private_only or args.output:
            cli.error('--private-only and --output require --model')
        report(rows, protocol)
