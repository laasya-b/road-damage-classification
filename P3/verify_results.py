"""Audit committed P3 development evidence without images, checkpoints, or training."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

CLASSES = ['D00', 'D10', 'D20', 'D40']
ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, name):
    require(bool(np.allclose(actual, expected, rtol=0, atol=1e-9)), f'Mismatch: {name}')


def verify(root=ROOT):
    root = Path(root)
    results = root / 'P3/results'
    summary = json.loads((results / 'summary.json').read_text())
    provenance = summary['provenance']
    for filename, key in [('P1/splits.csv', 'split_sha256'),
                          ('P2/train_baseline.py', 'trainer_sha256')]:
        require(hashlib.sha256((root / filename).read_bytes()).hexdigest() == provenance[key],
                f'Historical hash differs: {filename}')
    splits = pd.read_csv(root / 'P1/splits.csv')
    require(not splits.path.duplicated().any(), 'Duplicate split paths')
    require(splits.groupby('photo_id')['split'].nunique().max() == 1, 'Source-photo leakage')
    require(splits['split'].value_counts().to_dict() == provenance['counts'], 'Split counts differ')
    dev = splits.loc[splits['split'].eq('dev')].reset_index(drop=True)
    logits = pd.read_csv(results / 'selected_dev_logits.csv')
    require(logits[['path', 'label', 'country', 'photo_id']].equals(
        dev[['path', 'label', 'country', 'photo_id']]), 'Selected rows differ from dev split')
    values = logits[[f'logit_{c}' for c in CLASSES]].to_numpy()
    require(np.isfinite(values).all(), 'Nonfinite logits')
    predicted = np.array(CLASSES)[values.argmax(axis=1)]
    require(np.array_equal(predicted, logits.pred), 'Predictions differ from logit argmax')
    selected = json.loads((results / 'selected_dev_metrics.json').read_text())
    paired = pd.read_csv(results / 'paired_dev_predictions.csv')
    require(paired[['path', 'label', 'country']].equals(dev[['path', 'label', 'country']]),
            'Paired rows differ from dev split')
    selection = summary['selection']
    require(selection['seed'] == summary['seeds'][0], 'Handoff is not first prespecified seed')
    require(np.array_equal(paired[f"{selection['variant']}_pred"], predicted),
            'Selected and paired predictions differ')
    comparison = pd.read_csv(results / 'comparison.csv')
    expected = {(v, s) for v in ['frozen', 'layer4'] for s in summary['seeds']}
    require(len(comparison) == len(expected) and set(zip(comparison.variant, comparison.seed)) == expected,
            'Incomplete or duplicate paired runs')
    for variant in ['frozen', 'layer4']:
        part = comparison.loc[comparison.variant.eq(variant)]
        for metric, aggregate in summary['variants'][variant].items():
            close(part[metric].mean(), aggregate['mean'], f'{variant} {metric} mean')
            close(part[metric].std(ddof=1), aggregate['sample_std'], f'{variant} {metric} std')
    delta_table = pd.read_csv(results / 'paired_deltas.csv').set_index('seed')
    require(set(delta_table.index) == set(summary['seeds']) and delta_table.index.is_unique,
            'Paired delta seeds differ')
    for metric, aggregate in summary['paired_deltas'].items():
        pivot = comparison.pivot(index='seed', columns='variant', values=metric)
        delta = pivot.layer4 - pivot.frozen
        close(delta, delta_table.loc[delta.index, metric], f'{metric} paired deltas')
        close(delta.mean(), aggregate['mean'], f'{metric} delta mean')
        close(delta.std(ddof=1), aggregate['sample_std'], f'{metric} delta std')
    winner = max(['frozen', 'layer4'], key=lambda v: summary['variants'][v]['macro_f1']['mean'])
    require(selection['variant'] == winner, 'Architecture selection differs')
    for variant in ['frozen', 'layer4']:
        pred = paired[f'{variant}_pred']
        require(pred.isin(CLASSES).all(), 'Unknown predicted class')
        row = comparison.loc[comparison.variant.eq(variant) & comparison.seed.eq(selection['seed'])].iloc[0]
        scores = {'macro_f1': f1_score(dev.label, pred, labels=CLASSES, average='macro'),
                  'accuracy': accuracy_score(dev.label, pred)}
        recalls = recall_score(dev.label, pred, labels=CLASSES, average=None, zero_division=0)
        scores.update({f'recall_{c}': float(r) for c, r in zip(CLASSES, recalls)})
        scores['d40_recall'] = float(recalls[-1])
        for country in dev.country.unique():
            mask = dev.country.eq(country)
            scores[f'f1_{country}'] = f1_score(dev.label[mask], pred[mask], labels=CLASSES,
                                               average='macro', zero_division=0)
        for name, value in scores.items():
            close(value, row[name], f'{variant} seed {selection["seed"]} {name}')
        if variant == selection['variant']:
            close(scores['macro_f1'], selected['macro_f1'], 'selected macro F1')
            close(scores['accuracy'], selected['accuracy'], 'selected accuracy')
            close(scores['d40_recall'], selected['d40_recall'], 'selected D40 recall')
            for c in CLASSES:
                close(scores[f'recall_{c}'], selected['recall_per_class'][c], f'selected {c} recall')
            for country in dev.country.unique():
                close(scores[f'f1_{country}'], selected['f1_per_country'][country], f'selected {country} F1')
            close(confusion_matrix(dev.label, pred, labels=CLASSES), selected['confusion_matrix'],
                  'selected confusion matrix')
    frozen_correct = paired.frozen_pred.eq(dev.label)
    tuned_correct = paired.layer4_pred.eq(dev.label)
    status = np.select([frozen_correct & tuned_correct, ~frozen_correct & tuned_correct,
                        frozen_correct & ~tuned_correct],
                       ['both_correct', 'corrected', 'regressed'], default='both_wrong')
    require(np.array_equal(status, paired.status), 'Error transition statuses differ')
    for c in CLASSES:
        for name, mask in [('corrected', ~frozen_correct & tuned_correct),
                           ('regressed', frozen_correct & ~tuned_correct)]:
            close(int((dev.label.eq(c) & mask).sum()), summary['error_transitions'][c][name],
                  f'{c} {name}')
    require(selection['test_evaluated'] is False and provenance['test_evaluated'] is False,
            'P3 evidence includes a test evaluation')
    return {'status': 'passed', 'dev_rows_checked': len(dev), 'aggregate_runs_checked': len(comparison),
            'prediction_runs_recomputed': [f'{v}_seed{selection["seed"]}' for v in ['frozen', 'layer4']],
            'selected_macro_f1': selected['macro_f1'],
            'mean_macro_f1_gain_points': 100 * summary['paired_deltas']['macro_f1']['mean'],
            'corrected': int((~frozen_correct & tuned_correct).sum()),
            'regressed': int((frozen_correct & ~tuned_correct).sum()),
            'test_images_loaded': False, 'training_performed': False,
            'limitations': ['Other seeds checked from aggregate CSV only; raw logits are not committed.',
                            'Checkpoints, frozen tensor integrity and best epochs were not reverified locally.'],
            'environment': {'python': platform.python_version(), **{
                p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'scikit-learn']}}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, help='Optional JSON receipt; historical records stay unchanged')
    args = parser.parse_args()
    receipt = verify(args.root)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))
