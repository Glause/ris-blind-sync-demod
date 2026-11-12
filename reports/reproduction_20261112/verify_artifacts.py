"""Independent audit of retained signals, training features, metrics and manifests."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from ris_blind_sync import SimulationConfig, generate_synthetic_case
from ris_blind_sync.learning.features import build_iq_context
from ris_blind_sync.solver.core import best_phase_acc
from ris_blind_sync.evaluation.metrics import paired_bootstrap_difference


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    training = ROOT / 'checkpoints/cnn_record_split_seed0_training'
    train_report = json.loads((training / 'summary.json').read_text())
    checkpoint = ROOT / 'checkpoints/cnn_record_split_seed0.pth'
    assert sha(checkpoint) == train_report['checkpoint_sha256']
    assert sha(training / 'dataset.npz') == train_report['dataset_sha256']
    identities = json.loads((training / 'records.json').read_text())
    with np.load(training / 'dataset.npz') as dataset:
        features, labels = dataset['features'], dataset['labels']
        train_ids, validation_ids = dataset['train_record_ids'], dataset['validation_record_ids']
        assert len(train_ids) == 2040 and len(validation_ids) == 360
        assert set(train_ids).isdisjoint(validation_ids)
        assert set(train_ids) | set(validation_ids) == set(range(2400))
        for i, row in enumerate(identities):
            assert row['seed'] == 20000 + i
            assert (row['partition'] == 'train') == (i in train_ids)
            case = generate_synthetic_case(SimulationConfig(snr_db=row['snr'], seed=row['seed']))
            for view, center in enumerate(row['centers']):
                np.testing.assert_array_equal(features[i, view], build_iq_context(case['y'], case['x'], center))
                assert labels[i, view] == np.clip(case['n_delay_true_1based'] - 1 - center, -8, 8) + 8
    path = ROOT / 'results/reproduction_20261112/evaluation.json'
    data = json.loads(path.read_text())
    assert data['checkpoint_sha256'] == sha(checkpoint)
    assert len(data['records']) == 1200
    assert data['seed_start'] == 9999 and data['seed_end'] == 10198
    assert set(r['seed'] for r in data['records']).isdisjoint(row['seed'] for row in identities)
    assert sha(path.with_suffix('.signals.npz')) == data['signal_archive_sha256']
    with np.load(path.with_suffix('.signals.npz')) as archive:
        signals = {key: archive[key] for key in archive.files}
        for i, row in enumerate(data['records']):
            case = generate_synthetic_case(SimulationConfig(snr_db=row['snr'], seed=row['seed']))
            for key, source in (('y', 'y'), ('x', 'x'), ('truth', 'm_true')):
                np.testing.assert_array_equal(signals[key][i], case[source])
            assert row['sample_sha256'] == hashlib.sha256(case['y'].tobytes() + case['x'].tobytes() + case['m_true'].tobytes()).hexdigest()
            assert row['k_true'] == case['n_delay_true_1based'] - 1
            assert row['k_cnn'] == np.clip(row['k_math'] + row['delta'], 0, 2880)
            for method in ('math', 'cnn'):
                accuracy, _ = best_phase_acc(signals[f'm_{method}'][i], case['m_true'])
                assert accuracy == row[f'acc_{method}']
    for snr in data['snrs']:
        rows = [r for r in data['records'] if r['snr'] == snr]
        assert len(rows) == 200 and [r['seed'] for r in rows] == list(range(9999, 10199))
        summary = data['per_snr'][str(snr)]
        for method in ('math', 'cnn'):
            error = np.asarray([abs(r[f'k_{method}'] - r['k_true']) for r in rows])
            accuracy = np.asarray([r[f'acc_{method}'] for r in rows])
            np.testing.assert_allclose([error.mean(), 100 * (error == 0).mean(), accuracy.mean(), accuracy[error == 0].mean()],
                [summary[method][key] for key in ('delay_mae', 'hit_rate_percent', 'modulation_accuracy_percent', 'conditional_accuracy_percent')])
        independent = paired_bootstrap_difference([r['acc_math'] for r in rows], [r['acc_cnn'] for r in rows])
        np.testing.assert_allclose(independent['ci95'], summary['paired_difference']['modulation_accuracy_percent']['ci95'])
    seed_delta = np.asarray([np.mean([r['acc_cnn'] - r['acc_math'] for r in data['records'] if r['seed'] == seed]) for seed in range(9999, 10199)])
    independent = paired_bootstrap_difference(np.zeros(200), seed_delta)
    np.testing.assert_allclose(independent['ci95'], data['pooled']['paired_difference']['modulation_accuracy_percent']['ci95'])
    manuscript = ROOT / 'manuscript/IEEE_TAES_regular_template_latex'
    figure_manifest = json.loads((manuscript / 'figures/manifest.json').read_text())
    assert figure_manifest['results_sha256'] == sha(path)
    for name, info in figure_manifest['figures'].items():
        for suffix, digest in info['artifacts'].items():
            assert sha(manuscript / f'figures/{name}.{suffix}') == digest
    report = {'passed': True, 'training_records': 2400, 'features_reconstructed': 4800,
              'test_records_regenerated': 1200, 'symbol_estimates_checked': 2400,
              'per_snr_metrics_and_accuracy_intervals_checked': 6,
              'pooled_seed_cluster_accuracy_interval_checked': True,
              'figure_hashes_checked': 9}
    output = Path(__file__).with_name('artifact_validation.json')
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
