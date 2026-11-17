"""Read-only independent checks on saved outputs; no inference or selection."""
import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from .campaign_support import verify_code, write


def inspect_record(job):
    root, stem = job
    root = Path(root)
    with np.load(root/'cases'/f'{stem}.npz') as a:
        y, x, truth, k0 = a['y'], a['x'], a['truth'], int(a['k_true'])
    M, L = len(x), len(y)-len(x)+1
    worst = dict(objective=0., gain=0., accuracy=0.)
    count = 0
    scans = 0
    for group in ['base', 'independent']:
        d = json.loads((root/group/f'{stem}.json').read_text())
        with np.load(root/group/f'{stem}.npz') as states:
            for r in d['rows']:
                if group == 'base':
                    tag = r['method'].replace(':', '_').replace('/', '_')
                    h = np.array([1, 1j, -1, -1j])[states[tag]]
                else:
                    pre = {'GA': f"GA_{r['optimizer_seed']}",
                           'AM-DP': f"AMDP_{r['optimizer_seed']}",
                           'Full-delay EXPP-I': 'FullEXPP',
                           'Trust-constr fixed window': 'Trust',
                           'LS-EXPP-I fixed window': 'LS_fixed'}[r['method']]
                    tag = pre+'_'+r['budget']
                    h = states[tag]
                if not r['feasible_output']:
                    assert len(h) == 0 and r['k'] is None
                    assert r['hit'] == r['accuracy'] == 0 and r['objective'] is None
                    continue
                assert h.shape == (M,) and np.isin(h, [1, 1j, -1, -1j]).all()
                k = r['k']; assert isinstance(k, int) and 0 <= k < L
                t = x*h
                g = np.vdot(t, y[k:k+M])/np.vdot(t, t).real
                residual = y.copy(); residual[k:k+M] -= g*t
                obj = .5*np.vdot(residual, residual).real+3*np.sum(abs(np.diff(h))**2)
                acc = max(np.mean(abs(q*h-truth) < 1e-3)*100 for q in [1, 1j, -1, -1j])
                eg = abs(g-complex(*r['gain'])); eo = abs(obj-r['objective']); ea = abs(acc-r['accuracy'])
                worst = {key: max(worst[key], v) for key, v in [('objective', eo), ('gain', eg), ('accuracy', ea)]}
                assert eo <= 1e-8*max(1., abs(obj)) and eg < 1e-10 and ea < 1e-9
                assert r['delay_error'] == k-k0 and r['hit'] == (k == k0)
                if 'visited' in r:
                    v = r['visited']; scans += 1
                    assert 0 <= v <= L and abs(r['coverage']-v/L) < 1e-12
                    assert r['complete_scan'] == (v == L)
                    if r['budget'] == 'natural': assert v == L
                    vals = states[tag+'_window_objectives']
                    assert np.isfinite(vals).sum() == v
                    traj = states[tag+'_trajectory']
                    if len(traj) > 1: assert np.all(np.diff(traj[:, 1]) <= 1e-8)
                    cond = states[tag+'_window_conditional_trajectories']
                    diffs = np.diff(cond, axis=-1)
                    assert np.all(diffs[np.isfinite(diffs)] <= 1e-7)
                count += 1
            if group == 'independent':
                for name, trace in d['traces'].items():
                    if name.startswith('GA_'):
                        hist = np.asarray(trace['best_objective_history'])
                        if len(hist) > 1:
                            # Saved GA entries contain objective values, possibly paired with work.
                            values = hist if hist.ndim == 1 else hist[:, -1]
                            assert np.all(np.diff(values) <= 1e-7)
    return dict(worst=worst, checked=count, scans=scans)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--folder', required=True)
    p.add_argument('--baseline', required=True); p.add_argument('--workers', type=int, default=8)
    a = p.parse_args(); root = Path(a.folder)
    lock = json.loads((root/'locked_config.json').read_text()); verify_code(lock)
    baseline = json.loads(Path(a.baseline).read_text())
    changed = []
    for path, digest in baseline['files'].items():
        if not Path(path).is_file() or hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            changed.append(path)
    assert all(path.startswith('research/taes_baseline_redesign/') for path in changed), changed
    refs = {}
    for ref, original in baseline['refs'].items():
        v = subprocess.run(['git', 'rev-parse', '--verify', ref], capture_output=True, text=True)
        refs[ref] = v.stdout.strip() if v.returncode == 0 else None
        assert refs[ref] == original, (ref, refs[ref], original)
    for checkpoint in lock['checkpoints']:
        assert hashlib.sha256(Path(checkpoint['path']).read_bytes()).hexdigest() == checkpoint['sha256']
    stems = sorted(p.stem for p in (root/'cases').glob('*.npz'))
    assert len(stems) == 2400
    results = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(inspect_record, [(str(root), stem) for stem in stems], chunksize=2):
            results.append(r)
            if len(results) % 200 == 0: print('read-only audit', len(results), '/ 2400', flush=True)
    write(root/'analysis/postexecution_audit.json', dict(
        scope='independent reconstruction from retained hard sequences, not solver reruns',
        checked_signal_observations=len(results), checked_feasible_results=sum(r['checked'] for r in results),
        checked_scans=sum(r['scans'] for r in results),
        max_errors={k: max(r['worst'][k] for r in results) for k in ['objective', 'gain', 'accuracy']},
        frozen_code_hashes_verified=True, baseline_files=len(baseline['files']), changed_baseline_files=changed,
        protected_refs=refs, checkpoint_hashes_verified=True,
        complete_scan_counts_and_conditional_monotonicity_verified=True))


if __name__ == '__main__': main()
