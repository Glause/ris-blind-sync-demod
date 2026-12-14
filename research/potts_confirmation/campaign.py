"""Fresh-seed confirmation campaign for the Potts/DP receiver (parameter-free).

Blocks:
  main     : 200 fresh seeds x 7 SNR x 2 gain modes; MF, STCI+DP, TV-DP, EXPP-I, Proposed, Full-delay
  hmm      : extension comparison (fixed-p oracle vs Baum-Welch adaptive), random phase, low SNR
  abl_prior: same pipeline, three priors (fixed-beta oracle / adaptive / quadratic)
  abl_search: P in {1,16,256}, H=0 variants
  abl_align: known-delay demodulation only (isolates inner solver + prior)
  invar    : hold {10,20,40} at fs=4B and physical hold 0.5us at fs=8B, frozen receivers
Outputs: results/potts_confirmation/records.jsonl + summary.json (+ bootstrap CIs)
"""
import os, sys, json, time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'sandbox' / 'dev'))
from common import case, acc, Q, best_phase_acc, build_sliding_matrix, stci_coarse, ls_expp_i, m_sign_init, hard_quantize, solve_joint, TAES_FINAL_PRESET
from recv import noise_var
from potts import potts_viterbi
from adaptive import rx, mm_bcd, init_grid, gen_fs, R_profiled
from tvdp import tv_rx, tv_bcd, tv_cost, tv_viterbi
from hmm_bw import hmm_rx
import hmm

OUT = ROOT / 'results' / 'potts_confirmation'
SEED0 = 3_000_000
SEED_INV = 3_100_000
SNRS = [-6, -4, -2, 0, 2, 4, 6]


def make_case(t):
    if t.get('fs', 4) == 4:
        c = case(t['seed'], t['snr'], t['gain'] == 'random_phase', t.get('fmod', 1e6))
        return c['y'], c['x'], c['k0'], c['m_true']
    c = gen_fs(t['seed'], t['snr'], fs_factor=t['fs'], hold_us=t.get('hold_us', 0.5),
               random_phase=(t['gain'] == 'random_phase'))
    return c['y'], c['x'], c['k0'], c['m_true']


def run_method(name, y, x, k0, m_true, *, return_estimate=False):
    t0 = time.perf_counter()
    M = len(x)
    if name == 'mf':
        Y = build_sliding_matrix(y, M)
        v = np.abs(Y.conj().T @ x) ** 2
        k, m = int(np.argmax(v)), None
    elif name == 'stci_dp':
        Y = build_sliding_matrix(y, M)
        k = stci_coarse(Y, x)
        Z = (y[k:k + M] * np.conj(x))[None, :] / np.sqrt(noise_var(y))
        S, _ = mm_bcd(Z, init_grid(Z, 4.0), rounds=8)
        m = Q[S[0]]
    elif name == 'tv':
        k, m = tv_rx(y, x, alpha=6.0)
    elif name == 'expp':
        r = solve_joint(y, x, **TAES_FINAL_PRESET)
        k, m = r['k_est'], r['m_est_hard']
    elif name == 'prop':
        k, m = rx(y, x, adaptive=True)
    elif name == 'fix43':
        k, m = rx(y, x, adaptive=False, beta=4.3)
    elif name == 'fix51':
        k, m = rx(y, x, adaptive=False, beta=5.1)
    elif name == 'full':
        k, m = rx(y, x, adaptive=True, P=10 ** 9)
    elif name == 'hmm_fix':
        k, m = hmm_rx(y, x, adaptive=False, p0=0.0375)
    elif name == 'hmm_bw':
        k, m = hmm_rx(y, x, adaptive=True, p0=0.05)
    elif name.startswith('P'):
        P = int(name[1:].split('H')[0]); H = int(name.split('H')[1])
        k, m = rx(y, x, adaptive=True, P=P, H=H)
    elif name.startswith('align_'):
        k = k0
        Z = (y[k0:k0 + M] * np.conj(x))[None, :] / np.sqrt(noise_var(y))
        sub = name[6:]
        if sub == 'expp':
            me, _ = ls_expp_i(y[k0:k0 + M], x, m_sign_init(y[k0:k0 + M], x), 6., 2, 60)
            m = hard_quantize(me)
        elif sub == 'prop':
            S, _ = mm_bcd(Z, init_grid(Z, 4.0), rounds=8); m = Q[S[0]]
        elif sub == 'tv':
            mag = np.sqrt(max(np.mean(np.abs(Z) ** 2) - 1, 1e-3))
            bestS, bestc = None, np.inf
            for t in range(4):
                g0 = np.array([mag * np.exp(1j * np.pi / 2 * t / 4)])
                S0, _ = tv_viterbi(Z, g0, 6.0)
                c0 = tv_cost(Z, S0, 6.0)[0]
                if c0 < bestc:
                    bestS, bestc = S0, c0
            S, _ = tv_bcd(Z, bestS, 6.0, rounds=8); m = Q[S[0]]
        elif sub == 'hmm_fix':
            g = hmm.screen_phase_grid(Z, 0.0375, 4)[1]
            _, _, post = hmm.em_gain(Z, g, 0.0375, 6)
            m = Q[np.argmax(post[0], 1)]
        elif sub == 'hmm_bw':
            from hmm_bw import bw_em_single
            g = hmm.screen_phase_grid(Z, 0.05, 4)[1]
            _, _, _, post = bw_em_single(Z, g, 0.05, 6)
            m = Q[np.argmax(post[0], 1)]
    dt = time.perf_counter() - t0
    a = None if m is None else best_phase_acc(m, m_true)[0]
    metrics = dict(hit=bool(k == k0), mae=int(abs(k - k0)), acc=a, time_ms=dt * 1e3)
    return (metrics, k, m) if return_estimate else metrics


def worker(t):
    y, x, k0, m_true = make_case(t)
    rows = []
    for name in t['methods']:
        r = run_method(name, y, x, k0, m_true)
        r.update(block=t['block'], seed=t['seed'], snr=t['snr'], gain=t['gain'],
                 hold=t.get('hold', 20), fs=t.get('fs', 4), method=name)
        rows.append(r)
    return rows


def build_tasks():
    tasks = []
    for gain in ('random_phase', 'positive_real'):
        for snr in SNRS:
            for s in range(200):
                tasks.append(dict(block='main', seed=SEED0 + s, snr=snr, gain=gain,
                                  methods=['mf', 'stci_dp', 'tv', 'expp', 'prop', 'full']))
    for snr in (-6, -4, -2):
        for s in range(200):
            tasks.append(dict(block='hmm', seed=SEED0 + s, snr=snr, gain='random_phase',
                              methods=['hmm_fix', 'hmm_bw']))
    for snr in (-6, -4, -2):
        for s in range(100):
            tasks.append(dict(block='abl_prior', seed=SEED0 + s, snr=snr, gain='random_phase',
                              methods=['fix43']))
    for snr in (-4, -2):
        for s in range(100):
            tasks.append(dict(block='abl_search', seed=SEED0 + s, snr=snr, gain='random_phase',
                              methods=['P1H2', 'P16H2', 'P256H2', 'P64H0']))
    for snr in (-6, -4, -2, 0):
        for s in range(100):
            tasks.append(dict(block='abl_align', seed=SEED0 + s, snr=snr, gain='random_phase',
                              methods=['align_expp', 'align_prop', 'align_tv', 'align_hmm_fix', 'align_hmm_bw']))
    for hold, fmod in ((10, 2e6), (20, 1e6), (40, 0.5e6)):
        for snr in (-6, -4, -2, 0):
            for s in range(100):
                tasks.append(dict(block='invar', seed=SEED_INV + s, snr=snr, gain='random_phase',
                                  hold=hold, fmod=fmod, methods=['expp', 'fix43', 'prop']))
    for snr in (-6, -4, -2, 0):
        for s in range(100):
            tasks.append(dict(block='invar', seed=SEED_INV + s, snr=snr, gain='random_phase',
                              hold=40, fs=8, hold_us=0.5, methods=['expp', 'fix43', 'fix51', 'prop']))
    return tasks


def summarize(rows):
    import collections
    groups = collections.defaultdict(list)
    for r in rows:
        key = (r['block'], r['fs'], r['hold'], r['gain'], r['snr'], r['method'])
        groups[key].append(r)
    rng = np.random.default_rng(42)
    out = []
    for key, rs in sorted(groups.items()):
        seeds = sorted({r['seed'] for r in rs})
        by_seed = {s: r for r in rs for s in [r['seed']]}
        hit = np.array([by_seed[s]['hit'] for s in seeds], float)
        mae = np.array([by_seed[s]['mae'] for s in seeds], float)
        accs = [by_seed[s]['acc'] for s in seeds]
        has_acc = all(a is not None for a in accs)
        accv = np.array(accs, float) if has_acc else None
        tm = np.array([by_seed[s]['time_ms'] for s in seeds], float)
        n = len(seeds)
        idx = rng.integers(0, n, size=(2000, n))
        def ci(v):
            bs = v[idx].mean(1)
            return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        rec = dict(block=key[0], fs=key[1], hold=key[2], gain=key[3], snr=key[4], method=key[5],
                   n=n, hit=hit.mean(), hit_ci=ci(hit), mae=mae.mean(), mae_ci=ci(mae),
                   time_ms=tm.mean())
        if has_acc:
            rec.update(acc=accv.mean(), acc_ci=ci(accv))
        out.append(rec)
    return out


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks()
    print(f'Total tasks: {len(tasks)}', flush=True)
    rows = []
    t0 = time.perf_counter()
    with open(OUT / 'records.jsonl', 'w') as f, ProcessPoolExecutor(max_workers=8) as ex:
        for i, rr in enumerate(ex.map(worker, tasks, chunksize=4)):
            rows.extend(rr)
            for r in rr:
                f.write(json.dumps(r) + '\n')
            if (i + 1) % 200 == 0:
                f.flush()
                print(f'{i+1}/{len(tasks)} tasks, {time.perf_counter()-t0:.0f}s', flush=True)
    summary = summarize(rows)
    with open(OUT / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=1)
    print('DONE. summary.json written.', flush=True)
    for r in summary:
        if r['block'] == 'main' and r['gain'] == 'random_phase':
            a = f"{r['acc']:5.1f}" if 'acc' in r else '  -- '
            print(f"main rp snr{r['snr']:+d} {r['method']:8s} hit {100*r['hit']:5.1f} acc {a} t {r['time_ms']:6.0f}ms", flush=True)
