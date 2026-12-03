from recv import *
out = {}
for snr in SNRS:
    for s in range(NS):
        c = case(DEV_SEED0 + s, snr, random_phase=True)
        y, x, m0, k0 = c['y'], c['x'], c['m_true'], c['k0']
        res = {}
        t = time.perf_counter(); k, m, W, _ = v_screen_polish(y, x, BETA); res['screen+polish'] = (k, m, time.perf_counter() - t)
        t = time.perf_counter(); k, m = v_screen_expp(y, x, BETA); res['screen+polish+EXPPloc'] = (k, m, time.perf_counter() - t)
        # diagnostic: Potts cost at truth vs returned
        _, _, cost, top = screen(y, x, BETA, 32)
        z0 = W[k0:k0 + 1]; s0 = np.argmin(np.abs(m0[:, None] * np.exp(0j) - Q[None, :]), axis=1)[None].astype(np.int8)
        c_true = profiled_cost(z0, s0, BETA)[0]
        kh, mh, _ = res['screen+polish+EXPPloc']
        sh = np.argmin(np.abs(mh[:, None] - Q[None, :]), axis=1)[None].astype(np.int8)
        c_hat = profiled_cost(W[kh:kh + 1], sh, BETA)[0]
        res_diag = (k0 in top, c_true < c_hat - 1e-9)
        for name, (kk, mm, tt) in res.items():
            out.setdefault((snr, name), []).append((kk == k0, abs(kk - k0), acc(mm, m0), tt))
        out.setdefault((snr, 'diag'), []).append(res_diag + (kh == k0,))
    for name in ('screen+polish', 'screen+polish+EXPPloc'):
        a = np.array(out[(snr, name)], float)
        print(f'SNR {snr:+.0f} {name:22s} hit {100*a[:,0].mean():5.1f} MAE {a[:,1].mean():6.2f} acc {a[:,2].mean():6.2f} t {a[:,3].mean()*1e3:7.1f} ms', flush=True)
    d = np.array(out[(snr, 'diag')])
    miss = ~d[:, 2]
    print(f'   misses {miss.sum()}: k0 in screen top32 {d[miss,0].sum()}, truth has lower cost (search failure) {d[miss,1].sum()}')
