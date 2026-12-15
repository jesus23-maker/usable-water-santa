"""JoH paper – Step 2. Sediment-constrained usable supply (phi) for two users of the Santa River, compound ENSO × deglaciation
scenarios and variance-based (Sobol) attribution of uncertainty / value of information.
Users: (i) Cañón del Pato hydropower intake at La Balsa (264.4 MW, six Pelton units; design flow 48 -> 72 m3/s after the 1999
expansion); (ii) lower-Santa irrigation and drinking-water intakes (Chavimochic 105 m3/s + Chinecas 35 m3/s) at Condorcerro.
phi = usable / divertible volume, where divertible = min(max(Q - Qeco, 0), cap) and usable additionally requires SSC <= theta."""
import os
import numpy as np, pandas as pd, json, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import b1_hindcast as H
from SALib.sample import saltelli
from SALib.analyze import sobol
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
R, F = H.R, H.F; hy = H.hy; mon = H.mon; years = np.unique(hy); i98 = years == 1998
DRY = (mon >= 5) & (mon <= 10)
def phi_run(st, theta, cap, qeco, d_dry=0., k_a=1., b=None, sigm=None, rho=None, rng=None):
    q = H.Q[st] * np.where(DRY, 1 - d_dry, 1.)
    C = H.ssc_series(st, q=q, rng=rng, rho=H.RHO if rho is None else rho, sig_mult=sigm, a_mult=k_a, b=b)
    take = np.clip(q - qeco, 0, cap); ok = C <= theta
    pot = pd.Series(take).groupby(hy).sum().values; use = pd.Series(take * ok).groupby(hy).sum().values
    clos = pd.Series((~ok) & (take > 0)).groupby(hy).sum().values
    return use / pot, clos, (pot - use) * 86400 / 1e6, C   # phi per year, closure days per year, lost volume (hm3) per year
if __name__ == '__main__':
    rng = np.random.default_rng(20261119); out = {}
    # --- (1) phi(theta) curves, central parameters, 200 residual realisations
    TH = np.array([1, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10, 15, 20, 30]); NR = 200
    users = {'Hydropower (La Balsa, 72 m3/s)': ('La Balsa', 72., 10.), 'Hydropower (La Balsa, 48 m3/s)': ('La Balsa', 48., 10.),
             'Irrigation + drinking water (Condorcerro, 140 m3/s)': ('Condorcerro', 140., 15.)}
    scen = {'Baseline': dict(), 'Post-glacier (dry-season Q −30%)': dict(d_dry=0.30), 'Paraglacial supply ×1.5': dict(k_a=1.5),
            'Post-glacier + paraglacial': dict(d_dry=0.30, k_a=1.5)}
    curves = {}
    for un, (st, cap, qe) in users.items():
        for sn, kw in scen.items():
            nor = np.zeros((NR, len(TH))); en = np.zeros((NR, len(TH))); cd = np.zeros((NR, len(TH))); cd98 = np.zeros((NR, len(TH))); lost = np.zeros((NR, len(TH)))
            for k in range(NR):
                q = H.Q[st] * np.where(DRY, 1 - kw.get('d_dry', 0), 1.)
                C = H.ssc_series(st, q=q, rng=rng, a_mult=kw.get('k_a', 1.))
                take = np.clip(q - qe, 0, cap); pot = pd.Series(take).groupby(hy).sum().values
                for j, t in enumerate(TH):
                    ok = C <= t; use = pd.Series(take * ok).groupby(hy).sum().values; p = use / pot
                    cl = pd.Series((~ok) & (take > 0)).groupby(hy).sum().values
                    nor[k, j] = p[~i98].mean(); en[k, j] = p[i98][0]; cd[k, j] = cl[~i98].mean(); cd98[k, j] = cl[i98][0]
                    lost[k, j] = ((pot - use) * 86400 / 1e6)[~i98].mean()
            M = lambda a: dict(p5=np.percentile(a, 5, 0).tolist(), p50=np.median(a, 0).tolist(), p95=np.percentile(a, 95, 0).tolist())
            curves[f'{un}|{sn}'] = dict(phi_normal=M(nor), phi_1998=M(en), closure_days_normal=M(cd), closure_days_1998=M(cd98), lost_hm3_normal=M(lost))
    out['theta'] = TH.tolist(); out['curves'] = curves
    # energy equivalent of lost volume at Cañón del Pato: 264.4 MW / 72 m3/s = 3.67 MW per m3/s (design ratio) -> GWh per hm3
    out['GWh_per_hm3'] = 264.4 / 72 * 1e6 / 3600 / 1e3
    # --- (2) Sobol: hydropower intake at La Balsa
    prob = dict(num_vars=8, names=['theta', 'cap', 'Qeco', 'd_dry', 'k_a', 'b', 'sigm', 'rho'],
                bounds=[[np.log(2.5), np.log(15.)], [48, 72], [5, 15], [0, 0.30], [1.0, 2.0], [2.60, 2.86], [0.3, 1.0], [0.5, 0.9]])
    X = saltelli.sample(prob, 512, calc_second_order=False)
    Y = np.zeros((len(X), 4)); rs = np.random.default_rng(99)
    for i, x in enumerate(X):
        p, cl, lost, _ = phi_run('La Balsa', np.exp(x[0]), x[1], x[2], x[3], x[4], x[5], x[6], x[7], rng=rs)
        Y[i] = [p[~i98].mean(), p[i98][0], cl[~i98].mean(), cl[i98][0]]
    sob = {}
    for j, nm in enumerate(['phi_normal', 'phi_1998', 'closure_days_normal', 'closure_days_1998']):
        S = sobol.analyze(prob, Y[:, j], calc_second_order=False, seed=1)
        sob[nm] = dict(S1=S['S1'].tolist(), ST=S['ST'].tolist(), S1_conf=S['S1_conf'].tolist(), ST_conf=S['ST_conf'].tolist(),
                       mean=float(Y[:, j].mean()), p5=float(np.percentile(Y[:, j], 5)), p95=float(np.percentile(Y[:, j], 95)))
    out['sobol'] = dict(names=prob['names'], bounds=prob['bounds'], N=len(X), res=sob)
    json.dump(out, open(R + 'res_b2_phi.json', 'w'), indent=1)
    c = curves['Hydropower (La Balsa, 72 m3/s)|Baseline']; j5 = list(TH).index(5)
    print('phi normal@5', c['phi_normal']['p50'][j5], 'phi98', c['phi_1998']['p50'][j5], 'cd', c['closure_days_normal']['p50'][j5], c['closure_days_1998']['p50'][j5])
    for nm, s in sob.items(): print(nm, s['mean'], s['p5'], s['p95'], dict(zip(prob['names'], np.round(s['ST'], 2))))
    # --- Figure 3: phi(theta) curves; Figure 4: Sobol
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.9))
    for a_, un in zip(ax[:2], ['Hydropower (La Balsa, 72 m3/s)', 'Irrigation + drinking water (Condorcerro, 140 m3/s)']):
        for sn, col in zip(scen, ['#1b4f72', '#d68910', '#7d3c98', '#c0392b']):
            c = curves[f'{un}|{sn}']
            a_.plot(TH, 100 * np.array(c['phi_normal']['p50']), '-', color=col, lw=1.8, label=f'{sn}, normal years')
            a_.plot(TH, 100 * np.array(c['phi_1998']['p50']), '--', color=col, lw=1.4, label=f'{sn}, 1997–98')
        c = curves[f'{un}|Baseline']; a_.fill_between(TH, 100 * np.array(c['phi_1998']['p5']), 100 * np.array(c['phi_1998']['p95']), color='#aed6f1', alpha=.5)
        a_.axvspan(2.5, 15, color='0.93', zorder=0); a_.set_xscale('log'); a_.set_xticks([1, 2, 5, 10, 20, 30]); a_.set_xticklabels(['1', '2', '5', '10', '20', '30'])
        a_.set_xlabel('Closure threshold θ (g L$^{-1}$)'); a_.set_ylabel('φ, usable / divertible volume (%)'); a_.set_ylim(30, 101)
    ax[0].set_title('(a) Cañón del Pato intake (La Balsa)', fontsize=9.5, fontweight='bold'); ax[1].set_title('(b) Chavimochic + Chinecas (Condorcerro)', fontsize=9.5, fontweight='bold')
    ax[0].legend(fontsize=6.2, loc='lower right', ncol=1)
    s = sob['phi_1998']; s2 = sob['phi_normal']; xx = np.arange(8)
    ax[2].bar(xx - 0.2, s2['ST'], 0.38, yerr=s2['ST_conf'], color='#5dade2', label='φ, normal years (S$_T$)')
    ax[2].bar(xx + 0.2, s['ST'], 0.38, yerr=s['ST_conf'], color='#c0392b', label='φ, 1997–98 (S$_T$)')
    ax[2].set_xticks(xx); ax[2].set_xticklabels(['θ', 'cap', 'Q$_{eco}$', 'Δ$_{dry}$', 'k$_a$', 'b', 'σ×', 'ρ'])
    ax[2].set_ylabel('Total-order Sobol index'); ax[2].legend(fontsize=7); ax[2].set_title('(c) What drives uncertainty in φ', fontsize=9.5, fontweight='bold')
    plt.tight_layout(); plt.savefig(F + 'fig3_phi_sobol.png', dpi=300); plt.close()
