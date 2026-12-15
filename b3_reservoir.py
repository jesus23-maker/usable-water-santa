"""JoH paper – Step 3. Fill-and-draw (batch) sedimentation of the San Diego off-channel daily-regulation reservoir versus Brune.
Design (Egenor, 1999): 500 000 + 100 000 m3; intake 9.5 m3/s filling in 16 h, release in 8 h; operated May–October.
Inflow SSC: daily hindcast at La Balsa (Step 1), only on days the intake is open (SSC <= theta), reduced by the Cañón del Pato
desander (7.38 % of suspended mass removed, coarsest first; Ramos Orellana, 2019). Suspended PSD: Santa station
(sand 46.5 / silt 38.9 / clay 28.9 % as reported by Morera, 2014; normalised)."""
import os
import numpy as np, pandas as pd, json, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import b1_hindcast as H
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
R, F = H.R, H.F; rng = np.random.default_rng(20261119)
nu, g, Rr = 1.0e-6, 9.81, 1.65
V, Qin, t_fill, t_rel = 600000., 9.5, 16 * 3600., 8 * 3600.
def ws(D): return Rr * g * D ** 2 / (18 * nu + np.sqrt(0.75 * Rr * g * D ** 3))   # Ferguson & Church (2004)
# 30 log-spaced size bins: clay 0.5–4 µm, silt 4–63 µm, sand 63–250 µm
edges = {'clay': (0.5e-6, 4e-6), 'silt': (4e-6, 63e-6), 'sand': (63e-6, 250e-6)}
bins = []; cls = []
for c, (a, b) in edges.items():
    e = np.geomspace(a, b, 11); bins += list(np.sqrt(e[:-1] * e[1:])); cls += [c] * 10
bins = np.array(bins); cls = np.array(cls)
f0 = np.array([46.5, 38.9, 28.9]); f0 = f0 / f0.sum()   # sand, silt, clay
mon = H.mon; season = (mon >= 5) & (mon <= 10); hy = H.hy
NMC = 3000; rows = []; THETA = 5.0
for k in range(NMC):
    fr = rng.dirichlet(f0[[2, 1, 0]] * 60)                # clay, silt, sand with uncertainty around the reported split
    w = np.concatenate([np.full(10, fr[0] / 10), np.full(10, fr[1] / 10), np.full(10, fr[2] / 10)])
    rem = 0.0738; cum = 0.                                # desander: remove coarsest mass first
    for i in range(29, -1, -1):
        take = min(w[i], rem - cum); w[i] -= take; cum += take
        if cum >= rem: break
    w = w / w.sum()
    h = rng.uniform(5, 12); rho_d = rng.uniform(1.0, 1.35)
    t_res = t_fill / 2 + t_rel / 2                        # mean residence of a fill parcel before release (12 h)
    trap = np.clip(ws(bins) * t_res / h, 0, 1); Et = float(np.sum(w * trap))
    C = H.ssc_series('La Balsa', rng=rng); yr = rng.choice(np.unique(hy)[np.unique(hy) != 1998])
    sel = season & (hy == yr); Cs = C[sel]; op = Cs <= THETA
    Min = float(np.sum(Qin * t_fill * Cs[op] * (1 - rem)) / 1000)     # t per season entering the basins
    Vin = Qin * t_fill * op.sum(); CI = V / Vin
    Mdep = Min * Et; Vdep = Mdep / rho_d
    rows.append(dict(Et=Et, h=h, rho=rho_d, clay=float(fr[0]), Min=Min, Vdep=Vdep, loss_pct=100 * Vdep / V, t50=0.5 * V / Vdep, CI=CI,
                     brune=100 * CI / (0.012 + 1.02 * CI)))
D = pd.DataFrame(rows); P = lambda x: [float(np.percentile(x, q)) for q in (5, 50, 95)]
res = {c: P(D[c]) for c in D.columns}
res['As_t_per_yr'] = [res['Min'][1] * res['Et'][1] / 100 * 0 + D.Min.median() * D.Et.median() * c / 1e6 for c in (71.2, 436.9)]
# Brune vs batch: share of MC runs where batch Et exceeds Brune
res['P_batch_gt_brune'] = float(np.mean(D.Et * 100 > D.brune))
# energy-equivalent losses at Cañón del Pato from Step 2 central curves (theta = 5 g/L)
b2 = json.load(open(R + 'res_b2_phi.json')); j = b2['theta'].index(5)
c = b2['curves']['Hydropower (La Balsa, 72 m3/s)|Baseline']
q = H.Q['La Balsa']; take = np.clip(q - 10, 0, 72); pot = pd.Series(take).groupby(hy).sum() * 86400 / 1e6
res['energy'] = dict(GWh_lost_normal=c['lost_hm3_normal']['p50'][j] * b2['GWh_per_hm3'],
                     GWh_lost_1998=float(pot[1998] * (1 - c['phi_1998']['p50'][j]) * b2['GWh_per_hm3']),
                     divertible_hm3_1998=float(pot[1998]), divertible_hm3_mean=float(pot.drop(1998).mean()))
json.dump(res, open(R + 'res_b3_reservoir.json', 'w'), indent=1)
print({k: res[k] for k in ('Et', 'brune', 'CI', 'Min', 'Vdep', 'loss_pct', 't50', 'clay')}); print(res['P_batch_gt_brune'], res['As_t_per_yr'], res['energy'])
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.7))
ax[0].hist(D.Et * 100, bins=40, color='#2e86c1', alpha=.85, label='Batch (fill-and-draw) model')
ax[0].axvline(D.brune.median(), color='#c0392b', ls='--', lw=2, label=f'Brune median curve ({D.brune.median():.0f}%)')
ax[0].set_xlabel('Trap efficiency (%)'); ax[0].set_ylabel('Monte Carlo runs'); ax[0].legend(fontsize=7.5)
ax[0].set_title('(a) San Diego: batch settling vs Brune', fontsize=9.5, fontweight='bold')
ax[1].hist(np.clip(D.t50, 0, 120), bins=40, color='#8e44ad', alpha=.85); ax[1].set_xlabel('Years to lose 50% of volume (no flushing)')
ax[1].set_title('(b) Storage half-life', fontsize=9.5, fontweight='bold')
plt.tight_layout(); plt.savefig(F + 'fig4_reservoir.png', dpi=300); plt.close()
