"""JoH paper – Fig. 5: year-by-year available, divertible and usable volume at the Cañón del Pato intake (theta = 5 g/L, cap 72 m3/s)."""
import os
import numpy as np, pandas as pd, json, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import b1_hindcast as H
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
rng = np.random.default_rng(5); hy = H.hy; yrs = np.unique(hy); NR = 200
q = H.Q['La Balsa']; take = np.clip(q - 10, 0, 72)
avail = pd.Series(q).groupby(hy).sum().values * 86400 / 1e6; div = pd.Series(take).groupby(hy).sum().values * 86400 / 1e6
use = np.zeros((NR, len(yrs))); cd = np.zeros((NR, len(yrs)))
for k in range(NR):
    C = H.ssc_series('La Balsa', rng=rng); ok = C <= 5
    use[k] = pd.Series(take * ok).groupby(hy).sum().values * 86400 / 1e6; cd[k] = pd.Series((~ok) & (take > 0)).groupby(hy).sum().values
phi = use / div; gwh = 264.4 / 72 * 1e6 / 3600 / 1e3
res = dict(years=yrs.tolist(), available_hm3=avail.tolist(), divertible_hm3=div.tolist(), usable_hm3_p50=np.median(use, 0).tolist(),
           phi_p5=np.percentile(phi, 5, 0).tolist(), phi_p50=np.median(phi, 0).tolist(), phi_p95=np.percentile(phi, 95, 0).tolist(),
           closure_days_p50=np.median(cd, 0).tolist(), GWh_lost_p50=((div - np.median(use, 0)) * gwh).tolist(),
           corr_phi_vs_available=float(np.corrcoef(avail, np.median(phi, 0))[0, 1]))
rk = np.argsort(np.median(phi, 0))[:4]; res['worst_years'] = [(int(yrs[i]), float(np.median(phi, 0)[i]), float(avail[i])) for i in rk]
json.dump(res, open(H.R + 'res_b4_annual.json', 'w'), indent=1); print(res['worst_years'], res['corr_phi_vs_available'])
fig, ax = plt.subplots(figsize=(10, 3.6)); ax2 = ax.twinx()
ax.bar(yrs, div, color='#d6eaf8', edgecolor='#85c1e9', label='Divertible volume (Q − Q$_{eco}$, ≤ 72 m³/s)')
ax.bar(yrs, np.median(use, 0), color='#1b4f72', width=0.55, label='Usable volume (SSC ≤ 5 g/L)')
ax2.plot(yrs, 100 * np.median(phi, 0), 'o-', color='#c0392b', ms=3.5, label='φ (median)')
ax2.fill_between(yrs, 100 * np.percentile(phi, 5, 0), 100 * np.percentile(phi, 95, 0), color='#c0392b', alpha=.15)
ax.set_ylabel('Volume (hm³ yr$^{-1}$)'); ax2.set_ylabel('φ (%)', color='#c0392b'); ax2.set_ylim(60, 101); ax.set_xlabel('Hydrological year (Sep–Aug)')
for y, t in ((1998, '1997–98 El Niño'), (2016, '2015–16 El Niño'), (2017, '2017 coastal El Niño')):
    ax.annotate(t, (y, div[list(yrs).index(y)]), xytext=(0, 8), textcoords='offset points', ha='center', fontsize=7)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=7, loc='lower left', ncol=3)
ax.set_ylim(0, 2100); plt.tight_layout(); plt.savefig(H.F + 'fig5_annual_usable.png', dpi=300); plt.close()
