"""JoH paper – Step 1. Observation-constrained daily sediment hindcast (hydrological years 1998–2025) at three Santa River stations.
Discharge: QSOURCE='obs' (default) uses observed daily discharge at Condorcerro (ANA-SNIRH 211402) transferred to La Balsa
and Santa with monthly ratios of long-term means (reconstruction R1); QSOURCE='rea' uses the GloFAS v4 reanalysis
(Open-Meteo flood API), bias-corrected month by month to observed climatology (reconstruction R2).
Sediment: station rating curves fitted on observed daily SSC (Morera, 2014; Morera et al., 2017) + AR(1) log-residual whose
variance follows from the reported R² (median rating -> unbiased mean, Ferguson 1986).
Independent checks: Morera (2010) annual loads 2002–2009; Morera et al. (2013, 2017) yields; EIA (1997) monthly SSC 1975–80;
Morera (2014) maximum observed SSC; Morera et al. (2017) El Niño range (3-60x)."""
import os
import numpy as np, pandas as pd, json, csv
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
D = os.path.dirname(os.path.abspath(__file__)) + '/'
QSOURCE = os.environ.get('QSOURCE', 'obs')   # 'obs': observed daily discharge at Condorcerro (ANA-SNIRH 211402); 'rea': corrected reanalysis only
RI = D + 'res/'                               # inputs
R = D + ('res/' if QSOURCE == 'obs' else 'res_reanalysis/'); F = D + ('fig/' if QSOURCE == 'obs' else 'fig_reanalysis/')
os.makedirs(R, exist_ok=True); os.makedirs(F, exist_ok=True)
rng = np.random.default_rng(20261119)
G = pd.read_csv(RI + 'glofas_santa_daily.csv', index_col=0, parse_dates=True).dropna()
G = G[(G.index >= '1997-09-01') & (G.index <= '2025-08-31')]
hy = np.where(G.index.month >= 9, G.index.year + 1, G.index.year)
mon = G.index.month.values
# observed monthly climatology at La Balsa: Egenor (1999) 1975–80 shape, scaled to the long-term mean 89.3 m3/s (Morera et al., 2017)
E = pd.read_csv(RI + 'egenor1999_labalsa_monthly_discharge_1975_1980.csv')
mcols = ['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec']
obs_shape = E[mcols].mean().values; obs_clim = obs_shape / obs_shape.mean() * 89.3
ST = {'La Balsa': dict(cell='-8.925_-77.875', A=4933., Qbar=89.3, a=0.0118, b=2.73, R2=0.87),
      'Santa': dict(cell='santa_-8.675_-78.225', A=6815., Qbar=105., a=0.0033, b=2.80, R2=0.78),
      'Condorcerro': dict(cell='condorcerro_-8.675_-78.275', A=10000., Qbar=133., a=0.0064, b=2.80, R2=0.86)}
# 'Santa' cell: main stem just upstream of the Tablachaca confluence (Santa station of Morera et al., 2013)
gl_lb = G[ST['La Balsa']['cell']]; gclim = gl_lb.groupby(mon).mean().values
fm_shape = obs_clim / gclim                     # monthly correction factors derived at La Balsa
Q = {}
for s, p in ST.items():
    raw = G[p['cell']].values * fm_shape[mon - 1]
    ref = (G.index.year >= 2000) & (G.index.year <= 2010) if s != 'La Balsa' else np.ones(len(G), bool)
    Q[s] = raw * p['Qbar'] / raw[ref].mean()    # match observed mean of the station's reference period
# Reanalysis discharge damps daily peaks (Santa 2000–2012: SD 68 vs 91.8 m3/s observed; max 487 vs 752 m3/s; Morera et al., 2013, 2014).
# One-parameter log-space inflation of the day-to-day deviations around each month-year log-mean (monthly volumes and ENSO anomalies preserved), gamma calibrated ONLY on the observed daily SD at Santa
# (Morera et al., 2013: 105.4 ± 91.8 m3/s, 2002–2010); observed maxima at Santa and Condorcerro are kept as independent checks.
from scipy.optimize import brentq
def inflate(q, gd, gm, Qbar, ref):
    lq = np.log(q); mym = pd.Series(lq).groupby([G.index.year, mon]).transform('mean').values
    mcl = pd.Series(lq).groupby(mon).transform('mean').values
    out = np.exp(mcl + gm * (mym - mcl) + gd * (lq - mym)); return out * Qbar / out[ref].mean()
ref_s = (G.index.year >= 2002) & (G.index.year <= 2010); allr = np.ones(len(G), bool)
def q98(gm):   # hy1998 / mean of other years at La Balsa; target 39.1/17.8 = 2.20 (Morera et al., 2017, Table 2)
    x = pd.Series(inflate(Q['La Balsa'], 1.0, gm, 89.3, allr)).groupby(hy).mean(); return x[1998] / x.drop(1998).mean()
GAMMA_M = brentq(lambda g_: q98(g_) - 39.1 / 17.8, 0.8, 3.0)
GAMMA = brentq(lambda g_: inflate(Q['Santa'], g_, GAMMA_M, 105., ref_s)[ref_s].std() - 91.8, 0.5, 4.0)
for s, p in ST.items():
    ref = (G.index.year >= 2000) & (G.index.year <= 2010) if s != 'La Balsa' else allr
    Q[s] = inflate(Q[s], GAMMA, GAMMA_M, p['Qbar'], ref)
# ---- Observed discharge (default). Daily mean flow at Condorcerro (station 211402, Proyecto Especial Chavimochic, ANA-SNIRH),
# 1977-2026. La Balsa and Santa are obtained with the monthly ratios of their long-term means to Condorcerro in the corrected
# reanalysis above (which carries the observed seasonal shape at La Balsa); days missing at Condorcerro (4.7%) are filled with the
# corrected reanalysis. The corrected reanalysis alone is kept as an alternative (QSOURCE=rea).
Q_REA = {s_: Q[s_].copy() for s_ in Q}
OBS = pd.read_csv(RI + 'condorcerro_211402_daily_ANA.csv', index_col=0, parse_dates=True).iloc[:, 0]
OBS = OBS[~OBS.index.duplicated()].reindex(G.index)
FILLED = OBS.isna().values
if QSOURCE == 'obs':
    qc = np.where(FILLED, Q_REA['Condorcerro'], OBS.values)
    for s_ in ST:
        k_ = pd.Series(Q_REA[s_]).groupby(mon).mean() / pd.Series(Q_REA['Condorcerro']).groupby(mon).mean()
        Q[s_] = qc * k_.reindex(mon).values
m12 = (G.index.year >= 2000) & (G.index.year <= 2012)
QCHK = {s: dict(sd=float(Q[s][m12].std()), max_2000_2012=float(Q[s][m12].max())) for s in ST}
RHO = 0.8                                        # lag-1 autocorrelation of log-residuals (sensitivity 0.5–0.9 in Step 2)
def ar1(n, sig, rho, rng):
    e = np.empty(n); e[0] = rng.standard_normal() * sig; s2 = sig * np.sqrt(1 - rho ** 2)
    z = rng.standard_normal(n) * s2
    for i in range(1, n): e[i] = rho * e[i - 1] + z[i]
    return e
def sigma_res(p, q):  # residual sd in ln units implied by R² of a log-log rating
    return np.sqrt((1 - p['R2']) / p['R2'] * p['b'] ** 2 * np.log(q).var())
SIGM = 0.5    # daily spread multiplier (EIA 1975–80 maxima check; range 0.3–1.0 in the Sobol analysis); mean load preserved
def ssc_series(s, q=None, rng=rng, rho=RHO, sig_mult=None, a_mult=1.0, b=None):
    p = ST[s]; q = Q[s] if q is None else q; b = p['b'] if b is None else b
    sig0 = sigma_res(p, Q[s]); sig = sig0 * (SIGM if sig_mult is None else sig_mult)
    # median rating × Ferguson (1986) mean correction with the full residual variance; daily spread reduced to sig (mean-preserving)
    qref = np.exp(np.log(Q[s]).mean())                      # pivot: changing b rotates the rating about the geometric-mean flow
    ssl = a_mult * p['a'] * qref ** (p['b'] - b) * q ** b * np.exp(sig0 ** 2 / 2) * np.exp(ar1(len(q), sig, rho, rng) - sig ** 2 / 2)     # t/d
    return ssl / (86.4 * q)                                                   # g/L
def calib_sigma(m, n=60):
    yrs = np.unique(hy); r = np.random.default_rng(7); eia = np.array([4.098, 8.4, 9.79, 5.84, 3.87]); out = []
    for k in range(n):
        C = ssc_series('La Balsa', rng=r, sig_mult=m); yy = r.choice(yrs[yrs != 1998], 6, replace=False); sel = np.isin(hy, yy)
        mx = pd.Series(C[sel]).groupby(mon[sel]).max().values; out.append([mx[0], mx[1], mx[2], mx[3], mx[4:].max()])
    return float(np.median(np.median(out, 0) / eia))
if __name__ == '__main__':
    import sys
    if 'calib' in sys.argv:
        for m in (0.3, 0.4, 0.5, 0.55, 0.6, 0.7, 0.8, 1.0): print(m, round(calib_sigma(m), 3))
        raise SystemExit
    NR = 300; years = np.unique(hy); out = {}
    ann = {s: np.zeros((NR, len(years))) for s in ST}; smax = {s: np.zeros(NR) for s in ST}
    clim = np.zeros((NR, 12)); climx = np.zeros((NR, 12))
    for k in range(NR):
        for s in ST:
            C = ssc_series(s); L = C * Q[s] * 86.4           # t/d
            ann[s][k] = pd.Series(L).groupby(hy).sum().values / 1e6
            m = (G.index.year >= 2000) & (G.index.year <= 2012); smax[s][k] = C[m].max()
            if s == 'La Balsa':
                cs = pd.Series(C).groupby(mon); clim[k] = cs.mean().values
                # expected max of 6 years of a given month (comparable with the 1975–80 EIA maxima): sample 6 random years
                yy = rng.choice(years[years != 1998], 6, replace=False); sel = np.isin(hy, yy)
                climx[k] = pd.Series(C[sel]).groupby(mon[sel]).max().values
    P = lambda x: [float(np.percentile(x, q)) for q in (5, 50, 95)]
    res = dict(Q_source=QSOURCE, days_filled=int(FILLED.sum()), years=years.tolist(), Q_mean={s: float(Q[s].mean()) for s in ST}, fm_shape=fm_shape.tolist(),
               sigma_ln={s: float(sigma_res(ST[s], Q[s])) for s in ST}, rho=RHO, gamma=GAMMA, gamma_m=GAMMA_M, Q_checks=QCHK)
    for s in ST:
        A = ST[s]['A']; a = ann[s]; i98 = list(years).index(1998)
        no = np.delete(a, i98, axis=1)
        res[s] = dict(annual_Mt_median=np.median(a, 0).tolist(), annual_Mt_p5=np.percentile(a, 5, 0).tolist(), annual_Mt_p95=np.percentile(a, 95, 0).tolist(),
                      SSY_all=P(a.mean(1) * 1e6 / A), SSY_noEENE=P(no.mean(1) * 1e6 / A), load_1998_Mt=P(a[:, i98]),
                      ratio_1998=P(a[:, i98] / no.mean(1)), SSCmax_2000_2012=P(smax[s]))
    # Q ratio of hy1998 at La Balsa (compare with Morera: 39.1/17.8 = 2.20)
    qa = pd.Series(Q['La Balsa']).groupby(hy).mean(); res['Q_ratio_1998_LB'] = float(qa[1998] / qa.drop(1998).mean())
    # validation against Morera (2010) annual loads 2002–03 … 2008–09
    M = pd.read_csv(RI + 'morera2010_annual_suspended_loads.csv'); M['hy'] = M.hydrological_year.str[-4:].astype(int)
    val = {}
    for s, col in (('Santa', 'santa_station_load_t'), ('Condorcerro', 'condorcerro_load_t')):
        obs = M.set_index('hy')[col] / 1e6; idx = [list(years).index(y) for y in obs.index]
        sim = np.median(ann[s][:, idx], 0); lo = np.percentile(ann[s][:, idx], 5, 0); hi = np.percentile(ann[s][:, idx], 95, 0)
        r = float(np.corrcoef(obs.values, sim)[0, 1]); pb = float(100 * (sim.sum() - obs.sum()) / obs.sum())
        cover = float(np.mean((obs.values >= lo) & (obs.values <= hi)))
        nse = float(1 - np.sum((obs.values - sim) ** 2) / np.sum((obs.values - obs.mean()) ** 2))
        val[s] = dict(hy=obs.index.tolist(), obs=obs.values.tolist(), sim=sim.tolist(), lo=lo.tolist(), hi=hi.tolist(), r=r, pbias=pb, coverage90=cover, nse=nse)
    res['validation_morera2010'] = val
    eia = {(r['mes'], r['estadistico']): float(r['sst_g_L']) for r in csv.DictReader(open(RI + 'lb_sst_eia1997.csv')) if r['estacion'].startswith('La Balsa')}
    mes = ['enero', 'febrero', 'marzo', 'abril']
    res['climatology_LB'] = dict(sim_mean=np.median(clim, 0).tolist(), sim_mean_p5=np.percentile(clim, 5, 0).tolist(), sim_mean_p95=np.percentile(clim, 95, 0).tolist(),
                                 sim_max6=np.median(climx, 0).tolist(),
                                 eia_mean=[eia[(m, 'medio')] for m in mes] + [eia[('mayo-diciembre', 'medio')]] * 8,
                                 eia_max=[eia[(m, 'maximo')] for m in mes] + [eia[('mayo-diciembre', 'maximo')]] * 8)
    json.dump(res, open(R + 'res_b1_hindcast.json', 'w'), indent=1)
    pd.DataFrame({'date': G.index, 'hy': hy, **{f'Q_{s}': Q[s] for s in ST}}).to_csv(R + 'Q_bias_corrected_daily.csv', index=False)
    for s in ST: print(s, {k: res[s][k] for k in ('SSY_all', 'SSY_noEENE', 'load_1998_Mt', 'ratio_1998', 'SSCmax_2000_2012')})
    print('gamma',GAMMA,GAMMA_M, QCHK); print('Q ratio 1998', res['Q_ratio_1998_LB']); print(json.dumps({s: {k: v for k, v in val[s].items() if k in ('r', 'pbias', 'coverage90', 'nse')} for s in val}))
    print('clim', np.round(res['climatology_LB']['sim_mean'], 2), np.round(res['climatology_LB']['sim_max6'], 1))
    # ---- Figure 2: hindcast and validation
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.9))
    s = 'La Balsa'; a = ann[s]
    ax[0].fill_between(years, np.percentile(a, 5, 0), np.percentile(a, 95, 0), color='#aed6f1', label='90% band (rating residuals)')
    ax[0].plot(years, np.median(a, 0), 'o-', color='#1b4f72', ms=3.5, label='Median hindcast')
    ax[0].axhline(846 * 4933 / 1e6, color='#c0392b', ls='--', lw=1.2, label='Morera et al. (2017), no EENE')
    ax[0].axhline(1181 * 4933 / 1e6, color='#e67e22', ls=':', lw=1.4, label='Morera et al. (2017), all years')
    ax[0].set_yscale('log'); ax[0].set_ylabel('Suspended load (Mt yr$^{-1}$)'); ax[0].set_xlabel('Hydrological year (Sep–Aug)')
    ax[0].set_title('(a) La Balsa hindcast, 1998–2025', fontsize=9.5, fontweight='bold'); ax[0].legend(fontsize=7, loc='upper right')
    for s, c, mk in (('Santa', '#117a65', 's'), ('Condorcerro', '#7d3c98', 'o')):
        v = val[s]; ax[1].errorbar(v['obs'], v['sim'], yerr=[np.array(v['sim']) - v['lo'], np.array(v['hi']) - v['sim']], fmt=mk, color=c, ms=5, capsize=2,
                                   label=f"{s}: r = {v['r']:.2f}, PBIAS = {v['pbias']:+.0f}%")
    lim = [0.5, 40]; ax[1].plot(lim, lim, 'k--', lw=0.8); ax[1].set_xscale('log'); ax[1].set_yscale('log'); ax[1].set_xlim(lim); ax[1].set_ylim(lim)
    ax[1].set_xlabel('Observed annual load, Morera (2010) (Mt)'); ax[1].set_ylabel('Hindcast (Mt)'); ax[1].legend(fontsize=7)
    ax[1].set_title('(b) Independent check, 2002–03 to 2008–09', fontsize=9.5, fontweight='bold')
    x = np.arange(1, 13); cl = res['climatology_LB']
    ax[2].fill_between(x, cl['sim_mean_p5'], cl['sim_mean_p95'], color='#aed6f1'); ax[2].plot(x, cl['sim_mean'], '-', color='#1b4f72', label='Hindcast mean')
    ax[2].plot(x, cl['sim_max6'], '--', color='#1b4f72', label='Hindcast 6-yr max')
    ax[2].plot(x, cl['eia_mean'], 'o', color='#c0392b', label='EIA (1997) mean 1975–80'); ax[2].plot(x, cl['eia_max'], '^', color='#c0392b', mfc='none', label='EIA (1997) max 1975–80')
    ax[2].set_yscale('log'); ax[2].set_xticks(x); ax[2].set_xticklabels(list('JFMAMJJASOND')); ax[2].set_ylabel('SSC (g L$^{-1}$)')
    ax[2].set_title('(c) Monthly SSC at La Balsa', fontsize=9.5, fontweight='bold'); ax[2].legend(fontsize=7, loc='lower left')
    plt.tight_layout(); plt.savefig(F + 'fig2_hindcast_validation.png', dpi=300); plt.close()
