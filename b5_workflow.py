"""Study workflow (Fig. 2 of the manuscript): data, hindcast, independent checks, usable supply and pond."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis('off')
C = dict(data='#e8eef7', proc='#fdf1dc', chk='#f7e3e3', ana='#e6f2e6', out='#f3e6ef')
def box(x, y, w, h, txt, kind, fs=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=1.2', fc=C[kind], ec='#555555', lw=0.6))
    L = txt.split('\n')
    ax.text(x + w / 2, y + h - 1.6, L[0], ha='center', va='top', fontsize=fs, fontweight='bold')
    if len(L) > 1:
        ax.text(x + w / 2, y + h - 4.4, '\n'.join(L[1:]), ha='center', va='top', fontsize=fs - 0.6, linespacing=1.25)
def arrow(x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', lw=0.7, color='#444444'))
for x, t in ((12, 'Data'), (37, 'Hindcast 1998-2025'), (62, 'Usable supply'), (88, 'Outputs')):
    ax.text(x, 60.5, t, ha='center', fontsize=7.4, fontweight='bold', color='#333333')
box(1, 45, 22, 12, 'Observed discharge\nCondorcerro (ANA 211402)\n1997-2025', 'data')
box(1, 31, 22, 12, 'Reanalysis discharge\nGloFAS v4, corrected:\ngaps, ratios, R2', 'data')
box(1, 16, 22, 13, 'Sediment observations\n>8000 daily SSC;\nannual loads 2002-09;\nyields (Morera)', 'data')
box(1, 2, 22, 12, 'Intakes and pond\ncapacities, thresholds\n2.5-15 g/L; arsenic', 'data')
box(26, 42, 22, 15, 'Daily discharge\nCondorcerro observed;\nLa Balsa, Santa by\nmonthly ratios (R1, R2)', 'proc')
box(26, 21, 22, 17, 'Daily SSC\nrating curves +\nAR(1) log-normal\nresiduals; 300\nrealisations', 'proc')
box(26, 2, 22, 15, 'Independent checks\nannual loads, yields,\nmax SSC, El Niño\nmultiplier (Table 3)', 'chk')
box(51, 40, 22, 17, 'Usable-supply index\nphi(theta), closure days;\nnormal vs 1997-98;\nglacier, supply scenarios', 'ana')
box(51, 21, 22, 15, 'Sobol analysis\nthreshold, supply,\nrating, residuals,\nintake, glacier', 'ana')
box(51, 2, 22, 15, 'Regulation pond\nfill-and-draw settling;\ntrap efficiency,\ndeposit, arsenic', 'ana')
box(76, 40, 23, 17, 'Usable < available\nthe wettest year\ndelivers less usable\nwater (Fig. 6)', 'out')
box(76, 21, 23, 15, 'What to monitor\nintake rules and\nsediment supply', 'out')
box(76, 2, 23, 15, 'Pond management\ntrap efficiency,\nflushing, arsenic', 'out')
arrow(23.6, 51, 25.4, 50); arrow(23.6, 37, 25.4, 46); arrow(23.6, 22.5, 25.4, 29)
arrow(37, 41.6, 37, 38.4); arrow(37, 20.6, 37, 17.4)
arrow(48.6, 29, 50.4, 47); arrow(62, 39.6, 62, 36.4); arrow(48.6, 29, 50.4, 10)
arrow(73.6, 48.5, 75.4, 48.5); arrow(73.6, 28.5, 75.4, 28.5); arrow(73.6, 9.5, 75.4, 9.5)
fig.savefig('fig/fig2_workflow.png', dpi=400, bbox_inches='tight'); plt.close(fig)
print('ok')
