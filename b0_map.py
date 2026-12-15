"""JoH paper – Fig. 1: Santa River basin (Copernicus GLO-90 DEM), stations, intakes and mining-legacy reach."""
import numpy as np, rasterio, json
from rasterio.merge import merge
from rasterio.enums import Resampling
from pysheds.grid import Grid
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
np.in1d = np.isin
T = ['/home/claude/rev/dl/dem/cop_S%02d_00_W%03d_00.tif' % (a, b) for a, b in ((9, 78), (9, 79), (10, 78), (10, 79), (11, 78))]
src = [rasterio.open(t) for t in T]
arr, tr = merge(src, res=(src[0].res[0] * 3, src[0].res[1] * 3), resampling=Resampling.average)
prof = src[0].profile; prof.update(height=arr.shape[1], width=arr.shape[2], transform=tr, count=1, dtype='float32', nodata=-9999)
p = '/opt/hydro/fabrica/trabajos/JOH/res/dem270.tif'
with rasterio.open(p, 'w', **prof) as d: d.write(arr[0].astype('float32'), 1)
g = Grid.from_raster(p); dem = g.read_raster(p)
f = g.resolve_flats(g.fill_depressions(g.fill_pits(dem))); fd = g.flowdir(f); acc = g.accumulation(fd)
lu = np.load('/tmp/claude-0/tareas/v3/flow.npz')['acc']; gr = json.load(open('/tmp/claude-0/tareas/v3/grid.json'))
i, j = np.unravel_index(np.argmax(lu), lu.shape); lb = (gr['W'] + (j + .5) * gr['tr'][0], gr['N'] + (i + .5) * gr['tr'][4])
pts = {'La Balsa (Cañón del Pato intake)': lb, 'Santa station': (-78.20, -8.67), 'Condorcerro (Chavimochic–Chinecas intakes)': (-78.26, -8.66)}
target = {'La Balsa (Cañón del Pato intake)': 4933, 'Santa station': 6815, 'Condorcerro (Chavimochic–Chinecas intakes)': 10000}
area = {}; masks = {}
for k, (x, y) in pts.items():
    Aa = np.array(acc) * 270 * 270 / 1e6; aff = g.affine; cc, rr = ~aff * (x, y); rr, cc = int(rr), int(cc); w = 30
    sub = Aa[rr - w:rr + w + 1, cc - w:cc + w + 1]; ii, jj = np.unravel_index(np.argmin(np.abs(sub - target[k])), sub.shape)
    ci, ri = cc - w + jj, rr - w + ii; xs, ys = aff * (ci + .5, ri + .5); c = g.catchment(x=ci, y=ri, fdir=fd, xytype='index')
    masks[k] = np.array(c); area[k] = float(np.array(c).sum() * (270 * 270) / 1e6); pts[k] = (xs, ys)
print(area)
z = np.array(f).astype(float); d0 = np.array(dem).astype(float); z[(d0 <= 0) | (d0 < -100)] = np.nan; ext = g.extent
X = np.linspace(ext[0], ext[1], z.shape[1]); Y = np.linspace(ext[3], ext[2], z.shape[0])
ls = LightSource(azdeg=315, altdeg=40); hs = ls.hillshade(np.nan_to_num(z), vert_exag=0.05, dx=270, dy=270); hs[np.isnan(z)] = np.nan
fig, ax = plt.subplots(figsize=(7.2, 6.6))
ax.set_facecolor('#d6eaf8'); ax.imshow(z, extent=ext, cmap='terrain', vmin=-1500, vmax=6500, alpha=1); ax.imshow(hs, extent=ext, cmap='gray', alpha=0.35)
A = np.array(acc); riv = np.ma.masked_where((A < 3000) | np.isnan(z), np.log10(A)); ax.imshow(riv, extent=ext, cmap='Blues', vmin=3, vmax=5.5, alpha=0.95)
cols = ['#1b4f72', '#117a65', '#7d3c98']
sty = {0: dict(lw=1.2, ls='-'), 1: dict(lw=2.0, ls='--'), 2: dict(lw=3.0, ls='-')}
for n, ((k, (x, y)), c) in list(enumerate(zip(pts.items(), cols)))[::-1]:
    ax.contour(X, Y, masks[k].astype(float), levels=[0.5], colors=c, linewidths=sty[n]['lw'], linestyles=sty[n]['ls'])
    if n == 0: ax.contourf(X, Y, masks[k].astype(float), levels=[0.5, 1.5], colors=[c], alpha=0.12)
for (k, (x, y)), c in zip(pts.items(), cols):
    off = {'La Balsa (Cañón del Pato intake)': (14, -30), 'Santa station': (-20, -34), 'Condorcerro (Chavimochic–Chinecas intakes)': (-150, 10)}.get(k, (8, -4))
    ax.plot(x, y, 'o', ms=8, mfc=c, mec='w', mew=1.2); ax.annotate(f'{k}\n{area[k]:,.0f} km² (DEM)', (x, y), xytext=off, textcoords='offset points', fontsize=7, color='k',
                                                                  bbox=dict(fc='w', ec='none', alpha=.75, pad=1.2))
for nm, (x, y), mk in (('Huaraz', (-77.53, -9.53), 's'), ('Ticapampa mining legacies', (-77.44, -9.76), 'X'), ('Trujillo (drinking water)', (-79.03, -8.11), 's'),
                       ('Pelagatos River (tailings spill, Aug 2024)', (-77.98, -8.27), 'X')):
    ax.plot(x, y, mk, ms=7, color='#c0392b' if mk == 'X' else 'k'); ax.annotate(nm, (x, y), xytext=(6, 3), textcoords='offset points', fontsize=7)
ax.text(-77.55, -9.15, 'Cordillera\nBlanca', fontsize=8, style='italic', color='w', ha='center')
ax.set_xlim(-79.1, -77.1); ax.set_ylim(-10.3, -8.0); ax.set_xlabel('Longitude (°)'); ax.set_ylabel('Latitude (°)')
ax.set_title('Santa River basin, Peru: gauging stations and intakes', fontsize=10, fontweight='bold')
plt.tight_layout(); plt.savefig('/opt/hydro/fabrica/trabajos/JOH/fig/fig1_study_area.png', dpi=300); plt.close()
json.dump(dict(areas_dem_km2=area, points={k: list(map(float, v)) for k, v in pts.items()}), open('/opt/hydro/fabrica/trabajos/JOH/res/res_b0_map.json', 'w'), indent=1)
