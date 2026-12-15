# usable-water-santa: sediment-constrained usable water supply in the Santa River (Peru)

Code and data for:

Jesús Aranda, D.R., Mejía Marcacuzco, J.A. *Available is not usable: sediment-constrained water supply under El Niño extremes and glacier retreat in a mined Andean basin.* Manuscript submitted to the Journal of Hydrology.

## Contents

| Script | What it does | Main outputs |
|---|---|---|
| `b0_map.py` | Study-area map (needs the Copernicus GLO-30 tiles and a flow-accumulation grid; see the script header) | `fig/fig1_study_area.png`, `res/res_b0_map.json` |
| `b1_hindcast.py` | Daily discharge (observed at Condorcerro and transferred to La Balsa and Santa, or corrected GloFAS reanalysis) and suspended-sediment hindcast, 1998–2025, at La Balsa, Santa and Condorcerro; independent validation | `res/res_b1_hindcast.json`, `fig/fig2_hindcast_validation.png` |
| `b2_phi.py` | Usable-supply index φ, compound El Niño × deglaciation × sediment-supply scenarios and Sobol attribution | `res/res_b2_phi.json`, `fig/fig3_phi_sobol.png` |
| `b3_reservoir.py` | Fill-and-draw retention in the San Diego regulation pond compared with Brune's curve | `res/res_b3_reservoir.json`, `fig/fig4_reservoir.png` |
| `b4_annual.py` | Annual usable volume and energy-equivalent loss | `res/res_b4_annual.json`, `fig/fig5_annual_usable.png` |
| `b5_workflow.py` | Study workflow diagram | `fig/fig2_workflow.png` |

`res/` holds the input data (observed discharge at Condorcerro, GloFAS series, published sediment loads and parameters with their sources in `literature_parameters.csv`) and the results with reconstruction R1. `res_reanalysis/` and `fig_reanalysis/` hold the results with reconstruction R2. All paths are relative to the folder of the scripts.

## Discharge reconstructions

The environment variable `QSOURCE` selects the discharge series:

- `obs` (default, reconstruction R1): observed daily discharge at Condorcerro (ANA-SNIRH station 211402, operated by the Proyecto Especial Chavimochic), transferred to La Balsa and Santa with monthly ratios of long-term mean discharge; the 483 missing days (4.7%) are filled with the corrected reanalysis. Results in `res/` and `fig/`; the daily series used is written to `res/Q_daily_reconstructed.csv`.
- `rea` (reconstruction R2): GloFAS v4 reanalysis corrected by monthly scaling and variance restoration. Results in `res_reanalysis/` and `fig_reanalysis/`.

Figure numbers in file names follow the first draft; in the manuscript, the workflow is Fig. 2 and the other figures shift by one.

## How to run

```
pip install -r requirements.txt
python b1_hindcast.py && python b2_phi.py && python b3_reservoir.py && python b4_annual.py   # R1
QSOURCE=rea python b1_hindcast.py && QSOURCE=rea python b2_phi.py && QSOURCE=rea python b3_reservoir.py && QSOURCE=rea python b4_annual.py   # R2
python b5_workflow.py
```

`b1` runs in a few seconds; `b2` (Sobol) takes several minutes on a laptop.

## Data sources

Observed daily discharge at Condorcerro, station 211402 (Autoridad Nacional del Agua, SNIRH, https://snirh.ana.gob.pe; operator Proyecto Especial Chavimochic); GloFAS v4 river discharge reanalysis (Copernicus Emergency Management Service, via the Open-Meteo API); suspended sediment loads and rating curves from Morera et al. (2013, 2017) and Morera (2014); sediment-associated metals from ANA (2013); historical discharge at La Balsa from EGENOR (1999). See `res/literature_parameters.csv` for every literature value and its source.

## Version history

- 1.1.0 (December 2026): observed discharge at Condorcerro as the main forcing (R1), corrected reanalysis kept as R2; workflow figure. First public release.
- 1.0.0 (November 2026): reanalysis-driven version (internal).

## License

Code: MIT License. Data derived from third-party sources keep the terms of their providers.
