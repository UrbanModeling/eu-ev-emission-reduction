# Cities do not lead Europe's electric vehicle emission reductions

Code for the paper *Cities do not lead Europe's electric vehicle emission reductions* (in preparation). It combines observed municipal car fleets in 11 European countries with a life cycle assessment of net greenhouse gas savings from electric vehicles, and produces the LEVES database (about 55,000 municipalities and districts) and all results in the paper.

```
demo/       demo with small public input tables
pipeline/   data preparation and emission calculation
analysis/   analyses (01–07, in run order) and figures
```

## Installation

Python 3 (tested with 3.14 on Windows 11).

```
git clone https://github.com/UrbanModeling/eu-ev-emission-reduction.git
cd eu-ev-emission-reduction
pip install -r requirements.txt
```

## Demo

```
python demo/run_demo.py
```

Computes net life cycle savings per EV for 14 countries in 2023 from the tables in `demo/data/`, using the same code as the full workflow. It checks the result against Supplementary Table 15 and ends with `Demo OK` after a few seconds.

## Reproducing the paper

Place the raw data (see below) in `data/`, then run:

```
python -X utf8 pipeline/run_all.py            # all 14 steps
python -X utf8 pipeline/run_all.py --from 6   # from step 6
```

Steps 1–5 build the municipal panel, emissions, covariates, observed fleets and income (`pipeline/`); steps 6–14 run `analysis/01`–`07`. Tables go to `paper/tables/`. Figures: `figures_main.py` (Figs 1–4), `figure_ed1.py` and `figures_ed.py` (Extended Data Figs 1–3), `figures_si.py` (Extended Data Figs 4–5, Supplementary Figs 1–4). UK mileage is preprocessed with `pipeline/process_uk_mot.py` and `pipeline/uk_postcode_area_degurba.py`.

## Data sources

- **Fleets**: Trafikanalys (SE), Statistics Norway, Statistics Denmark, Traficom (FI), CBS (NL), Swiss Federal Statistical Office, Kraftfahrt-Bundesamt (DE), Department for Transport (UK), SDES (FR), ACI (IT), DGT (ES).
- **Mileage**: Trafikanalys, Statistics Norway, CBS, DVSA MOT test results.
- **Income**: national statistical offices and tax authorities.
- **Emission factors**: [Ember](https://ember-energy.org/data/yearly-electricity-data/) grid intensity; World Bank transmission and distribution losses; Eurostat new car CO₂ emissions and registrations.
- **Other**: [Eurostat LAU 2020](https://ec.europa.eu/eurostat/web/nuts/local-administrative-units) units and boundaries, DEGURBA and functional urban areas; [GPWv4](https://doi.org/10.7927/H4JW8BX5) population summed within LAU 2020 boundaries; [ERA5](https://cds.climate.copernicus.eu) temperature; [OpenChargeMap](https://openchargemap.org) charging points; [IEA Global EV Outlook 2026](https://www.iea.org/reports/global-ev-outlook-2026) national EV stocks; the LAU panel with population is taken from [Jin & Sharifi (2026)](https://doi.org/10.1038/s41597-026-08445-z).

## Citation

Please cite the paper (reference to be added on publication).
