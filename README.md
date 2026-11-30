# Nigeria Epidemic Surveillance: Outbreak Detection & Forecasting

## At a glance

| | |
|---|---|
| **Question** | Can statistical and machine-learning methods detect cholera outbreaks in Nigeria early without raising too many false alarms? |
| **Data** | Weekly cholera cases in Nigeria, 2012–2017 (HDX / OCHA, 313 weeks), plus WHO Global Health Observatory annual indicators. |
| **Methods** | Farrington-flexible quasi-Poisson baseline, Ridge and gradient-boosting forecasters with negative-binomial intervals, strict temporal split, simulated outbreaks. |
| **Key result** | Ridge halves forecast error vs a seasonal baseline (MAE **66 vs 127** cases/week). The ML detectors caught **all 3** test outbreaks but raised 14 false alarms in a quiet year; Farrington raised none but caught 2 of 3. |
| **Engineering** | 14 tests (no future leakage, alert thresholds, end-to-end), Docker. |

![Outbreak detection trends](reports/outbreak_detection_trends.png)

A reproducible, CPU-only surveillance pipeline for Nigeria built on open public-health data. It:

1. **downloads** WHO Global Health Observatory (GHO) indicators for Nigeria (cholera, measles, meningitis, malaria) and Humanitarian Data Exchange (HDX) files, all SHA-256 pinned;
2. **cleans** the data into a weekly cholera surveillance panel (2012–2017) and an annual multi-disease panel, with leakage-free lagged, rolling, seasonal and cross-border features;
3. **detects outbreaks** prospectively with a **Farrington-flexible quasi-Poisson / negative-binomial baseline** and with **Ridge and gradient-boosting forecasters** plus negative-binomial prediction intervals;
4. **evaluates** forecasts (MAE, RMSE, MAPE) and alerts (precision, recall, event detection, simulated outbreaks) on a strict temporal split: train 2012–2015, test 2016–2017.

Every number and chart below comes from a real end-to-end run, reproduced in a clean Docker build.

> **Read this first: data limits.** The weekly cholera data are **national totals only** (no state-level detail) and cover **2012–2017**. **2013 is under-reported** (16% of WHO's annual total), and the 2016–2017 test period contains **only 3 outbreaks**, so a single outbreak can move a detection metric by 33 points. Treat the results as **directional**: they show how the methods behave on real Nigerian data, not how a deployed national system would perform. Details: [Data](#1-data-and-why-the-weekly-series-comes-from-hdx) and [Limitations](#7-limitations).

---

## 1. Data, and why the weekly series comes from HDX

The WHO GHO API publishes Nigeria's infectious-disease data **only as annual totals**:

| Indicator (GHO code) | Years available for Nigeria |
|---|---|
| Measles reported cases (`WHS3_62`) | 1974–2025 (52 years) |
| Cholera reported deaths (`CHOLERA_0000000002`) | 1970–2016 (45 years) |
| Cholera reported cases / CFR (`CHOLERA_0000000001/3`) | 2012–2016 |
| Meningitis suspected cases / deaths (`MENING_2/1`) | 2009–2014 / 2010–2014 |
| Malaria estimated cases / deaths / incidence | 2000–2024 |
| MCV1 measles vaccine coverage (`WHS8_110`) | 2000–2025 |

Outbreak detection in the Farrington tradition works on **weekly** counts, and annual totals can't show an outbreak *as it starts*. The weekly series therefore comes from HDX: the OCHA **"Cholera Outbreaks in Central and West Africa" regional updates (2012–2017)**. These give weekly reported cholera cases for 17–18 countries, including Nigeria and its neighbours.

The HDX **"Nigeria – Health Indicators"** (`who-data-for-nga`) CSV exports are downloaded too and used to cross-check the API. **113 of 113** shared indicator-year values agree.

**Data quality checks** (`reports/data_quality.json`):

| Year | Weekly platform total | WHO annual total | Ratio |
|---|---:|---:|---:|
| 2012 | 597 | 597 | 1.00 |
| 2013 | 1,084 | 6,600 | **0.16** |
| 2014 | 35,996 | 35,996 | 1.00 |
| 2015 | 5,298 | 5,290 | 1.00 |
| 2016 | 768 | 768 | 1.00 |
| 2017 | 9,013 | (no WHO value) | |

* Nigeria has **no missing weeks**. Gaps elsewhere, for example Liberia (3.2% of weeks), are kept as `NaN` with a `reported = 0` flag and are never zero-filled.
* **2013 is under-reported** in the weekly platform (16% of WHO's total). This is kept as is and documented, because zero-filling or rescaling would invent data.
* The 2017 workbook has an **unlabelled annual-total column** after week 52. The parser drops it; summing it naively would double-count 2017.

**Reproducibility.** `reports/data_manifest.json` (tracked) records the URL, size and SHA-256 of all 19 raw files. `download_data.py` verifies every file and stops if any upstream file has changed; `--accept-new-version` accepts the change and re-pins.

## 2. Epidemiological design

### Leakage prevention
* **Temporal split, never shuffled:** the models train on 2012–2015 and are tested on 2016–2017. The pipeline asserts that the last training week falls before the first test week.
* **Features for week *t* use only weeks ≤ *t*−1:**
  * lags 1–4 and 52;
  * rolling mean, standard deviation and maximum over the previous 4, 8 and 13 weeks;
  * cross-border pressure: last week's cases and the previous 4 weeks' total in **Niger, Cameroon, Chad and Benin**.

  A test changes every value from week *t* onward and checks that week *t*'s features don't move.
* **Seasonality:** `sin/cos(2πk·week/52.18)` harmonics for k = 1, 2 in the ML models, and a seasonal factor in the Farrington model.
* **Farrington baselines exclude the latest 26 weeks**, so an ongoing outbreak can't raise its own threshold; this is tested as well.

### Reference outbreaks (evaluation only)
Nigeria has no open, week-level list of officially declared outbreaks for this period, so a reference is defined retrospectively from **training-period statistics only**. A surge week has **≥ 63 cases**, which is 3 × the 2012–2015 median weekly count of 21. It must also belong to a run of ≥ 2 such weeks; single-week gaps are bridged. This gives 7 events:

| Event | Period | Weeks | Cases | Peak / week | Split |
|---|---|---:|---:|---:|---|
| 1 | Oct 2013 | 4 | 666 | 459 | train |
| 2 | Dec 2013 – Nov 2014 (national epidemic) | 48 | 35,993 | 1,892 | train |
| 3 | Jan 2015 | 5 | 798 | 295 | train |
| 4 | Jun – Oct 2015 | 17 | 2,887 | 482 | train |
| 5 | May – Jul 2017 | 12 | 1,644 | 290 | **test** |
| 6 | Aug – Oct 2017 | 12 | 5,787 | 1,612 | **test** |
| 7 | Dec 2017 | 4 | 1,333 | 465 | **test** |

Event 6 coincides with the large 2017 cholera outbreak in Borno State. 2016 contains no events, which makes it a clean year for counting false alarms.

### Detectors
1. **Farrington-flexible** (Farrington et al. 1996; Noufaily et al. 2013), refitted prospectively for every week:
   * quasi-Poisson GLM `log μ = α + β·time + period`, where the 10-level period factor is a 7-week window around the current calendar week plus nine 5-week blocks;
   * the trend is kept only if significant and not extrapolating past the baseline maximum;
   * past outbreaks are down-weighted (Anscombe residual > 2.58 → weight ∝ s⁻²) and the model is refitted;
   * threshold = negative-binomial (1−α) quantile.
2. **Ridge** (on log1p cases) and 3. **gradient boosting** (Poisson loss):
   * one-week-ahead forecasts from the features above, with count features on the log1p scale;
   * NB2 prediction intervals (variance μ + μ²/θ), with θ estimated from expanding-window out-of-fold forecasts inside the training period.
4. **Seasonal naive** (the same week last year) as the forecasting reference.

**Alert rule** (all detectors): the observed count exceeds the upper bound **and** more than 5 cases were reported in the last 4 weeks (Farrington's minimum-count rule).

### Threshold calibration
For each detector, α ∈ {0.10, 0.05, 0.01, 0.001} is chosen by week-level F1 on **training-period** alerts only:
* Farrington: a prospective run over 2014–2015;
* ML models: out-of-fold forecasts.

All three detectors selected **α = 0.10**, because the training years are dominated by the 2014 epidemic, which rewards sensitivity. The test years are never used for tuning.

## 3. Results (real run; source: [`reports/surveillance_metrics.json`](reports/surveillance_metrics.json))

### One-week-ahead forecasts, test 2016–2017 (104 weeks)

| Model | MAE | RMSE | MAPE (weeks with ≥ 1 case) |
|---|---:|---:|---:|
| Seasonal naive | 127.2 | 260.0 | 712% |
| Farrington-flexible (expected count) | 392.5 | 535.4 | 7,349% |
| **Ridge** | **65.9** | 177.1 | **220%** |
| Gradient boosting | 71.5 | **161.8** | 380% |

MAPE is dominated by weeks with 1–5 cases, where an error of a few cases becomes hundreds of percent. MAE and RMSE are the more informative measures for these counts.

### Outbreak alerts, test 2016–2017

| Detector | Alert weeks | Week precision | Week recall | Week F1 | Events detected | Median delay to first alert | False alerts in quiet 2016 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Farrington-flexible | 9 | **1.00** | 0.32 | **0.49** | 2 / 3 | 1.5 weeks | **0** |
| Ridge | 27 | 0.41 | **0.39** | 0.40 | **3 / 3** | **0 weeks** | 14 |
| Gradient boosting | 26 | 0.31 | 0.29 | 0.30 | **3 / 3** | **0 weeks** | 14 |

### Simulated outbreaks injected into the real 2016 series

The study follows Noufaily et al. Each outbreak has a total size ~ Poisson(k × 82.5), where 82.5 is the standard deviation of non-outbreak training weeks; case timing follows a lognormal(0, 0.5) week offset. There are 100 replicates per k.

**POD** (probability of detection) is the share of replicates with an alert during the injected weeks. The **null rate** is the share that alert in the same weeks *without* any injection.

| k (mean size) | Farrington POD / null | Ridge POD / null | Gradient boosting POD / null |
|---|---|---|---|
| 0.5 (41 cases) | 0.00 / 0.00 | 0.57 / 0.52 | 0.63 / 0.55 |
| 1 (82) | 0.00 / 0.00 | 0.86 / 0.65 | 0.78 / 0.61 |
| 2 (165) | 0.00 / 0.00 | 1.00 / 0.69 | 0.84 / 0.66 |
| 4 (330) | 0.00 / 0.00 | 1.00 / 0.67 | 0.94 / 0.69 |
| 8 (660) | 0.01 / 0.00 | 1.00 / 0.80 | 0.97 / 0.77 |

The original design used k = 2, 4, 8. Sizes 0.5 and 1 were added after the ML detectors saturated at k ≥ 2, and the null rate was added because high POD alone was misleading.

### Annual check (WHO GHO)
A prospective quasi-Poisson threshold (99%, previous 10 years, log-linear trend) flags:
* **2013 for measles**, out of 46 years evaluated;
* **1981, 1984, 1991 and 2010 for cholera deaths**, out of 36 years evaluated.

Nigeria had major cholera epidemics in 1991 and 2010. The cholera case-fatality rate (deaths/cases) ranged from **2.1% (2014) to 4.2% (2016)** and matches WHO's reported CFR. That is 2–4 times the < 1% target for cholera, which points to gaps in access to treatment.

![Outbreak detection trends](reports/outbreak_detection_trends.png)

![Forecast residuals](reports/forecast_residuals.png)

### Interpretation

* **A classic sensitivity–specificity trade-off.** Farrington never raised a false alarm (precision 1.00, zero false alerts in quiet 2016) but missed the May–July 2017 wave and flagged only 32% of surge weeks. Both ML detectors caught all three 2017 outbreaks (Ridge in each outbreak's first week; gradient boosting in the first week of two and the fourth week of the August–October outbreak), but each raised false alarms in 14 of 52 quiet weeks, about one every 4 weeks. In practice that alert rate would quickly wear out a response team.
* **Farrington is undermined by its baseline, not by a bug.** Its 2016 baseline contains the 2014 national epidemic (36,000 cases, about 70% of the whole series). That inflates the dispersion (φ = 435–588), so outbreak down-weighting barely engages, and the expected counts (300–1,400/week in early 2016) far exceed reality (~15/week). This known weakness of history-based thresholds after a mega-epidemic explains both its high forecast error and its inability to detect simulated outbreaks of up to ~660 cases. Using more years of history, or stronger outbreak down-weighting, are the standard remedies.
* **The ML detectors' advantage on small outbreaks is mostly illusory.** At k ≤ 1, their POD barely exceeds the rate at which the same weeks alert anyway (for example, 0.57 vs 0.52). A genuine advantage appears from about k = 1–2 for Ridge.
* **Learned models forecast better than the seasonal reference.** Ridge roughly halves the seasonal-naive MAE (65.9 vs 127.2). Their errors are concentrated in outbreak onset weeks, the positive residual spikes in the second chart, and a one-week-ahead model can only follow a surge, not anticipate it.
* **Treat these results as directional.** The test period has only 3 events, so one event moves event recall by 33 points. The 2013 under-reporting in the training data is a further limitation.

### Fixes made during development
The first run exposed two specification errors in the ML detectors, both corrected before the results above:
1. Ridge predicts log(cases), but its lag features were raw counts, so epidemic-sized lags extrapolated exponentially. Out-of-fold forecasts averaged 79,000 vs an observed 326. **Fix:** count features now enter on the log1p scale.
2. A single quasi-Poisson dispersion (φ = 66,598) collapsed the negative-binomial quantile to 0 for small forecasts, which caused 81 alerts in 104 weeks. **Fix:** NB2 intervals with a moment-estimated θ.

The Farrington implementation and the reference-outbreak definition were not changed after seeing test results.

## 4. Repository layout

```
.
├── Dockerfile                    # download → preprocess → models → pytest (CPU only)
├── requirements.txt              # pinned versions
├── README.md
├── src/
│   ├── download_data.py          # GHO API + HDX downloads, SHA-256 manifest, --accept-new-version
│   ├── preprocess.py             # weekly panel, leakage-free features, reference outbreaks, annual panel, QA
│   └── surveillance_model.py     # Farrington-flexible, Ridge, GBM, calibration, evaluation, simulation, charts
├── tests/
│   └── test_surveillance.py      # 14 tests: temporal leakage, alert thresholds, end-to-end
├── reports/                      # tracked outputs of the real run
│   ├── surveillance_metrics.json
│   ├── data_quality.json
│   ├── data_manifest.json        # URL + SHA-256 of all 19 raw files
│   ├── outbreak_detection_trends.png
│   └── forecast_residuals.png
└── data/                         # git-ignored; recreated by the scripts
    ├── raw/                      # 11 GHO JSON, 2 HDX WHO CSV, 6 HDX weekly cholera XLSX
    └── processed/                # nigeria_surveillance_panel.parquet, regional_cholera_weekly.parquet,
                                  # nigeria_annual_indicators.parquet
```

## 5. Running it

### Locally (Python 3.13, CPU)

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
python src/download_data.py
```

```bash
python src/preprocess.py
```

```bash
python src/surveillance_model.py
```

```bash
python -m pytest -v
```

The model step takes about 50 seconds, most of it the simulation study; `--no-simulation` skips it. If WHO or HDX have republished a file since the manifest was pinned, `download_data.py` stops and names the changed files. To accept the new versions, run:

```bash
python src/download_data.py --accept-new-version
```

### Docker

```bash
docker build -t nigeria-epidemic-surveillance-ml .
```

```bash
docker run --rm -v "$PWD/reports:/app/reports" nigeria-epidemic-surveillance-ml
```

The container downloads and verifies the data, preprocesses it, runs the models, then runs the tests, and exits non-zero on any failure. If Docker Hub rate-limits the base image, add `--build-arg BASE_IMAGE=mirror.gcr.io/library/python:3.13-slim`.

## 6. Tests

`pytest` runs 14 tests. All of them pass, both locally and in Docker.

1. **Chronological order and no future leakage:**
   * changing week *t* and later weeks leaves week *t*'s features unchanged;
   * lag and rolling windows are aligned correctly;
   * neighbour features are lagged;
   * the Farrington baseline ignores the latest 26 weeks and the future;
   * the real split is chronological, monotonic and gap-free.
2. **Alert thresholds:**
   * the alert rule fires only above the upper bound and with > 5 cases in 4 weeks;
   * negative-binomial bounds cover the mean and widen as α falls;
   * a simulated count above the Farrington upper bound alerts while a normal count doesn't;
   * an injected 3-week outbreak in a synthetic series is detected in all three weeks with no earlier alerts;
   * the reference-event labelling is correct.
3. **End to end:**
   * the full pipeline runs on the processed Nigeria panel and writes valid metrics and charts;
   * Ridge, gradient boosting and Farrington produce finite, non-negative predictions and thresholds.

## 7. Limitations

* The weekly data are national totals from a regional platform. They end in 2017 and are under-reported in 2013. State-level Nigeria CDC data would allow sub-national detection but aren't published in machine-readable form.
* Reference outbreaks are threshold-defined, not officially declared, and the test period contains only 3 events.
* The ML detectors are trained once, without retraining as new data arrive; a real deployment would update them weekly. Farrington, by design, refits every week.
* Annual WHO series support only coarse epidemic-year flags, not early detection.

## Data sources & licences

* **WHO Global Health Observatory:** [ghoapi.azureedge.net](https://ghoapi.azureedge.net/api/), © WHO, licensed under [CC BY-NC-SA 3.0 IGO](https://creativecommons.org/licenses/by-nc-sa/3.0/igo/) (attribution, non-commercial, share-alike); see the [WHO data policy](https://www.who.int/about/policies/publishing/data-policy).
* **HDX, "Nigeria – Health Indicators"** (WHO data, same CC BY-NC-SA 3.0 IGO licence): [data.humdata.org/dataset/who-data-for-nga](https://data.humdata.org/dataset/who-data-for-nga).
* **HDX, "Cholera Outbreaks in Central and West Africa" regional updates 2012–2017:** Regional Cholera Platform in West and Central Africa, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), e.g. [2017 update](https://data.humdata.org/dataset/cholera-outbreaks-in-central-and-west-africa-2017-regional-update).

The raw data are not redistributed here; `src/download_data.py` fetches them from WHO and HDX at run time. Because the WHO data are non-commercial, this repository is a non-commercial research and portfolio project.

> Farrington CP, Andrews NJ, Beale AD, Catchpole MA. A statistical algorithm for the early detection of outbreaks of infectious disease. *J R Stat Soc A* 1996;159:547–563.
>
> Noufaily A, Enki DG, Farrington P, et al. An improved algorithm for outbreak detection in multiple surveillance systems. *Stat Med* 2013;32:1206–1222.

## License

The code in this repository is released under the [MIT License](LICENSE), Copyright (c) 2026 Nelly Eke Okoroafo. The MIT License covers the code only. The datasets and pretrained models it downloads remain under their own licences and terms of use, as listed above.
