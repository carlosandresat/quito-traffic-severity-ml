# Weather and Crash Severity in Quito: ANT Crash Records and REMMAQ Hourly Weather

Code of the master's thesis *Aprendizaje automático para predecir severidad de siniestros en Quito
utilizando datos ANT y REMMAQ* (Universidad Internacional del Ecuador, 2026). The repository builds
a crash-level dataset that links the road crashes recorded by the Agencia Nacional de Tránsito
(ANT) in the Metropolitan District of Quito (DMQ) to the hourly weather measured by the Red
Metropolitana de Monitoreo Atmosférico de Quito (REMMAQ), and tests whether the observed weather
improves the prediction of crash severity beyond the hour, the date and the place.

**Authors:** Carlos Andrés Arévalo Torres, Marcela Azucena Venegas Espinosa, Johana Katerine Erazo
Enriquez and Luis Adrián Mena Vélez. Maestría en Ciencia de Datos y Máquinas de Aprendizaje con
Mención en Inteligencia Artificial, Universidad Internacional del Ecuador (UIDE).

---

## Contents

1. [Summary](#1-summary)
2. [Data and sources](#2-data-and-sources)
3. [Study design](#3-study-design)
4. [Data pipeline](#4-data-pipeline)
5. [Modeling layer](#5-modeling-layer)
6. [Main results](#6-main-results)
7. [Installation](#7-installation)
8. [Reproducibility](#8-reproducibility)
9. [Data availability](#9-data-availability)
10. [Tests](#10-tests)
11. [Correspondence with the written thesis](#11-correspondence-with-the-written-thesis)
12. [Limitations](#12-limitations)
13. [Repository layout](#13-repository-layout)
14. [Citation and license](#14-citation-and-license)

---

## 1. Summary

The study links 43,244 geolocated crashes recorded in the DMQ from January 2017 to July 2026 to the
hourly weather of the nearest operating REMMAQ station and predicts a three-level severity
(property damage only, injuries, at least one fatality). A baseline model with time and aggregated
location is compared with an enriched model that adds the weather, expressed as departures from
the climatology of the station, month and hour. Four learners are evaluated on four
expanding-origin folds (2022–2025) and on a single test period (January–July 2026). The
pre-specified difference in macro F1 between the two models is +0.0002 (95 % CI −0.0067 to
+0.0074); with the uncertainty of the decision rule, the learner selection and the training seed,
the result is summarized as no detectable improvement rather than as demonstrated equivalence.

---

## 2. Data and sources

- **ANT, crash statistics portal.** One record per crash: WGS84 coordinates, date and hour, parish
  and address, control entity, crash type, probable cause, vehicles by type, injured and dead. A
  CSV file covers January 2017 to September 2023, and cumulative yearly workbooks cover 2024, 2025
  and 2026 (to July).
- **REMMAQ, Secretaría de Ambiente del DMQ.** Validated hourly series of nine stations
  (Belisario, Carapungo, Centro, Cotocollao, El Camal, Guamaní, Los Chillos, San Antonio and
  Tumbaco): temperature, precipitation, relative humidity, wind speed and direction, pressure and
  solar radiation, from 2017-01-01 00:00 to 2026-07-31 23:00. Station coordinates, altitudes and
  orographic zones are in `config/stations_config.py`.
- **Geoportal Metropolitano de Quito.** Delimitation of the zonal administrations (memorandum
  GADDMQ-SGCTGYP-2025-0799-M, September 2025 release). Its outer boundary is versioned as
  `config/dmq_boundary.geojson` (4,215 km²); `src/build_dmq_boundary.py` rebuilds it and only
  needs to be run if a new delimitation is published.

**Target.** Severity is 2 if at least one person died, 1 if nobody died and at least one person
was injured, and 0 otherwise:

| Class | Description | Crashes | % |
| --- | --- | ---: | ---: |
| 0 | Property damage only | 22,799 | 52.72 |
| 1 | Injuries, no fatality | 18,068 | 41.78 |
| 2 | At least one fatality | 2,377 | 5.50 |
| | Total | 43,244 | 100.00 |

**Partitions.** `train` 2017–2024 (36,901 crashes, 5.12 % fatal), `val` 2025 (3,987, 7.88 %) and
`test` January–July 2026 (2,356, 7.39 %). Partitions are temporal; random splits are never used.

---

## 3. Study design

- **Prediction moment.** Severity is predicted at the moment the crash occurs. Only information
  available at that instant enters the main specification: time, aggregated location and, in the
  enriched model, the weather. Crash type and vehicle counts are recorded when the crash is
  attended, so they enter only a dispatch-scenario sensitivity analysis. The probable cause is
  recorded afterwards and is partly an administrative attribution of the weather, so it enters no
  model.
- **Weather as anomalies.** Station, month and hour account for between half and nearly all of
  the variance of temperature, radiation, humidity, wind and pressure, and the baseline already
  knows all three.
  Raw values would credit the weather block with diurnal, seasonal and spatial information. The
  enriched model therefore receives departures from a station × month × hour climatology fitted
  on the hourly series of the training years of each fold, so the contribution of the weather is
  the information it carries beyond the hour, the date and the place. Precipitation enters
  untransformed.
- **Weather of the previous hourly mark.** After harmonization, a REMMAQ mark summarizes the hour
  that follows it. The mark of the crash hour therefore describes mostly the period after the
  crash, whereas the previous mark ends when the crash hour begins. The crash-hour mark is a
  sensitivity analysis.
- **Aggregated space only.** Location enters as a 5 km cell, the nearest station, the distance to
  it and the training exposure of the 2 km cell. Raw coordinates are not used, because a large
  share of the early records is geocoded to administrative centroids.
- **No data-quality indicators as features.** How the weather was assigned (direct or fallback),
  how many variables are missing, the altitude of the supplying station and the distance to it
  carry no severity signal of their own, but they differ between periods because station outages
  differ between years. They are used only to define a sensitivity subset (directly assigned
  weather) and strata of the results.
- **Selection on the validation year, never on the evaluated year.** Choosing the learner, its
  hyperparameters or the decision rule on the data that measure performance would bias that
  measure (Varma & Simon, 2006). In every fold the last training year plays the role that 2025
  plays for the final test, and the model evaluated is the one whose decision stage was fitted
  there, without refitting.
- **A null result is informative.** The equivalence margin and the reading of every outcome were
  fixed before the confirmatory run, and a difference indistinguishable from zero was declared in
  advance to be a valid finding. The interval and the power of the equivalence test are reported,
  not only a point estimate.

---

## 4. Data pipeline

```bash
python src/run_pipeline.py
```

1. **`src/ingest_ant.py`** reads the CSV and the latest workbook of each year (the workbooks are
   cumulative), homologates the schema and the categories (`config/category_mappings.py`), checks
   every hour against the published hourly period, voids the December 2024 coordinates copied
   from January 2024, masks the overwritten taxonomy of March 2020, keeps the crashes inside the
   official boundary, flags centroid geocoding and unreadable hours, and derives the severity.
   Output: `data/processed/ant_accidents_quito_unified.parquet`.
2. **`src/ingest_remmaq.py`** reads the hourly workbooks of the nine stations, snaps the drifting
   timestamps to the hour under two checks, harmonizes the hourly convention, builds a continuous
   grid per station and computes the rain and temperature lags without filling missing hours.
   Output: `data/processed/remmaq_meteorology_hourly.parquet` (755,784 station-hours).
3. **`src/spatiotemporal_join.py`** orders the stations by Haversine distance and assigns to each
   crash the nearest one that reported temperature and precipitation for that hour, without
   imputing missing readings; it records the station, the distance, the altitude difference and
   the orographic zone, and assigns the partition. Output:
   `data/processed/integrated_traffic_weather_quito.parquet` (43,244 crashes, 58 columns).
4. **`verify_integrated_dataset`** (`src/run_pipeline.py`) asserts containment in the boundary,
   the severity identity, partition isolation, the consistency of the weather assignment, the
   annual weather coverage and the absence of an undocumented monthly overwrite of the taxonomy. A
   failed assertion stops the run.

Weather assignment: 89.25 % direct, 10.74 % fallback (another station) and 0.01 % without data (5
crashes). The distance to the station that supplied the weather has a mean of 3.26 km, a median
of 2.76 km and a 90th percentile of 5.42 km. Meteorological values may be missing and are left as
such in the dataset; imputation belongs to the modeling layer.

The exploratory figures and tables of `reports/` are produced by `python src/run_eda.py`, which
reads the integrated dataset.

---

## 5. Modeling layer

| Step | Module |
| --- | --- |
| Predictors and their governance | `src/features.py` |
| Station × month × hour climatology and anomalies | `src/climatology.py` |
| Expanding-origin folds and the single test | `src/folds.py` |
| Decision stage | `src/decision.py` |
| Training, contrast and run metadata | `src/train_models.py` |
| Analyses on the saved predictions | `src/posthoc.py` |
| Grouped TreeSHAP | `src/shap_blocks.py` |
| Associative tool | `src/associative.py` |

**Baseline and enriched models.** Multinomial logistic regression, Random Forest, XGBoost and
LightGBM, each in the two configurations. Both configurations share the folds, the seed, the
hyperparameters and the decision procedure, with balanced class weights. Every data-dependent step
(climatology, cell exposure, imputation, scaling, encoding, class weights, hyperparameters, prior
rescaling, calibration, decision weights) is fitted without the evaluated period. Missing weather
values take the climatology of their station, month and hour (an anomaly of zero), without
missing-value indicators.

**Folds and single test.** Four expanding-origin folds, trained from 2017 and evaluated on 2022,
2023, 2024 and 2025 (13,692 crashes, 1,083 fatal). In each fold the last training year is the
validation year. The single test fits up to 2024, validates on 2025 and evaluates January–July
2026. Months without valid source data are never evaluated (`docs/data_quality.md`, section 14).

**Decision stage.** On the validation year: rescaling of the probabilities to the class prior of
that year (Saerens et al., 2002), temperature scaling and per-class decision weights that maximize
macro F1. The model is not refitted. Because the weights are fitted last, prior rescaling and
temperature change the calibration, not the decided classes.

**Pre-specified contrast.** The learner is one more hyperparameter: in each fold the learner and
its hyperparameters are chosen on the validation year by the mean macro F1 of both
configurations. The statistic is the mean over the folds of the difference in macro F1 (enriched
minus baseline), with a paired bootstrap that resamples evaluated days, because crashes of the
same day share the weather. It is read against an equivalence margin of ±0.01 with the 90 %
interval (Lakens et al., 2018). Secondary contrasts: log loss and the PR-AUC of the fatal class,
and each learner apart, with Holm's correction.

```bash
python src/train_models.py                                # main specification
python src/train_models.py --first-train-year 2019        # window 2019-2024
python src/train_models.py --first-train-year 2022        # window 2022-2024
python src/train_models.py --raw-weather                  # raw weather, not anomalies
python src/train_models.py --crash-hour-weather           # weather of the crash-hour mark
python src/train_models.py --independent-hyperparameters  # one candidate per configuration
python src/train_models.py --dispatch-scenario            # crash type and vehicle counts
python src/train_models.py --direct-assignment-only       # directly assigned weather only
python src/train_models.py --smote-nc                     # SMOTE-NC, not class weights
python src/train_models.py --no-class-weights             # no class weights
python src/train_models.py --placebo-weather 1            # weather exchanged between days
python src/train_models.py --feature-set timeonly         # minimal baseline: hour and day
python src/train_models.py --feature-set spaceonly        # minimal baseline: place
python src/train_models.py --seed 20261025                # another training seed
python src/train_models.py --holdout                      # single test of 2026
python src/train_models.py --summarize-only               # contrast from saved results
```

Other options: `--models` (subset of learners), `--n-candidates` (hyperparameter candidates per
learner and fold, default 12) and `--bootstrap` (replicates, default 2,000). Each run writes, under
a label built from its options (`ExperimentConfig.label`), the tuning scores, the per-fold
metrics, the contrast tables (`contrast_primary_<label>.csv`, `contrast_secondary_<label>.csv`,
`contrast_selection_<label>.csv`) and a metadata file to `reports/modeling/`, and the validation
and evaluation probabilities to `data/modeling/`. A test run is refused for a learner whose
results of an earlier test run are present in those two directories; the protection relies on
those files.

**Analyses on the saved predictions.** `src/posthoc.py` fits no model. None of its analyses was
pre-specified with the contrast, and none replaces its reading.

```bash
python src/posthoc.py refit --label anomalies --replicates 1000   # rule refitted
python src/posthoc.py refit --label anomalies --replicates 400 --candidates
python src/posthoc.py mixture --label anomalies anomalies_c12_b2000_s20261025 ...
python src/posthoc.py table --label anomalies      # conditional intervals
python src/posthoc.py describe --label anomalies   # calibration, operating point
python src/posthoc.py readings --label anomalies   # fixed readings
```

`refit` resamples the validation and evaluated days, refits the decision rule in each replicate
and repeats the selection of the learner; with `--candidates` it also repeats the selection of
the hyperparameters. `mixture` pools the runs that differ only in the training seed.

**SHAP.** `python src/shap_blocks.py --label anomalies` refits the enriched model selected in each
fold, checks that it reproduces the saved probabilities and computes path-dependent TreeSHAP
values (Lundberg et al., 2020), grouped into time, place, rain and the rest of the weather. The
share of the weather block is read next to its share in the placebo runs. Test runs are refused.

**Associative tool.** `python src/associative.py` fits, for one weather exposure at a time, a
multinomial logit of severity with property damage as reference, adjusted for hour, weekday,
month, nearest station and year over 2019–2024, with standard errors clustered by date and Holm's
correction over the 14 odds ratios. It is separate from the predictive models. The control entity
is not adjusted for, because it depends on the outcome (`docs/data_quality.md`, section 13); a
sensitivity table adds it. Output: `reports/tables/table5_associative_odds_ratios*.tex`.

---

## 6. Main results

The figures below repeat those of chapter 4 of the thesis. Each comes from the file named, under
`reports/modeling/`, written by the runs of the frozen code (section 8); those files are not
versioned (section 9).

- **Pre-specified ΔF1-macro, mean of the four folds** (`contrast_primary_anomalies.csv`; thesis
  4.3.1): +0.0002, 90 % CI −0.0056 to +0.0061, 95 % CI −0.0067 to +0.0074. Read as "equivalent"
  at ±0.01.
- **Same, with the rule refitted and the learner reselected in each replicate**
  (`posthoc_refit_summary_anomalies_r1000.csv`; thesis 4.3.2, Table 14): 95 % CI −0.0099 to
  +0.0098.
- **Ten training seeds, mixture interval** (`posthoc_mixture_anomalies.csv`; thesis 4.3.2,
  Table 14): mean 0.0000, 95 % CI −0.0122 to +0.0107.
- **Headline** (thesis 4.3.2): no detectable improvement, not demonstrated equivalence.
- **2026 test** (`contrast_primary_anomalies_holdout.csv`,
  `posthoc_refit_summary_anomalies_holdout_r1000.csv`; thesis 4.6): ΔF1-macro +0.0153; 95 % CI
  with the rule refitted and the learner reselected −0.0256 to +0.0235, compatible with the folds.

---

## 7. Installation

Python 3.12 or later is required (xgboost 3.4.1 and shap 0.54.1 require it); the models were
trained with Python 3.13.18.

```bash
git clone https://github.com/carlosandresat/quito-traffic-severity-ml.git
cd quito-traffic-severity-ml
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` states which pinned versions are those of the training environment.

---

## 8. Reproducibility

- **Frozen code.** Every model run and every analysis of the thesis was executed from commit
  `ed8e170`, which carries the tags `freeze-training-v1` (model runs) and `freeze-analysis-v1`
  (analyses on the saved predictions and SHAP). Later commits change documentation,
  comments and the text of one error message only.
- **Environment.** Python 3.13.18 with the versions of `requirements.txt`; the models were trained
  on an AMD EPYC 7B12 processor with 8 cores and no GPU, with XGBoost on 4 fixed threads.
- **Exact reproduction requires the same class of machine.** Within one class of machine the
  results are exactly reproducible. On another processor, the logistic regression and Random
  Forest reproduce their predictions, whereas LightGBM and XGBoost may not. A short control run
  (`python src/train_models.py --n-candidates 2`, label `anomalies_c2_b2000_s20261024`) gave the
  content hash `b43cca5003aea00334e13e4e1e75153fdf654312526b58b5e38d3c6c2e5ddba3`
  (`session_canary` in `src/train_models.py`). A new session reproduces the reported runs only if
  its control run gives the same hash. The hash of the session is passed to every run through the
  environment variable `SEVERITY_SESSION_CANARY` and recorded in its metadata.
- **Run metadata.** Every run of `src/train_models.py` records the commit, its tags and whether
  tracked files were modified; the full configuration and search spaces; the Python version, the
  key package versions and the full list of installed packages; the platform, processor, CPU
  model, cores and thread variables; the SHA-256 of the inputs and of every prediction file (bytes
  and content); the session hash; and the start time and duration. `src/posthoc.py` records its
  command, labels, commit, inputs with their SHA-256, settings and duration.
- **Data fingerprints.** The runs used the integrated dataset with SHA-256
  `0b94921fdf7f65d12c0820529fce2d1ef6b5aef15af0709b9d1474a204347eb1` and the hourly REMMAQ series
  with SHA-256 `e8ce834f469e7f6522fb591e298239dece442c012e60a12247b0d3816f12ca4b`. Every run
  records the SHA-256 of its inputs, so a rebuilt dataset can be compared with the one analysed.
- **Single test.** The 2026 test was run once. The code refuses a second test run while the
  results of the first are present in the output directories.

---

## 9. Data availability

The source data are public, but they are not redistributed here: no raw file, processed dataset
or prediction file is versioned (`.gitignore`). The only exceptions are the record-level content
of the interactive map described at the end of this section and the first three rows of the
integrated dataset printed in the exploratory notebook. To rebuild the dataset, download the
sources and place them as follows:

- **ANT crash records** (Agencia Nacional de Tránsito, n.d.): https://www.ant.gob.ec/estadisticas/
  → `data/raw/transito/ANT/`.
- **REMMAQ hourly series** (Secretaría de Ambiente del Distrito Metropolitano de Quito, n.d.):
  https://datosambiente.quito.gob.ec → `data/raw/clima/REMMAQ/`.
- **Zonal administrations** (Secretaría General de Coordinación Territorial, Gobernabilidad y
  Participación, 2025): https://geoportal.quito.gob.ec/ → `data/raw/limites/`, needed only to
  rebuild the boundary.

The ingestion modules also accept `data/raw/ANT`, `data/raw/REMMAQ` and
`../datasets/<transito|clima>/`. After `python src/run_pipeline.py`, the SHA-256 of the two
processed files can be compared with the fingerprints of section 8. The portals may publish
revised files; a different fingerprint means a different dataset.

The repository versions the district boundary, the exploratory figures, the LaTeX tables of
aggregated results and one interactive map, `reports/figures/interactive_accident_risk_map.html`,
generated by `src/run_eda.py`. Unlike the other figures, the map embeds record-level information
taken from the sources: the location of each of the 2,377 fatal crashes with its crash
identifier, date, time, probable cause and assigned weather, and the locations of a random sample
of 4,000 crashes (heat-map layer). It corresponds to the dataset whose fingerprints are given in
section 8, it is an exploratory aid rather than an input to any model, and its content remains
subject to the terms of the ANT and REMMAQ publishers. Running `src/run_eda.py` on newer source
releases overwrites it.

---

## 10. Tests

```bash
python -m pytest tests -q
```

Synthetic tests run without data. Integrity tests over the processed files are skipped when those
files are absent.

- `test_ant_ingestion.py`: coordinate invalidation, cross-month coordinate copies, category
  homologation, unreadable-hour and centroid flags.
- `test_remmaq_hourly.py`: timestamp drift tolerance, hourly convention, grid continuity, lags on
  a time basis, solar-radiation signature of the convention in every year.
- `test_spatiotemporal_join.py`: lookup keys, matching a crash to the mark of its hour,
  orographic metadata.
- `test_dmq_boundary.py`: boundary closure, orientation and area, stations inside, neighbouring
  towns outside, point-in-boundary filter.
- `test_integrated_dataset.py`: schema, taxonomies, severity identity, partitions, weather
  coverage, monthly volume, masked March 2020 taxonomy.
- `test_eda_statistics.py`: Holm adjustment and the rain indicator.
- `test_climatology.py`: anomalies remove the station and diurnal signal, the fit never sees later
  years, sparse cells fall back to coarser means.
- `test_decision.py`: macro F1, prior rescaling, temperature, decision weights, calibration error.
- `test_modeling_design.py`: no forbidden column, baseline nested in the enriched model,
  imputation, folds and their sizes, sensitivity windows, single test, reproducibility of the four
  learners on the same machine, selection on validation only, day-block bootstrap, readings of the
  contrast.
- `test_posthoc.py`: the vectorized rule matches the decision stage, replicates with the rule and
  the candidates refitted, conditional tables, the seed mixture and its refusal of runs trained by
  different code, fixed readings.
- `test_shap_blocks.py`: every feature belongs to one block, block shares, replacement of the
  logistic regression, reproduction check before any explanation, refusal of test runs.
- `test_associative.py`: multinomial logit against scikit-learn, clustered standard errors,
  default adjustment set, sensitivity tables, main table on the dataset.

---

## 11. Correspondence with the written thesis

Module names are those of `src/`; output files are written to `reports/modeling/` unless stated.

- **3.3.1 Pipeline architecture** (*Arquitectura del pipeline de integración*):
  `run_pipeline.py` · `main` → `data/processed/*.parquet`.
- **3.3.2 Spatiotemporal integration and temporal partition:** `ingest_ant.py` ·
  `run_ant_ingestion`; `ingest_remmaq.py` · `run_remmaq_ingestion`; `spatiotemporal_join.py` ·
  `assign_hierarchical_weather`, `assign_temporal_splits` → the three parquet files.
- **3.3.3 Variable dictionary and coverage:** `spatiotemporal_join.py` ·
  `add_orographic_metadata`; `run_pipeline.py` · `verify_climate_coverage`.
- **3.3.4 Data quality and known limitations:** `ingest_ant.py` ·
  `invalidate_pasted_coordinates`, `mask_overwritten_march_2020_taxonomy`,
  `flag_clustered_coordinates`; `ingest_remmaq.py` · `to_hour_beginning_convention`;
  `run_pipeline.py` · `verify_integrated_dataset` → `docs/data_quality.md`.
- **3.3.5 Reproducibility of the execution environment:** `requirements.txt`.
- **3.4.1 Selection and governance of the predictors:** `features.py` · `feature_columns`,
  `build_feature_frame`, `previous_hour_weather`; `climatology.py` · `StationClimatology`.
- **3.4.2 Learners considered:** `train_models.py` · `SeverityModel`, `SEARCH_SPACES`,
  `candidate_params` → `*_tuning_<label>.csv`.
- **3.4.3 Validation strategy:** `folds.py` · `expanding_folds`, `holdout_fold`;
  `train_models.py` · `fold_frames`.
- **3.4.4 Class imbalance, metrics and hypothesis test:** `decision.py` · `DecisionRule`;
  `train_models.py` · `evaluation_metrics`, `pooled_bootstrap_contrast`, `contrast_reading`,
  `confirmatory_contrast`, `trivial_references` → `contrast_primary_<label>.csv`,
  `contrast_secondary_<label>.csv`.
- **3.4.5 Execution conditions and leakage control:** `train_models.py` · `fold_frames`,
  `run_metadata`, `main`; `features.py` → `run_metadata_<label>_*.json`.
- **3.4.6 Explainability:** `shap_blocks.py` · `explain_run`, `block_shares` →
  `shap_*_<label>.*`.
- **3.4.7 Associative tool:** `associative.py` · `associative_table` →
  `reports/tables/table5_associative_odds_ratios*.tex`.
- **4.1 Verification of the runs:** `train_models.py` · `session_canary`, `content_sha256`,
  `run_metadata`; the reproduction check of `shap_blocks.py` → metadata files.
- **4.2 Baseline model:** `train_models.py --feature-set timeonly|spaceonly`; `posthoc.py
  describe` · `calibration_table`, `operating_point`; `posthoc.py readings` · `baseline_reading`
  → `posthoc_calibration_*`, `posthoc_readings_*`.
- **4.3.1 Pre-specified contrast:** `train_models.py` · `confirmatory_contrast` →
  `contrast_primary_anomalies.csv`.
- **4.3.2 Uncertainty of the procedure:** `posthoc.py refit` (also with `--candidates`) ·
  `refit_replicates`; `posthoc.py mixture` · `seed_mixture` → `posthoc_refit_summary_*`,
  `posthoc_mixture_*`.
- **4.3.3 Sensitivity specifications:** options of `train_models.py`; `posthoc.py table` →
  `contrast_primary_anomalies_<option>.csv`, `posthoc_table_*`.
- **4.3.4 Placebo control:** `train_models.py --placebo-weather` · `placebo_weather` →
  `contrast_primary_anomalies_placebo<k>.csv`.
- **4.3.5 Results by stratum:** `posthoc.py refit` · `strata_table`, `summarize_refit` →
  `posthoc_refit_*`.
- **4.4 SHAP interpretation:** `shap_blocks.py` → `shap_shares_*`, `shap_mean_*`.
- **4.5 Association between weather and severity:** `associative.py` →
  `reports/tables/table5_associative_odds_ratios*.tex`.
- **4.6 Single test of 2026:** `train_models.py --holdout`; `posthoc.py readings` ·
  `holdout_compatibility` → `contrast_primary_anomalies_holdout.csv`,
  `posthoc_readings_anomalies.csv`.
- **Appendix A:** as for 4.2 to 4.6.
- **Appendix B (provenance):** `run_metadata`, `session_canary`; tags `freeze-training-v1` and
  `freeze-analysis-v1` → metadata files.

**Glossary.** Term used here, term of the thesis and name in the code.

| Term | Thesis | Code |
| --- | --- | --- |
| baseline model | *modelo base* | configuration `"base"` |
| enriched model | *modelo enriquecido* | configuration `"enriched"` |
| expanding-origin folds | *pliegues de origen expansivo* | `expanding_folds`, `TemporalFold` |
| validation year | *año de validación* | validation period (`fold_frames`) |
| evaluated year | *año evaluado* | `eval_year` |
| decision stage | *etapa de decisión* | `src.decision`, `DecisionRule` |
| prior rescaling | *reescalado de la probabilidad a priori* | `rescale_prior` |
| temperature scaling | *escalado por temperatura* | `fit_temperature` |
| per-class decision weights | *pesos de decisión por clase* | `fit_decision_weights` |
| pre-specified contrast | *contraste preespecificado* | `confirmatory_contrast` |
| equivalence margin | *margen de equivalencia* | `EQUIVALENCE_MARGIN` |
| day-block bootstrap | *remuestreo por días* | `pooled_bootstrap_contrast` |
| seed mixture | *mezcla de semillas* | `seed_mixture` |
| dispatch scenario | *escenario de despacho* | `dispatch_scenario` |
| placebo control | *control por placebo* | `placebo_weather` |
| minimal baselines | *líneas mínimas* | `feature_set` `"timeonly"`, `"spaceonly"` |
| trivial references | *referencias sin entrenamiento* | `trivial_references` |
| single test | *prueba única* | `holdout`, `holdout_fold` |
| climatology, anomaly | *climatología, anomalía* | `StationClimatology`, `*_anom` |
| previous hourly mark | *marca horaria anterior* | `previous_hour_weather` |
| fallback assignment | *asignación de respaldo* | `asignacion_clima == "fallback"` |
| control entity | *ente de control* | `control_entity`, `ente_control` |
| associative tool | *herramienta asociativa* | `src.associative` |
| session hash | *huella de control* | `session_canary` |

The code calls the pre-specified contrast "confirmatory contrast" (`confirmatory_contrast`).

---

## 12. Limitations

The defects of the sources, how each was detected and how it is handled are documented in
[`docs/data_quality.md`](docs/data_quality.md): timestamp drift and a non-constant hourly
convention in REMMAQ, overwritten coordinates (December 2024) and taxonomy (March 2020) in the ANT
files, centroid geocoding, a change in the recording regime from January 2019, station outages
and the weather fallback, the drift in the use of the taxonomy, the control entity and the months
without valid data. The associative results describe conditional associations, not causal
effects, and the weather of the nearest station is a proxy for the conditions at the crash site.

---

## 13. Repository layout

```
quito-traffic-severity-ml/
├── config/
│   ├── stations_config.py      # Stations: coordinates, altitudes, zones, aliases
│   ├── category_mappings.py    # Homologation of crash types, causes and parishes
│   └── dmq_boundary.geojson    # Official district boundary (WGS84)
├── docs/
│   └── data_quality.md         # Source defects, detection and handling
├── src/
│   ├── utils.py                # Haversine distance, boundary filter, severity
│   ├── build_dmq_boundary.py   # Boundary from the zonal administrations
│   ├── ingest_ant.py           # ANT ingestion
│   ├── ingest_remmaq.py        # REMMAQ ingestion
│   ├── spatiotemporal_join.py  # Weather assignment and partitions
│   ├── run_pipeline.py         # Pipeline orchestrator and integrity checks
│   ├── eda_statistics.py       # Exploratory tests, odds ratios, LaTeX export
│   ├── eda_plots.py            # Exploratory figures and map
│   ├── run_eda.py              # Exploratory analysis orchestrator
│   ├── features.py             # Predictors
│   ├── climatology.py          # Climatology and anomalies
│   ├── folds.py                # Folds and single test
│   ├── decision.py             # Decision stage
│   ├── train_models.py         # Training, contrast, metadata
│   ├── posthoc.py              # Analyses on saved predictions
│   ├── shap_blocks.py          # Grouped TreeSHAP
│   └── associative.py          # Associative tool
├── tests/                      # pytest suite (section 10)
├── notebooks/                  # Exploratory analysis notebook
├── reports/
│   ├── figures/                # Exploratory figures (300 dpi), interactive map (section 9)
│   ├── tables/                 # LaTeX tables
│   └── modeling/               # Run outputs (not versioned)
├── data/                       # Not versioned: raw/, processed/, modeling/
├── LICENSE                     # MIT License
└── CITATION.cff                # Citation metadata
```

---

## 14. Citation and license

Cite the thesis: Arévalo Torres, C. A., Venegas Espinosa, M. A., Erazo Enriquez, J. K., &
Mena Vélez, L. A. (2026). *Aprendizaje automático para predecir severidad de siniestros en Quito
utilizando datos ANT y REMMAQ* [Master's thesis, Universidad Internacional del Ecuador]. The same
reference is given in machine-readable form in [`CITATION.cff`](CITATION.cff).

The code and documentation of this repository are released under the MIT License (see
[`LICENSE`](LICENSE)). The license does not extend to the ANT and REMMAQ source data, which are
not redistributed here, except for the content of the interactive map and the exploratory
notebook (section 9), and remain subject to the terms of their publishers.
`config/dmq_boundary.geojson` is derived from the delimitation of the zonal administrations
published by the Municipio del Distrito Metropolitano de Quito and remains subject to its terms.

## References

Agencia Nacional de Tránsito. (n.d.). *Estadísticas de siniestros de tránsito: Reportes
nacionales* [Data set]. https://www.ant.gob.ec/estadisticas/

Lakens, D., Scheel, A. M., & Isager, P. M. (2018). Equivalence testing for psychological
research: A tutorial. *Advances in Methods and Practices in Psychological Science, 1*(2),
259–269. https://doi.org/10.1177/2515245918770963

Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R.,
Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding
with explainable AI for trees. *Nature Machine Intelligence, 2*(1), 56–67.
https://doi.org/10.1038/s42256-019-0138-9

Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs of a classifier to new
a priori probabilities: A simple procedure. *Neural Computation, 14*(1), 21–41.
https://doi.org/10.1162/089976602753284446

Secretaría de Ambiente del Distrito Metropolitano de Quito. (n.d.). *Red Metropolitana de Monitoreo
Atmosférico de Quito (REMMAQ): Portal de datos ambientales* [Data set]. Retrieved September 16,
2026, from https://datosambiente.quito.gob.ec

Secretaría General de Coordinación Territorial, Gobernabilidad y Participación. (2025).
*Delimitación de las administraciones zonales, oficializada mediante memorando
GADDMQ-SGCTGYP-2025-0799-M* [Geographic data set]. Municipio del Distrito Metropolitano de Quito,
Geoportal Metropolitano de Quito. Retrieved October 24, 2026, from https://geoportal.quito.gob.ec/

Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model
selection. *BMC Bioinformatics, 7*, Article 91. https://doi.org/10.1186/1471-2105-7-91
