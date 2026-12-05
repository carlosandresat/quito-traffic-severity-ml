# Data quality: known defects of the sources and how the pipeline handles them

This document describes the defects found in the two public sources, the crash records of the Agencia Nacional de Tránsito (ANT) and the hourly series of the Red Metropolitana de Monitoreo Atmosférico de Quito (REMMAQ), and the way the pipeline treats each one. It is meant for readers who want to judge the integrated dataset without access to the raw files.

Each section follows the same order:

- **What** the defect is;
- **Detection:** how it shows up in the data;
- **Handling:** what the pipeline does, and in which function;
- **Guard:** the assertion or test that fails if the defect reappears;
- **Figures:** counts and shares, with their origin.

No individual record is reproduced here; only counts and proportions.

**Origin of the figures.** Figures marked *(dataset)* were recomputed in read-only mode on the integrated dataset (`data/processed/integrated_traffic_weather_quito.parquet`, 43,244 crashes × 58 columns) or on the hourly REMMAQ grid (`data/processed/remmaq_meteorology_hourly.parquet`, 755,784 station-hours from 2017-01-01 to 2026-07-31). Figures marked *(ingestion)* can only be checked on the raw files; they are the values documented next to the corresponding rule in the ingestion modules, which print them during each run of `src/run_pipeline.py`.

Column names are kept in Spanish, as in the dataset.

---

## 1. Drift of the REMMAQ timestamps

**What.** In the recent REMMAQ exports, the hourly marks are not exact full hours. Each mark adds slightly more than one hour to the previous one, so the deviation accumulates instead of staying bounded.

**Detection.** The interval between consecutive marks is about 3,600.005 s, and the accumulated deviation reaches 29.2 s by July 2026 *(ingestion)*. Joining on the raw marks loses every match with the crash hours.

**Handling.** `read_remmaq_parameter_file` (`src/ingest_remmaq.py`) rounds every mark to the full hour *before* the seven parameters are joined.

**Guard.** Two assertions in the same function separate the drift from genuine sub-hourly data: the absolute offset from the full hour must stay below `TIMESTAMP_ROUNDING_TOLERANCE` (5 min), and the interval between consecutive marks must be a whole number of hours within `TIMESTAMP_STEP_TOLERANCE` (1 s). Rounding must not create duplicated marks.

## 2. Undocumented, non-constant hourly convention of REMMAQ

**What.** The source does not document whether a mark `HH:00` summarizes the hour before or the hour after it, and the convention changes once in the series.

**Detection.** The diurnal cycle of solar radiation. Under an hour-ending convention, radiation is zero at the 06:00 mark and positive at 18:00; under an hour-beginning convention the pattern shifts by one hour. The change occurs in all nine stations and all seven parameters between 2019-06-17 19:00 and 2019-06-18 05:00 *(ingestion)*.

**Handling.** `to_hour_beginning_convention` (`src/ingest_remmaq.py`) moves every mark earlier than `REMMAQ_HOUR_ENDING_UNTIL` (2019-06-18 00:00) one hour back, so the whole series follows the hour-beginning convention. The join then uses `REMMAQ_TIMESTAMP_OFFSET_HOURS = 0` (`src/spatiotemporal_join.py`). The hour lost at the change of convention stays missing; it is not interpolated.

**Guard.** `tests/test_remmaq_hourly.py`.

**Consequence for modeling.** Since a mark summarizes the following hour, the weather at the crash mark is partly posterior to the crash. The enriched model therefore uses the weather of the previous mark (`previous_hour_weather`, `src/features.py`); the crash mark is a sensitivity analysis.

## 3. Floating-point hours in the 2024 ANT workbook

**What.** Some hours of the 2024 workbook are stored as Excel floating-point values just below the full hour (`HH:59:59.9…`), and two use the layout `01H00` / `04H25`.

**Detection.** The parsed hour disagrees with the period of the day that the source records in `PERIODO_2`.

**Handling.** `parse_standard_hours` (`src/ingest_ant.py`) rounds to the second before extracting the hour and reads the `HHhMM` layout.

**Guard.** `verify_hours_match_source_period` (`src/ingest_ant.py`) requires, on every run, that the parsed hour falls in the period recorded in `PERIODO_2`.

**Figures.** One record keeps a synthetic hour (`hora_sintetica`), and 255 records carry 12:00 *(dataset)*. The latter are genuine noon crashes, so `hora_str == "12:00"` must not be used as a proxy for an imputed hour.

## 4. December 2024 coordinates copied from January 2024

**What.** In the 2024 ANT workbook, the municipal December records carry, row by row, the coordinates of the first January 2024 records. The original coordinates do not exist in any published source.

**Detection.** The same coordinate pairs appear in two different months under different cantons *(ingestion: 827 rows)*.

**Handling.** `invalidate_pasted_coordinates` (`src/ingest_ant.py`) sets those coordinates to NaN for the non-national control entities, so the spatial filter removes the records. No coordinate is imputed or geocoded. December 2024 is treated as a month without valid data (section 14).

**Guard.** `verify_no_cross_month_coordinate_copies` (`src/ingest_ant.py`) fails if any month shares more than `MAX_CROSS_MONTH_COORDINATE_COPY_SHARE` (1 %) of its coordinates with another month under another canton. `verify_monthly_volume` (`src/run_pipeline.py`) fails if a month not listed in `MONTHS_EXEMPT_FROM_VOLUME_CHECK` falls below half of the median month of its year.

**Figures.** December 2024 keeps 14 records, all from the national police *(dataset)*.

## 5. March 2020 taxonomy overwrite

**What.** In March 2020, the source overwrites the crash type (`TIPO_DE_SINIESTRO`), the probable cause (`CAUSA_PROBABLE`) and its code (`CODIGO_CAUSA`) for every control entity at once. Severity is not affected.

**Detection.** In Quito, 221 of the 226 March 2020 records share one crash type, and all 226 share a single cause and code. Nationally, the modal shares are 93.00 % and 99.54 % *(ingestion)*.

**Handling.** `src/ingest_ant.py` sets `tipo_siniestro`, `causa_probable` and `codigo_causa` to NaN in those records; no row is removed.

**Guard.** `verify_no_category_collapse` (`src/run_pipeline.py`) scans the monthly modal share of `tipo_siniestro`, `causa_probable`, `parroquia` and `zona_urbana_rural`. It fails if a month with at least `CATEGORY_COLLAPSE_MIN_N` (30) non-null records lies more than `CATEGORY_COLLAPSE_MAD_THRESHOLD` (8) median absolute deviations above the column's median. March 2020 is the only documented exception.

**Figures.** The 226 March 2020 records have `tipo_siniestro` null *(dataset)*.

## 6. Spatial frame: the official district boundary

**What.** The ANT records are assigned to cantons by the source, and a small number of coordinates fall outside the Distrito Metropolitano de Quito (DMQ) or inside it under another canton.

**Handling.** `standardize_ant_dataframe` (`src/ingest_ant.py`) keeps only crashes inside the official boundary of the DMQ (`config/dmq_boundary.geojson`, built by `src/build_dmq_boundary.py` from the outer contour of the zonal administrations published by the municipality). The point-in-polygon test is in `src/utils.py`.

**Guard.** `tests/test_dmq_boundary.py` and the geodesic containment check of `verify_integrated_dataset` (`src/run_pipeline.py`).

## 7. Centroid geocoding

**What.** Until early 2022, a large share of the records was geocoded to a small set of shared points rather than to the crash location.

**Detection.** Repeated coordinate pairs that collect many crashes with many distinct addresses. The flag `coordenada_agrupada` marks them.

**Handling.** Raw latitude and longitude are never predictors. Space enters only as aggregated variables: a 5 km cell (`CELL_SIDE_KM`), the nearest station and the distance to it (`src/features.py`).

**Figures.** 40.60 % of the records carry `coordenada_agrupada`; the last month with more than 10 % is March 2022. The fatal share is 4.15 % at shared coordinates and 6.42 % elsewhere *(dataset)*. The flag is therefore associated with the outcome and with the period, and is not used as a predictor.

## 8. Change in the recording regime of the ANT

**What.** From January 2019, with a second step in March 2020, the number of non-fatal crashes recorded in Quito falls to less than half, while the number of fatal crashes does not fall. The share of fatal crashes rises accordingly.

**Detection.** Annual counts by severity *(dataset)*:

| Year | Non-fatal | Fatal | % fatal |
| --- | ---: | ---: | ---: |
| 2017 | 8,569 | 241 | 2.74 |
| 2018 | 6,996 | 221 | 3.06 |
| 2019 | 4,493 | 236 | 4.99 |
| 2020 | 2,827 | 188 | 6.24 |
| 2021 | 3,179 | 232 | 6.80 |
| 2022 | 3,124 | 270 | 7.96 |
| 2023 (Jan–Sep) | 2,548 | 221 | 7.98 |
| 2024 (Jan–Nov)ᵃ | 3,276 | 280 | 7.87 |
| 2025 | 3,673 | 314 | 7.88 |
| 2026 (Jan–Jul) | 2,182 | 174 | 7.39 |

ᵃ Also includes the 14 national police records of December 2024. 2023 and 2024 are incomplete
years (section 14), so the lowest count of 2019–2025 (2,548 in 2023) covers nine months.

**Cause.** The cause of the change is not documented by the source. This repository does not attribute it to any specific administrative decision, to the pandemic, or to a fall in road crashes.

**Handling.** The main training window is 2017–2024, with 2019–2024 and 2022–2024 as sensitivity analyses run with the same protocol and seeds (`src/folds.py`). Before calibration, the predicted probabilities are rescaled to the class prior of the validation year (Saerens et al., 2002; `src/decision.py`). The evaluated years (2022–2025) all follow the recent regime.

## 9. Station outages and the weather fallback

**What.** Several REMMAQ stations were out of service for long periods. When the nearest station has no data at a given hour, the join takes the next nearest one.

**Handling.** `assign_hierarchical_weather` (`src/spatiotemporal_join.py`) orders the nine stations by Haversine distance and takes the first one with non-null temperature and precipitation at that date and hour. `asignacion_clima` records whether the weather came from the nearest station (`directa`), from another one (`fallback`), or is missing (`sin_dato`). No meteorological value is imputed at this stage.

**Guard.** `verify_climate_coverage` (`src/run_pipeline.py`) requires, per year, at most `MAX_SIN_DATO_PCT_PER_YEAR` % of `sin_dato` and a share of crashes with rain within a plausible range.

**Figures** *(dataset)*:

- assignment: `directa` 89.25 %, `fallback` 10.74 %, `sin_dato` 0.01 % (5 crashes);
- distance to the station used: mean 3.26 km, median 2.76 km, 90th percentile 5.42 km, maximum 57.26 km;
- 363 assignments (0.84 %) cross the boundary between the plateau and the valleys (`zona_estacion_utilizada`);
- mean altitude difference between the station used and the nearest one: +0.5 m in train, −16.4 m in validation and −44.9 m in test.

Share of station-hours with both temperature and precipitation, for the stations with the longest outages *(dataset)*:

| Station | Year | Coverage (%) |
| --- | --- | ---: |
| Centro | 2017 | 0.0 |
| Centro | 2018 | 10.4 |
| El Camal | 2023 | 0.0 |
| El Camal | 2024 | 0.0 |
| El Camal | 2026 (Jan–Jul) | 77.8 |
| Guamaní | 2025 | 46.0 |
| Guamaní | 2026 (Jan–Jul) | 0.0 |

**Why the quality columns are not predictors.** `asignacion_clima`, `n_variables_clima_faltantes`, `estacion_climatica_utilizada`, `distancia_climatica_utilizada_km`, `altitud_estacion_utilizada_m`, `delta_altitud_estaciones_m` and `zona_estacion_utilizada` describe the data-collection process, not the crash. Their distribution differs markedly between partitions (see the altitude difference above), and together with the geographic distance they reconstruct the fallback exactly. They are excluded from every model (`src/features.py`) and are used only to define sensitivity subsets, such as the direct-assignment-only analysis.

## 10. Missing humidity concentrated in one station and period

**What.** Most missing relative-humidity values come from a single station in a single period, not from random gaps.

**Figures** *(dataset)*: 2,015 crashes (4.66 %) have `hum` missing; 2,003 of them were assigned to Cotocollao, and 1,983 of those fall in 2017–2018. In 2019–2024 only 25 crashes have it missing.

**Handling.** A global median would introduce spatial bias, and a missingness indicator would mark the period before 2019. Missing meteorological values are therefore imputed inside the modeling pipeline with the station × month × hour climatology fitted on the training years of each fold (anomaly 0), with no indicator, in the same way for all learners (`src/climatology.py`).

## 11. Pressure as an altitude indicator

**What.** Atmospheric pressure varies far more between stations, because of their altitude, than over time at a given station.

**Figures** *(dataset)*: among the crashes of 2019–2024, the station used explains 99.3 % of the variance of `pre`.

**Handling.** Admitting raw pressure would credit the weather block with spatial information. Pressure, like the other continuous weather variables, enters the enriched model as an anomaly with respect to the station × month × hour climatology of the fold (`src/climatology.py`). Precipitation enters untransformed.

## 12. Drift in the use of the taxonomy

**What.** The category homologation (`config/category_mappings.py`) makes the labels consistent across years, but it cannot correct how the categories are used. The catch-all type "OTROS" grows steadily.

**Figures** *(dataset)*: "OTROS" accounts for 1.17 % of the crash types in 2017 and 18.42 % in
2026; 6.25 % in train, 17.38 % in validation and 18.42 % in test. The cause "condiciones ambientales
y/o atmosféricas" accounts for 3.28 % in train, 6.32 % in validation and 5.90 % in test. The train
shares leave out of the denominator the 226 records of March 2020 whose taxonomy is masked
(section 5), which leaves 36,675 records.

**Handling.** The prediction instant is the occurrence of the crash. `causa_probable` and `codigo_causa` are recorded after the event, and the environmental cause is an administrative attribution of the weather that would confound the contribution of the measured weather. Neither enters any model. `tipo_siniestro` and the vehicle counts enter only the dispatch-scenario sensitivity analysis (`src/features.py`).

## 13. Control entity

**What.** The records come from two control entities: the municipal traffic agency of Quito and the national police, which covers mostly rural roads. The entity is recoverable from the prefix of the crash identifier (`control_entity`, `src/features.py`).

**Figures** *(dataset)*: 41,117 records from the municipal agency (prefix `DMQ`, 4.77 % fatal), 2,118 from the national police (prefix `PNE`, 19.59 % fatal) and 9 with other prefixes.

**Handling.** The records of both entities are kept. The associative model does not adjust for
the entity, because within the same spatial cell a fatal crash is about three times as likely as a
non-fatal one to be recorded by the national police. Over 2019–2024 the Mantel-Haenszel odds ratio
is 2.50 within 5 km cells, 3.14 within 2 km cells, 2.90 within 2 km cells × hour and 2.78 within
5 km cells × weekday × hour; the crude odds ratio is 4.57 (`src/associative.py`). The entity
therefore depends on the outcome, and adjusting for it is a sensitivity analysis.

## 14. Months without valid data

October to December 2023 are not published in the 2017–2023 ANT file, and December 2024 lost its coordinates (section 4). These four months are listed in `UNEVALUATED_MONTHS` (`src/folds.py`). They never enter an evaluation, and their absence is exempted from the monthly volume check.

## 15. Other limitations

- `parroquia` takes the value "QUITO" in 77.2 % of the records *(dataset)*, so it carries little spatial information within the urban area.
- `zona_urbana_rural` is not stable between years and is never a predictor.
- December 2025 has rain in 1.2 % of the station-hours, against a median of 9.0 % across months *(dataset)*. This is a dry month in the series, not a data defect.
- The test period (January to July 2026) does not cover the rainiest months of the year (October and November).

## 16. Re-running the checks on a new ANT delivery

The two mass overwrites described above (coordinates in December 2024, taxonomy in March 2020) affect whole months, which suggests that the problem lies in how the source consolidates its files, not in a single month. Every new ANT delivery should therefore go through the full pipeline (`python src/run_pipeline.py`). Its final checks (`verify_integrated_dataset`, `verify_monthly_volume`, `verify_climate_coverage` and `verify_no_category_collapse`) and the coordinate check of the ingestion fail when one of these defects reappears.

---

## References

Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure. *Neural Computation, 14*(1), 21–41. https://doi.org/10.1162/089976602753284446
