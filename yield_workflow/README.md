# Configurable optical–environmental yield workflow

This repository-ready directory contains the complete workflow used to build field-level optical and ERA5 features and evaluate yield models with repeated random and balanced spatial-cluster cross-validation. It does not import code or data from any directory outside this folder. Every configured path must be relative to this project root; absolute paths and `..` escapes are rejected.

## Workflow

1. `environment.py`: determines field-specific crop windows from NDGI and extracts onset/full-season ERA5 features plus NGDD, HKDD and CKDD.
2. `optical.py`: extracts six VI families, heading-window time series and derivatives, DTH/DHM/HI/maturity features, and percentile-histogram features.
3. `dataset.py`: merges optical and environmental features independently by year, removes incomplete/constant features, and writes modeling workbooks.
4. `cv.py`: performs leakage-safe repeated five-fold CV. Spatial folds use standardized coordinates and capacity-constrained K-means; Pearson feature selection is fitted only on the sampled outer-training fields. Metrics are calculated only after all five folds finish and every field has exactly one out-of-fold prediction. Missing or duplicate field predictions stop the run with an error.

All intermediate and final products are written as CSV and/or XLSX tables. The final workbook contains summary statistics, repetition metrics, predictions/residuals, fold assignments and selected features.

## Data layout

Copy raw data into the paths named by the selected config. A shapefile means all sidecar files (`.shp`, `.shx`, `.dbf`, `.prj`, and usually `.cpg`) must be copied together. For the supplied Binyang config:

```text
data/raw/binyang/
├── ERA5Land_Binyang_2017_2018.tif
├── yield_2017.shp (+ sidecars)
├── yield_2018.shp (+ sidecars)
├── 2017/S2_indices_2017_SG_10day.tif
└── 2018/S2_indices_2018_SG_10day.tif
```

ERA5 bands must be described as `YYYYMMDD_variable`, where variable is one of `T2m_C`, `Dewpoint2m_C`, `SoilTemp_L1_C`, `SoilTemp_L2_C`, `Precipitation_mm`, or `VegetationTranspiration_mm`. Optical descriptions must end in `YYYYMMDD_INDEX`.

## Install and run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python run_workflow.py --config configs/binyang.json
```

Resume from an existing intermediate stage:

```bash
python run_workflow.py --config configs/binyang.json --from-step dataset
```

Run only cross-validation:

```bash
python run_workflow.py --config configs/binyang.json --from-step cv --to-step cv
```

## Add another study area

Copy `configs/study_area_template.json`, rename it for the study area, and change only that file. Important study-area-specific settings include years, input filenames/columns, fallback dates, projected coordinate CRS, thermal thresholds, sample size and model list. Do not add machine-specific absolute paths.

The training sample size must not exceed the smallest outer-training pool. Feature selection, model fitting and evaluation remain independent for each configured year.

When annual sample counts differ, `training_sample_size_by_year` overrides the common fallback. The Binyang configuration uses 48 training fields in every 2017 fold and 50 in every 2018 fold. Sampling is without replacement, and a fold with too few candidates stops with an error.

## Changshu configuration

`configs/changshu.json` reproduces the existing Changshu conventions: the `GDD5_NDGI` sheet supplies `TARGET_FID`, `day_start`, and `day_end`; six daily ERA5 variables are stored in separate multiband rasters; temperature variables are converted from kelvin to Celsius. Place the data as follows:

```text
data/raw/changshu/
├── cs_rice_2023_yield_polt_final.shp (+ sidecars)
├── features_0325.xlsx
├── S2_indices_2023_SG_10day.tif
└── era5/
    ├── Era5_dewpoint_temperature.tif
    ├── Era5_temperature_2m.tif
    ├── evaporation_from_vegetation_transpiration_sum.tif
    ├── soil_temperature_level_1.tif
    ├── soil_temperature_level_2.tif
    └── total_precipitation_sum.tif
```

Run it with `python run_workflow.py --config configs/changshu.json`.


## Outputs

Processed feature tables are under `data/processed/<study_area>/`. CV results are under `results/<study_area>/<year>/<strategy>/`, including:

- `spatial_cv_results.xlsx`
- `summary.csv`
- `repetition_metrics.csv`
- `predictions.csv`
- `fold_assignments.csv`
- `selected_features.csv`

Raw and generated data are ignored by Git; `.gitkeep` files preserve the expected directory structure.

