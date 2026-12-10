"""Extract field-level phenology-aware ERA5 environmental features."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.mask import mask

from common import load_config, project_path, require, write_workbook

ERA_NAMES = {"T2m_C": "T", "Dewpoint2m_C": "DT", "SoilTemp_L1_C": "STL1",
             "SoilTemp_L2_C": "STL2", "Precipitation_mm": "TP",
             "VegetationTranspiration_mm": "EVT"}


def run_daily_files(cfg, out):
    """Changshu-style input: six single-variable, daily multiband rasters."""
    ecfg = cfg["environment"]; year = int(cfg["years"][0]); yc = cfg["year_inputs"][str(year)]
    fields = gpd.read_file(require(project_path(yc["yield_polygons"]), "yield polygons")).reset_index(drop=True)
    fields["field_id"] = fields[yc["id_column"]].astype(str)
    pheno_path = require(project_path(yc["phenology_table"]), "phenology table")
    pheno = (pd.read_excel(pheno_path, sheet_name=yc["phenology_sheet"])
             if pheno_path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(pheno_path))
    pheno = pheno[[yc["phenology_id_column"], yc["start_doy_column"], yc["end_doy_column"]]].copy()
    pheno[yc["phenology_id_column"]] = pheno[yc["phenology_id_column"]].astype(str)
    fields = fields.merge(pheno, left_on="field_id", right_on=yc["phenology_id_column"], validate="one_to_one")
    fields["start_date"] = pd.Timestamp(f"{year}-01-01") + pd.to_timedelta(fields[yc["start_doy_column"]] - 1, unit="D")
    fields["end_date"] = pd.Timestamp(f"{year}-01-01") + pd.to_timedelta(fields[yc["end_doy_column"]] - 1, unit="D")
    dates = pd.date_range(f"{year}-01-01", periods=366 if pd.Timestamp(f"{year}-12-31").dayofyear == 366 else 365)
    per_variable = {name: [] for name in ecfg["daily_files"]}
    for name, spec in ecfg["daily_files"].items():
        with rasterio.open(require(project_path(spec["path"]), f"ERA5 {name} raster")) as ds:
            if ds.count != len(dates):
                raise ValueError(f"{spec['path']} has {ds.count} bands; expected {len(dates)} daily bands")
            projected = fields.to_crs(ds.crs)
            for geom in projected.geometry:
                clipped, _ = mask(ds, [geom.__geo_interface__], crop=True, all_touched=True, filled=False)
                values = np.ma.mean(np.ma.asarray(clipped).reshape(ds.count, -1), axis=1).filled(np.nan).astype(float)
                if spec.get("kelvin_to_celsius", False): values -= 273.15
                if spec.get("scale", 1.0) != 1.0: values *= float(spec["scale"])
                per_variable[name].append(values)
    rows = []
    for i, field in fields.iterrows():
        series = {name: per_variable[name][i] for name in per_variable}
        rows.append({"year": year, "field_id": field.field_id, "start_date": field.start_date.date(),
                     "end_date": field.end_date.date(), "start_qc": "phenology_table",
                     **features(series, dates, field.start_date, field.end_date,
                                ecfg["ngdd_base"], ecfg["ckdd_ceiling"])})
    table = pd.DataFrame(rows)
    table.to_csv(out / f"{cfg['study_area']}_{year}_environment.csv", index=False, encoding="utf-8-sig")
    write_workbook(out / f"{cfg['study_area']}_{year}_environment.xlsx", {"environment": table})


def features(series, dates, start, end, base, ceiling):
    out = {}
    for name in ("DT", "T", "EVT", "STL1", "STL2", "TP"):
        onset = (dates >= start - pd.Timedelta(days=5)) & (dates <= start + pd.Timedelta(days=4))
        season = (dates >= start) & (dates <= end)
        out[f"{name}_S"] = float(np.nanmean(series[name][onset]))
        out[f"{name}_E"] = float(np.nanmean(series[name][season]))
    temperature = np.asarray(series["T"])[(dates >= start) & (dates <= end)]
    out["NGDD"] = float(np.nansum(np.where((temperature >= base) & (temperature <= 30), temperature - base, 0)))
    out["HKDD"] = float(np.nansum(np.where(temperature > 30, temperature - 30, 0)))
    out["CKDD"] = float(np.nansum(np.where(temperature < ceiling, ceiling - temperature, 0)))
    return out


def harvest_date(value, year, fallback):
    text = str(value).strip().split(".")[0]
    if text.lower() in {"", "none", "nan", "0"}:
        return pd.Timestamp(f"{year}-{fallback}")
    text = text.zfill(4)
    return pd.Timestamp(year=year, month=int(text[:-2]), day=int(text[-2:]))


def ndgi_onsets(fields, raster_path, ends, fallback):
    starts, qc = [], []
    with rasterio.open(raster_path) as ds:
        projected = fields.to_crs(ds.crs)
        pairs = [(i, pd.to_datetime(d[:8], format="%Y%m%d")) for i, d in enumerate(ds.descriptions, 1) if d and d.endswith("_NDGI")]
        bands, dates = zip(*pairs); dates = pd.DatetimeIndex(dates)
        for geom, end in zip(projected.geometry, ends):
            clipped, _ = mask(ds, [geom.__geo_interface__], indexes=list(bands), crop=True, filled=False)
            values = np.ma.mean(np.ma.asarray(clipped).reshape(len(bands), -1), axis=1).filled(np.nan)
            good = np.isfinite(values)
            if good.sum() >= 4:
                values = np.interp(np.arange(len(values)), np.flatnonzero(good), values[good])
                eligible = np.flatnonzero((np.arange(len(values)) >= 2) & (dates <= end - pd.Timedelta(days=40)))[:8]
                valleys = [i for i in eligible if 0 < i < len(values)-1 and values[i] <= values[i-1] and values[i] <= values[i+1]]
            else: valleys = []
            if valleys:
                i = min(valleys, key=lambda x: values[x]); starts.append(dates[i] - pd.Timedelta(days=5)); qc.append("local_valley")
            else:
                starts.append(pd.Timestamp(f"{end.year}-{fallback}")); qc.append("configured_fallback")
    return starts, qc


def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", required=True, type=Path); args = p.parse_args()
    cfg = load_config(args.config); inp, out_cfg = cfg["inputs"], cfg["outputs"]
    out = project_path(out_cfg["processed_dir"]); out.mkdir(parents=True, exist_ok=True)
    if cfg["environment"].get("source_format", "stack") == "daily_files":
        run_daily_files(cfg, out)
        return
    era = require(project_path(inp["era5_stack"]), "ERA5 stack")
    with rasterio.open(era) as ds:
        arrays, descriptions, crs, transform, shape = ds.read(masked=True), ds.descriptions, ds.crs, ds.transform, (ds.height, ds.width)
    parsed = []
    for i, desc in enumerate(descriptions):
        found = re.search(r"(20\d{6})_(" + "|".join(ERA_NAMES) + r")$", desc or "")
        if not found: raise ValueError(f"Cannot parse ERA5 band description: {desc!r}")
        parsed.append((i, pd.to_datetime(found.group(1)), ERA_NAMES[found.group(2)]))
    for year in cfg["years"]:
        ycfg = cfg["year_inputs"][str(year)]
        fields = gpd.read_file(require(project_path(ycfg["yield_polygons"]), "yield polygons")).reset_index(drop=True)
        fields["field_id"] = fields[ycfg["id_column"]].astype(str)
        ends = [harvest_date(v, year, ycfg["fallback_harvest_mmdd"]) for v in fields[ycfg["harvest_column"]]]
        entries = [(i, d, n) for i, d, n in parsed if d.year == year]
        dates = pd.DatetimeIndex(sorted({d for _, d, _ in entries})); coverage_end = dates.max()
        ends = [min(v, coverage_end) for v in ends]
        starts, start_qc = ndgi_onsets(fields, require(project_path(ycfg["optical_stack"]), "optical stack"), ends, ycfg["fallback_start_mmdd"])
        lookup = {(d, n): i for i, d, n in entries}; projected = fields.to_crs(crs); rows = []
        for field_id, geom, start, end, flag in zip(fields.field_id, projected.geometry, starts, ends, start_qc):
            inside = geometry_mask([geom.__geo_interface__], out_shape=shape, transform=transform, invert=True, all_touched=True)
            series = {n: np.ma.mean(np.ma.stack([arrays[lookup[(d,n)]] for d in dates])[:, inside], axis=1).filled(np.nan) for n in ERA_NAMES.values()}
            if cfg["environment"].get("water_flux_input_unit", "mm") == "mm": series["TP"] /= 1000; series["EVT"] /= 1000
            rows.append({"year": year, "field_id": field_id, "start_date": start.date(), "end_date": end.date(), "start_qc": flag,
                         **features(series, dates, start, end, cfg["environment"]["ngdd_base"], cfg["environment"]["ckdd_ceiling"])})
        table = pd.DataFrame(rows)
        table.to_csv(out / f"{cfg['study_area']}_{year}_environment.csv", index=False, encoding="utf-8-sig")
        write_workbook(out / f"{cfg['study_area']}_{year}_environment.xlsx", {"environment": table})


if __name__ == "__main__": main()

