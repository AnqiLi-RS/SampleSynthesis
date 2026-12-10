"""Extract VI time-series, derivative, phenology and histogram features."""
from __future__ import annotations
import argparse
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask
from common import load_config, project_path, require, write_workbook


def proportions(values, edges):
    values = np.asarray(values); values = values[np.isfinite(values)]
    hist, _ = np.histogram(values, bins=edges)
    return hist / hist.sum() if hist.sum() else np.full(len(edges)-1, np.nan)


def analyze(pixels, dates, start, end, before, after):
    pixels = pixels[:, np.isfinite(pixels).any(axis=0)]
    mean = np.nanmean(pixels, axis=1); good = np.isfinite(mean)
    mean = np.interp(np.arange(len(mean)), np.flatnonzero(good), mean[good])
    season = (dates >= start) & (dates <= end)
    candidates = np.flatnonzero(season & (np.arange(len(dates)) >= before) & (np.arange(len(dates)) < len(dates)-after))
    if not len(candidates): raise ValueError("Growth season cannot support configured heading window")
    heading = int(candidates[np.argmax(mean[candidates])]); pre = np.flatnonzero(season & (np.arange(len(dates)) < heading))
    transplant = int(pre[np.argmin(mean[pre])]); derivative = np.r_[np.nan, np.diff(mean)]
    post = np.flatnonzero(season & (np.arange(len(dates)) > heading)); maturity = int(post[np.argmin(derivative[post])])
    hd = [pixels[i][np.isfinite(pixels[i])] for i in (heading-1, heading, heading+1)]
    pmv = np.nanmax(pixels[heading-4:heading+5], axis=0); pmv = pmv[np.isfinite(pmv)]
    den = (mean[heading]-mean[transplant]) + (mean[heading]-mean[maturity])
    return dict(ts=mean[heading-before:heading+after], derivative=derivative[heading-before:heading+after], hd=hd, pmv=pmv,
                dth=(dates[heading]-dates[transplant]).days, dhm=(dates[maturity]-dates[heading]).days,
                hi=(mean[heading]-mean[maturity])/den if abs(den)>1e-12 else np.nan, mt=mean[maturity])


def main():
    p=argparse.ArgumentParser(); p.add_argument("--config", required=True, type=Path); a=p.parse_args(); cfg=load_config(a.config)
    out=project_path(cfg["outputs"]["processed_dir"]); out.mkdir(parents=True, exist_ok=True); records=[]
    indices=cfg["optical"]["indices"]; before=cfg["optical"]["heading_steps_before"]; after=cfg["optical"]["heading_steps_after"]
    for year in cfg["years"]:
        yc=cfg["year_inputs"][str(year)]; fields=gpd.read_file(require(project_path(yc["yield_polygons"]), "yield polygons")).reset_index(drop=True)
        fields["field_id"]=fields[yc["id_column"]].astype(str)
        env=pd.read_csv(require(out/f"{cfg['study_area']}_{year}_environment.csv", "environment output")); env["field_id"]=env.field_id.astype(str)
        fields=fields.merge(env[["field_id","start_date","end_date"]], on="field_id", validate="one_to_one")
        with rasterio.open(require(project_path(yc["optical_stack"]), "optical stack")) as ds:
            projected=fields.to_crs(ds.crs); lookup={vi:[] for vi in indices}; dates={vi:[] for vi in indices}
            for band, desc in enumerate(ds.descriptions,1):
                parts=(desc or "").split("_"); vi=parts[-1]
                if vi in lookup: lookup[vi].append(band); dates[vi].append(pd.to_datetime(parts[-2],format="%Y%m%d"))
            for field, geom in zip(fields.itertuples(), projected.geometry):
                rec={"year":year,"field_id":field.field_id,"yield":float(getattr(field,yc["yield_column"])),"geometry":fields.geometry.iloc[field.Index] if hasattr(field,'Index') else geom,"index":{}}
                for vi in indices:
                    clipped,_=mask(ds,[geom.__geo_interface__],indexes=lookup[vi],crop=True,filled=False)
                    pixels=np.ma.asarray(clipped).reshape(len(lookup[vi]),-1).filled(np.nan)
                    rec["index"][vi]=analyze(pixels,pd.DatetimeIndex(dates[vi]),pd.Timestamp(field.start_date),pd.Timestamp(field.end_date),before,after)
                records.append(rec)
    edges={}
    for vi in indices:
        for kind in ("hd","pmv"):
            values=np.concatenate([np.concatenate(r["index"][vi][kind]) if kind=="hd" else r["index"][vi][kind] for r in records])
            for name,q in cfg["optical"]["histogram_percentiles"].items():
                e=np.nanpercentile(values,q).astype(float)
                for i in range(1,len(e)):
                    if e[i]<=e[i-1]: e[i]=np.nextafter(e[i-1],np.inf)
                edges[(vi,kind,name)]=e
    rows=[]
    for r in records:
        row={k:r[k] for k in ("year","field_id","yield")}
        for vi in indices:
            f=r["index"][vi]
            for j,v in enumerate(f["ts"],1): row[f"{vi}_TS_{j}"]=v
            for j,v in enumerate(f["derivative"],1): row[f"{vi}_D_{j}"]=v
            row.update({f"{vi}_DTH":f["dth"],f"{vi}_DHM":f["dhm"],f"{vi}_HI":f["hi"],f"{vi}_MT":f["mt"]})
            for name in cfg["optical"]["histogram_percentiles"]:
                for offset,values in zip(("m10","hd","p10"),f["hd"]):
                    for j,v in enumerate(proportions(values,edges[(vi,"hd",name)]),1): row[f"{vi}_HD{name}_{offset}_B{j}"]=v
                for j,v in enumerate(proportions(f["pmv"],edges[(vi,"pmv",name)]),1): row[f"{vi}_PMV{name}_B{j}"]=v
        rows.append(row)
    table=pd.DataFrame(rows); table.to_csv(out/f"{cfg['study_area']}_optical.csv",index=False,encoding="utf-8-sig")
    edge_table=pd.DataFrame([{"index":k[0],"feature":k[1],"division":k[2],"edges":";".join(map(str,v))} for k,v in edges.items()])
    write_workbook(out/f"{cfg['study_area']}_optical.xlsx",{"optical":table,"histogram_edges":edge_table})
if __name__=="__main__": main()

