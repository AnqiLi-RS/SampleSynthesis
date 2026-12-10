"""Merge optical/environment features and create annual modeling tables."""
from __future__ import annotations
import argparse
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
from common import load_config, project_path, require, write_workbook

def main():
    p=argparse.ArgumentParser(); p.add_argument("--config",required=True,type=Path); a=p.parse_args(); cfg=load_config(a.config)
    out=project_path(cfg["outputs"]["processed_dir"]); optical=pd.read_csv(require(out/f"{cfg['study_area']}_optical.csv","optical output")); optical.field_id=optical.field_id.astype(str)
    for year in cfg["years"]:
        yc=cfg["year_inputs"][str(year)]; env=pd.read_csv(require(out/f"{cfg['study_area']}_{year}_environment.csv","environment output")); env.field_id=env.field_id.astype(str)
        fields=gpd.read_file(require(project_path(yc["yield_polygons"]),"yield polygons")).reset_index(drop=True); fields["field_id"]=fields[yc["id_column"]].astype(str)
        projected=fields.to_crs(cfg["model"]["coordinate_crs"]); centers=projected.geometry.centroid
        location=pd.DataFrame({"field_id":fields.field_id,"x":centers.x,"y":centers.y,"area_m2":projected.geometry.area})
        merged=optical[optical.year.eq(year)].merge(env,on=["year","field_id"],validate="one_to_one").merge(location,on="field_id",validate="one_to_one")
        merged.insert(0,"ID",np.arange(1,len(merged)+1)); meta={"ID","year","field_id","yield","x","y","area_m2","start_date","end_date","start_qc"}
        candidates=[c for c in merged if c not in meta]; numeric=merged[candidates].apply(pd.to_numeric,errors="coerce")
        retained=[c for c in candidates if np.isfinite(numeric[c]).all() and numeric[c].std(ddof=0)>0]
        qc=pd.DataFrame({"feature":candidates,"retained":[c in retained for c in candidates]})
        write_workbook(out/f"{cfg['study_area']}_{year}_model_input.xlsx",{"features":pd.concat([merged[["ID","yield"]],numeric[retained]],axis=1),"locations":merged[["ID","field_id","x","y","area_m2"]],"feature_QC":qc})
if __name__=="__main__": main()

