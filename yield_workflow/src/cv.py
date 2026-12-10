"""Leakage-safe repeated random or balanced spatial-cluster cross-validation."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from common import load_config, project_path, require, write_workbook

def groups(coords,n,seed,strategy):
    if strategy=="random":
        labels=np.empty(len(coords),int)
        for i,(_,test) in enumerate(KFold(n,shuffle=True,random_state=seed).split(coords)): labels[test]=i
        return labels
    scaled=StandardScaler().fit_transform(coords); km=KMeans(n_clusters=n,n_init=20,random_state=seed).fit(scaled)
    centers=km.cluster_centers_; caps=np.full(n,len(coords)//n); caps[:len(coords)%n]+=1; slots=np.repeat(np.arange(n),caps); labels=np.full(len(coords),-1)
    for _ in range(100):
        cost=((scaled[:,None,:]-centers[slots][None,:,:])**2).sum(2); rows,cols=linear_sum_assignment(cost); new=np.empty(len(coords),int); new[rows]=slots[cols]
        if np.array_equal(new,labels): break
        labels=new; centers=np.vstack([scaled[labels==k].mean(0) for k in range(n)])
    return labels

def model(name,seed):
    if name=="random_forest": return RandomForestRegressor(n_estimators=300,max_features="sqrt",random_state=seed,n_jobs=-1)
    if name=="extra_trees": return ExtraTreesRegressor(n_estimators=300,max_features="sqrt",random_state=seed,n_jobs=-1)
    if name=="hist_gradient_boosting": return HistGradientBoostingRegressor(random_state=seed)
    if name=="ridge": return make_pipeline(StandardScaler(),Ridge(alpha=1.0))
    if name=="svr": return make_pipeline(StandardScaler(),SVR(C=10,gamma="scale"))
    raise ValueError(f"Unknown model: {name}")

def metrics(y,p):
    rmse=mean_squared_error(y,p)**.5
    return {"R2":r2_score(y,p),"RMSE":rmse,"RRMSE":rmse/np.mean(y),"MAE":mean_absolute_error(y,p),"MBE":np.mean(p-y)}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True,type=Path); a=ap.parse_args(); cfg=load_config(a.config); cv=cfg["cross_validation"]
    processed=project_path(cfg["outputs"]["processed_dir"]); root=project_path(cfg["outputs"]["results_dir"])
    if cv["n_splits"] != 5:
        raise ValueError("All study areas must use five-fold cross-validation (n_splits=5)")
    unsupported = set(cv["strategies"]) - {"random", "spatial_cluster"}
    if unsupported:
        raise ValueError(f"Unsupported non-five-fold strategies: {sorted(unsupported)}")
    for year in cfg["years"]:
        path=require(processed/f"{cfg['study_area']}_{year}_model_input.xlsx","model input")
        feat=pd.read_excel(path,sheet_name="features"); loc=pd.read_excel(path,sheet_name="locations"); merged=feat.merge(loc,on="ID",validate="one_to_one")
        feature_names=[c for c in feat if c not in ("ID","yield")]; X=feat[feature_names].to_numpy(float); y=feat.yield.to_numpy(float); xy=merged[["x","y"]].to_numpy(float)
        size_by_year = cv.get("training_sample_size_by_year", {})
        training_size = int(size_by_year.get(str(year), cv["training_sample_size"]))
        for strategy in cv["strategies"]:
            predictions=[]; fold_rows=[]; selected=[]; metric_rows=[]
            for rep in range(cv["repetitions"]):
                seed=cv["seed"]+rep
                fold=groups(xy,cv["n_splits"],seed,strategy)
                held_groups = range(cv["n_splits"])
                evaluation_idx = np.arange(len(y))
                rep_pred={m:np.full(len(y),np.nan) for m in cv["models"]}
                prediction_count={m:np.zeros(len(y),dtype=int) for m in cv["models"]}
                for held in held_groups:
                    candidates=np.flatnonzero(fold!=held); test=np.flatnonzero(fold==held); size=training_size
                    if len(candidates)<size: raise ValueError(f"Year {year}, fold {held}: only {len(candidates)} training candidates, requested {size}")
                    train=np.sort(np.random.default_rng(seed+held*100).choice(candidates,size,replace=False))
                    xc=X[train]-X[train].mean(0); yc=y[train]-y[train].mean(); den=np.sqrt((xc**2).sum(0)*(yc**2).sum()); corr=np.divide(xc.T@yc,den,out=np.zeros(X.shape[1]),where=den>0)
                    chosen=np.argsort(-np.abs(corr),kind="stable")[:min(cv["n_features"],X.shape[1])]; signs=np.where(corr[chosen]<0,-1,1)
                    for rank,j in enumerate(chosen,1): selected.append({"year":year,"strategy":strategy,"repetition":rep+1,"fold":held,"rank":rank,"feature":feature_names[j],"pearson_r":corr[j]})
                    for name in cv["models"]:
                        estimator=model(name,seed+held); estimator.fit(X[train][:,chosen]*signs,y[train]); pred=estimator.predict(X[test][:,chosen]*signs); rep_pred[name][test]=pred; prediction_count[name][test]+=1
                        for i,v in zip(test,pred): predictions.append({"year":year,"strategy":strategy,"repetition":rep+1,"fold":held,"field_id":merged.field_id.iloc[i],"model":name,"observed":y[i],"predicted":v,"residual":v-y[i]})
                for i in range(len(y)):
                    fold_rows.append({"year":year,"strategy":strategy,"repetition":rep+1,"field_id":merged.field_id.iloc[i],"fold":fold[i],"x":xy[i,0],"y":xy[i,1]})
                for name,pred in rep_pred.items():
                    if not np.all(prediction_count[name] == 1):
                        raise RuntimeError(f"Incomplete OOF coverage: {year}, {strategy}, repetition {rep+1}, {name}")
                    if not np.isfinite(pred).all():
                        raise RuntimeError(f"Non-finite OOF predictions: {year}, {strategy}, repetition {rep+1}, {name}")
                    for metric,value in metrics(y[evaluation_idx],pred[evaluation_idx]).items(): metric_rows.append({"year":year,"strategy":strategy,"repetition":rep+1,"model":name,"metric":metric,"value":value,"n_test":len(evaluation_idx),"n_train":training_size})
            mt=pd.DataFrame(metric_rows); summary=mt.groupby(["year","strategy","model","metric"]).value.agg(["count","mean","std"]).reset_index(); summary["ci95_half_width"]=1.96*summary["std"]/np.sqrt(summary["count"])
            dest=root/str(year)/strategy; dest.mkdir(parents=True,exist_ok=True)
            tables={"summary":summary,"repetition_metrics":mt,"predictions":pd.DataFrame(predictions),"fold_assignments":pd.DataFrame(fold_rows),"selected_features":pd.DataFrame(selected)}
            write_workbook(dest/"spatial_cv_results.xlsx",tables)
            for name,table in tables.items(): table.to_csv(dest/f"{name}.csv",index=False,encoding="utf-8-sig")
if __name__=="__main__": main()

