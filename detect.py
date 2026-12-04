"""
Author: Drew Franke
Sources: scikit-learn documentation, Claude Sonnet 5.5, 
 Hassan Salmani: "COTD: Reference-Free Hardware Trojan Detection and 
 Recovery Based on Controllability and Observability in Gate-Level Netlist"
AI disclosure: Claude Sonnet 5.5 was used to assist in the development of this code
"""
import re, sys, numpy as np, pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.cluster import KMeans

def trojan_nets(design):
    v = open(f"netlists/{design}.v").read()
    info = open(f"netlists/Trojan_info_{design}.txt").read().split()
    tg = {x for x in info if re.fullmatch(r"g\d+", x)}
    nets = set()
    for m in re.finditer(r"^\s*(nand|and|nor|or|not|buf|xor|xnor|dff)\s+(g\d+)\s*\((.*?)\)\s*;", v, re.M|re.S):
        if m.group(2) in tg:
            body = m.group(3)
            if m.group(1) == "dff":
                outs = re.findall(r"\.Q\(\s*([^)\s]+)\s*\)", body)
            else:
                sig = [s.strip() for s in body.split(",")]
                outs = sig[:-1] if m.group(1) == "buf" else sig[:1]
            nets.update(o for o in outs if not o.startswith("1'b"))
    return nets

def load(design):
    df = pd.read_csv(f"{design}.csv", skipinitialspace=True)
    cc = df["controllability"].str.extract(r"CC0=(\S*)\s+CC1=(\S*)")
    df["cc0"] = pd.to_numeric(cc[0], errors="coerce")
    df["cc1"] = pd.to_numeric(cc[1], errors="coerce")
    df["label"] = df["Net_Name"].isin(trojan_nets(design)).astype(int)
    return df

FEATS = ["immediate_fanin","immediate_fanout","level_2_fanin","level_2_fanout","depth",
         "cc0","cc1","observability","distance_to_outputs","rarity","influence"]

def prep(df):
    X = df[FEATS].copy()
    for c in ["cc0","cc1","observability","distance_to_outputs"]:
        big = X[c].replace([np.inf], np.nan)
        X[c+"_missing"] = big.isna().astype(int)          # unobservable/uncontrollable is itself a signal
        X[c] = np.log1p(big.fillna(big.max() * 2 if big.notna().any() else 0))
    return RobustScaler().fit_transform(X)

def detectors(X, k):
    out = {}
    s = -IsolationForest(n_estimators=300, contamination="auto", random_state=0).fit(X).score_samples(X)
    out["IsolationForest"] = s
    out["LOF"] = -LocalOutlierFactor(n_neighbors=20).fit(X).negative_outlier_factor_
    km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)      # COTD-style: small cluster = suspicious
    size = np.bincount(km.labels_)
    d = np.linalg.norm(X - km.cluster_centers_[km.labels_], axis=1)
    out["KMeans-dist"] = d
    return out

def evaluate(y, score, frac):
    thr = np.quantile(score, 1 - frac)
    p = (score > thr).astype(int)
    tp = int(((p==1)&(y==1)).sum()); fp = int(((p==1)&(y==0)).sum())
    fn = int(((p==0)&(y==1)).sum()); tn = int(((p==0)&(y==0)).sum())
    pr = tp/(tp+fp) if tp+fp else 0; rc = tp/(tp+fn) if tp+fn else 0
    f1 = 2*pr*rc/(pr+rc) if pr+rc else 0
    return dict(TP=tp,FP=fp,FN=fn,TN=tn,precision=round(pr,3),recall=round(rc,3),F1=round(f1,3))

if __name__ == "__main__":
    for d in (sys.argv[1:] or ["design8","design48"]):
        df = load(d); y = df["label"].values; X = prep(df)
        print(f"\n== {d}: {len(df)} nets, {y.sum()} Trojan ({y.mean():.1%}) ==")
        from sklearn.metrics import roc_auc_score
        for name, s in detectors(X, 3).items():
            print(f"{name:16s} AUC={roc_auc_score(y,s):.3f}", evaluate(y, s, 0.10))
        print("per-feature mean (Trojan vs normal):")
        print(df.groupby("label")[FEATS].mean().round(2).T.to_string())