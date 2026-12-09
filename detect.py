"""
Author: Drew Franke
Sources: scikit-learn documentation, Claude Sonnet 5.5, 
 Hassan Salmani: "COTD: Reference-Free Hardware Trojan Detection and 
 Recovery Based on Controllability and Observability in Gate-Level Netlist"
AI disclosure: Claude Sonnet 5.5 was used to assist in the development of this code
"""
import os, re, sys, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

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
    design = re.sub(r"\.csv$", "", design)
    df = pd.read_csv(f"{design}.csv")
    if "label" not in df.columns:
        info_path = f"netlists/Trojan_info_{design}.txt"
        if os.path.exists(info_path):
            df["label"] = np.where(df["Net_Name"].isin(trojan_nets(design)), "Trojan", "normal")
        else:
            df["label"] = None   # no ground truth available; detector still runs, scoring is skipped
    return df

COUNT = ["fanin","fanout","fanin2","fanout2","depth","dist_from_inputs","dist_to_outputs","fanin_cone",
         "fanout_cone","support","log2_paths","reconv","cc0","cc1","co"]
OTHER = ["influence","p1","rarity","in_min_rarity","cone_rare_frac","t_andlike","t_orlike","t_xorlike",
         "t_invbuf","t_flop","t_source","const_driven","nbr_mean_depth","nbr_mean_cone","nbr_mean_rarity"]
FEATS = COUNT + OTHER
SCORE_POS = ["support","fanin_cone","nbr_mean_cone","nbr_mean_depth"]; SCORE_NEG = ["in_min_rarity"]

def prep(df):
    X = df[FEATS].replace([np.inf, -np.inf], np.nan).copy()
    for c in ["cc0","cc1","co","dist_to_outputs"]:
        X[c+"_missing"] = X[c].isna().astype(float)        # unobservable/uncontrollable is itself a signal
        X[c] = X[c].fillna(X[c].max() * 2 if X[c].notna().any() else 0)
    for c in COUNT:
        X[c] = np.log1p(X[c])
    X = X.loc[:, X.std() > 0]
    return pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns, index=X.index)

def suspicious_cluster(Z, assign):
    pos = [c for c in SCORE_POS if c in Z]; neg = [c for c in SCORE_NEG if c in Z]
    s = []
    for k in (0, 1):
        m = Z[assign == k]
        s.append(m[pos].mean().mean() - (m[neg].mean().mean() if neg else 0))
    return int(np.argmax(s))

def detectors(X, k=2):
    out = {}
    km = KMeans(n_clusters=k, n_init=20, random_state=0).fit(X); a = km.labels_      # COTD-style clustering
    out["KMeans(k=2)"] = (suspicious_cluster(X, a) == a).astype(int)
    gm = GaussianMixture(k, covariance_type="diag", n_init=10, random_state=0).fit(X); a = gm.predict(X)
    out["GMM(k=2)"] = (suspicious_cluster(X, a) == a).astype(int)
    frac = out["KMeans(k=2)"].mean()
    s = -IsolationForest(n_estimators=300, random_state=0).fit(X).score_samples(X)
    out["IsolationForest"] = (s > np.quantile(s, 1 - frac)).astype(int)
    s = -LocalOutlierFactor(n_neighbors=20).fit(X).negative_outlier_factor_
    out["LOF"] = (s > np.quantile(s, 1 - frac)).astype(int)
    return out

def evaluate(y, p):
    tp = int(((p==1)&(y==1)).sum()); fp = int(((p==1)&(y==0)).sum())
    fn = int(((p==0)&(y==1)).sum()); tn = int(((p==0)&(y==0)).sum())
    pr = tp/(tp+fp) if tp+fp else 0; rc = tp/(tp+fn) if tp+fn else 0
    f1 = 2*pr*rc/(pr+rc) if pr+rc else 0
    return dict(TP=tp,FP=fp,FN=fn,TN=tn,precision=round(pr,3),recall=round(rc,3),F1=round(f1,3),
                FNR=round(fn/(tp+fn),3), FPR=round(fp/(fp+tn),3))

if __name__ == "__main__":
    for d in (sys.argv[1:] or ["design8","design48"]):
        d = re.sub(r"\.csv$", "", d)
        df = load(d); X = prep(df)
        preds = detectors(X)
        df["pred_KMeans"] = preds["KMeans(k=2)"]; df["pred_GMM"] = preds["GMM(k=2)"]
        if df["label"].isna().all():
            print(f"\n== {d}.csv: {len(df)} nets, no Trojan_info file found -> flags only, no scoring ==")
            print(f"KMeans flagged {int(preds['KMeans(k=2)'].sum())} nets, GMM flagged {int(preds['GMM(k=2)'].sum())} nets")
        else:
            y = (df["label"] == "Trojan").astype(int).values
            print(f"\n== {d}.csv: {len(df)} nets, {y.sum()} Trojan ({y.mean():.1%}) ==")
            print(pd.DataFrame({name: evaluate(y, p) for name, p in preds.items()}).T.to_string())
        df.to_csv(f"{d}_detected.csv", index=False)