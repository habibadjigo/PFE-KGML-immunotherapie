# -*- coding: utf-8 -*-
"""V6 — held-out, stabilite de selection, multi-graines. Donnees CORRIGEES."""
import os, gc, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score
from sklearn.base import clone
from xgboost import XGBClassifier

SEED, K, D, OUT = 42, 51, "./data_v5/", "./v6/"
os.makedirs(OUT, exist_ok=True)
np.random.seed(SEED)

Xg = pd.read_csv(D + "features_guided_panel.csv", index_col=0)
clin = pd.read_csv(D + "imvigor210_clinical.csv").set_index("sample_id")
ya = clin.loc[Xg.index, "responder"]; m = ya.notna()
Xg = Xg[m.values]; Xg = Xg.loc[:, (Xg.std() > 1e-8) & Xg.notna().all()]
y_all = pd.to_numeric(ya[m]).astype(int).to_numpy(); ids = list(Xg.index)

cnt = pd.read_csv(D + "imvigor210_counts.csv", index_col=0)
gen = pd.read_csv(D + "imvigor210_genes.csv")
assert len(cnt) == len(gen)
expr = cnt.apply(pd.to_numeric, errors="coerce").fillna(0)
expr.index = gen["symbol"].astype(str).values
expr = expr.groupby(level=0).mean(); del cnt, gen; gc.collect()
FULL = np.log2((expr / expr.sum(axis=0).replace(0, np.nan)) * 1e6 + 1).T
del expr; gc.collect()
FULL = FULL.loc[[i for i in ids if i in FULL.index]]

tr_i, ho_i = train_test_split(np.arange(len(y_all)), test_size=60,
                              stratify=y_all, random_state=SEED)
train_ids = [ids[i] for i in tr_i]; heldout_ids = [ids[i] for i in ho_i]
y_tr, y_ho = y_all[tr_i], y_all[ho_i]
USABLE = FULL.loc[train_ids].std().loc[lambda s: s > 1e-8].index.tolist()
Xf_tr = FULL.loc[train_ids, USABLE].astype(np.float32)
Xf_ho = FULL.loc[heldout_ids, USABLE].astype(np.float32)
del FULL; gc.collect()
sel = SelectKBest(f_classif, k=K).fit(Xf_tr, y_tr)
GENES_SUP = list(pd.Index(USABLE)[sel.get_support()])
print(f"train {len(train_ids)} | held-out {len(heldout_ids)} | {len(USABLE)} genes utilisables")

spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
def MODELS(seed=SEED):
    return {
     "LogReg": Pipeline([("s", StandardScaler()), ("m", LogisticRegression(
        C=.03, class_weight="balanced", max_iter=5000, random_state=seed))]),
     "ElasticNet": Pipeline([("s", StandardScaler()), ("m", LogisticRegression(
        penalty="elasticnet", solver="saga", C=.1, l1_ratio=.5,
        class_weight="balanced", max_iter=1500, random_state=seed))]),
     "RandomForest": Pipeline([("s", StandardScaler()), ("m", RandomForestClassifier(
        n_estimators=400, min_samples_leaf=3, max_features="sqrt",
        class_weight="balanced", random_state=seed, n_jobs=1))]),
     "MLP": Pipeline([("s", StandardScaler()), ("m", MLPClassifier(
        hidden_layer_sizes=(16,), alpha=1.0, max_iter=2000, random_state=seed))]),
     "XGBoost": Pipeline([("s", StandardScaler()), ("m", XGBClassifier(
        n_estimators=200, max_depth=2, learning_rate=.05, subsample=.8,
        colsample_bytree=.7, scale_pos_weight=spw, eval_metric="logloss",
        random_state=seed, n_jobs=1, verbosity=0))]),
    }

def paired_boot(yv, pa, pb, n=2000, seed=SEED):
    rs = np.random.RandomState(seed); yv = np.asarray(yv)
    obs = roc_auc_score(yv, pa) - roc_auc_score(yv, pb); ds = []
    for _ in range(n):
        i = rs.randint(0, len(yv), len(yv))
        if len(np.unique(yv[i])) < 2: continue
        ds.append(roc_auc_score(yv[i], pa[i]) - roc_auc_score(yv[i], pb[i]))
    ds = np.array(ds); lo, hi = np.percentile(ds, [2.5, 97.5])
    return obs, lo, hi, max(2*min((ds <= 0).mean(), (ds >= 0).mean()), 1/n)

# ---------------------------------------------------------- 1. HELD-OUT
print("\n=== HELD-OUT SCELLE (60 patients) — donnees corrigees ===")
rows = []
Xg_tr, Xg_ho = Xg.loc[train_ids], Xg.loc[heldout_ids]
Xs_tr, Xs_ho = Xf_tr[GENES_SUP], Xf_ho[GENES_SUP]
for mn, p in MODELS().items():
    pg = clone(p).fit(Xg_tr, y_tr).predict_proba(Xg_ho)[:, 1]
    pb = clone(p).fit(Xs_tr, y_tr).predict_proba(Xs_ho)[:, 1]
    d, lo, hi, pv = paired_boot(y_ho, pg, pb)
    rows.append(dict(model=mn, auc_guided=roc_auc_score(y_ho, pg),
                     auc_blind=roc_auc_score(y_ho, pb), delta=d, lo=lo, hi=hi, p=pv))
    print(f"  {mn:14s} guide {rows[-1]['auc_guided']:.3f} | aveugle {rows[-1]['auc_blind']:.3f} "
          f"| dAUC {d:+.3f} [{lo:+.3f},{hi:+.3f}] p={pv:.4f}")
pd.DataFrame(rows).to_csv(OUT + "F_heldout.csv", index=False)

# ------------------------------------------- 2. STABILITE DE LA SELECTION
print("\n=== STABILITE DE LA SELECTION — 100 reechantillonnages ===")
rng = np.random.default_rng(7)
Xnp = Xf_tr.values; cols = np.array(USABLE); n = len(y_tr)

def jac(X, colnames, k, B=100):
    sels = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y_tr[i].sum() < 3: continue
        F, _ = f_classif(X[i], y_tr[i]); F = np.nan_to_num(F)
        sels.append(set(np.argsort(F)[::-1][:k]))
    js = [len(a & b)/len(a | b) for u, a in enumerate(sels) for b in sels[u+1:]]
    fr = pd.Series(np.concatenate([list(s) for s in sels])).value_counts()/len(sels)
    return float(np.mean(js)), len(set().union(*sels)), fr

j_libre, u_libre, fr_libre = jac(Xnp, cols, 51)
n50 = int((fr_libre > .5).sum())
print(f"  Selection LIBRE, {len(cols)} candidats, k=51 : Jaccard={j_libre:.3f} | "
      f"{u_libre} genes distincts | {n50} gene(s) >50%")
top = fr_libre.head(8)
print("   top :", ", ".join(f"{cols[i]} {f:.0%}" for i, f in top.items()))

Xg_np = Xg_tr.values; gcols = np.array(Xg_tr.columns)
lignes = [dict(espace=f"transcriptome entier (~{len(cols)} candidats)", k=51,
               jaccard=round(j_libre, 3), genes_distincts=u_libre, genes_sup_50=n50)]
for k in [5, 10, 25]:
    jj, uu, ff = jac(Xg_np, gcols, k)
    n5 = int((ff > .5).sum())
    lignes.append(dict(espace="prior guide (51 candidats)", k=k, jaccard=round(jj, 3),
                       genes_distincts=uu, genes_sup_50=n5))
    print(f"  Selection DANS le prior guide, k={k:2d}/51 : Jaccard={jj:.3f} | "
          f"{uu} genes distincts | {n5} genes >50%")
    if k == 10:
        print("   top 10 :", ", ".join(f"{gcols[i]} {f:.0%}" for i, f in ff.head(10).items()))
        pd.DataFrame({"gene": [gcols[i] for i in ff.index], "frequence": ff.values}) \
            .to_csv(OUT + "F_stabilite_prior.csv", index=False)
pd.DataFrame(lignes).to_csv(OUT + "F_stabilite.csv", index=False)
pd.DataFrame({"gene": [cols[i] for i in fr_libre.index], "frequence": fr_libre.values}) \
    .to_csv(OUT + "F_stabilite_libre.csv", index=False)

# ------------------------------------------------------- 3. MULTI-GRAINES
print("\n=== MULTI-GRAINES (modeles stochastiques, transfert non inclus) ===")
ms = []
for mn in ["RandomForest", "MLP", "XGBoost"]:
    ds = []
    for sd in [0, 1, 2, 3, 4]:
        p = MODELS(seed=sd)[mn]
        pg = clone(p).fit(Xg_tr, y_tr).predict_proba(Xg_ho)[:, 1]
        pb = clone(p).fit(Xs_tr, y_tr).predict_proba(Xs_ho)[:, 1]
        ds.append(roc_auc_score(y_ho, pg) - roc_auc_score(y_ho, pb))
    ms.append(dict(model=mn, moyenne=np.mean(ds), ecart_type=np.std(ds),
                   positives=int(sum(d > 0 for d in ds)), k=5))
    print(f"  {mn:14s} {np.mean(ds):+.3f} +/- {np.std(ds):.3f} | "
          f"{int(sum(d>0 for d in ds))}/5 graines positives")
pd.DataFrame(ms).to_csv(OUT + "F_multiseed.csv", index=False)
print("\nOK — F_heldout, F_stabilite, F_stabilite_libre, F_stabilite_prior, F_multiseed")
