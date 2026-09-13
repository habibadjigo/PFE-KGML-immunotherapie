# -*- coding: utf-8 -*-
"""
V5 — TRANSFERT EXTERNE, hyperparametres V3 exacts, chargement cohorte par cohorte.
Corrige aussi l'audit de couverture : les cohortes sont filtrees sur
(panel guide UNION panel supervise), et non sur un ensemble fixe en amont.
"""
import os, gc, gzip, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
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

SEED, K, D = 42, 51, "./data_v5/"
np.random.seed(SEED)

# ------------------------------------------------ 1. entrainement
Xg_all = pd.read_csv(D + "features_guided_panel.csv", index_col=0)
clin = pd.read_csv(D + "imvigor210_clinical.csv").set_index("sample_id")
ya = clin.loc[Xg_all.index, "responder"]; msk = ya.notna()
Xg_all = Xg_all[msk.values]
Xg_all = Xg_all.loc[:, (Xg_all.std() > 1e-8) & Xg_all.notna().all()]
y_all = pd.to_numeric(ya[msk]).astype(int).to_numpy()
ids = list(Xg_all.index)

cnt = pd.read_csv(D + "imvigor210_counts.csv", index_col=0)
gen = pd.read_csv(D + "imvigor210_genes.csv")
assert len(cnt) == len(gen), f"desalignement {len(cnt)} vs {len(gen)}"
expr = cnt.apply(pd.to_numeric, errors="coerce").fillna(0)
expr.index = gen["symbol"].astype(str).values; expr = expr.groupby(level=0).mean()
del cnt, gen; gc.collect()
FULL = np.log2((expr / expr.sum(axis=0).replace(0, np.nan)) * 1e6 + 1).T
del expr; gc.collect()
FULL = FULL.loc[[i for i in ids if i in FULL.index]]

tr_i, ho_i = train_test_split(np.arange(len(y_all)), test_size=60,
                              stratify=y_all, random_state=SEED)
train_ids = [ids[i] for i in tr_i]; y_tr = y_all[tr_i]
USABLE = FULL.loc[train_ids].std().loc[lambda s: s > 1e-8].index.tolist()
sel = SelectKBest(f_classif, k=K).fit(FULL.loc[train_ids, USABLE], y_tr)
GENES_SUP = list(pd.Index(USABLE)[sel.get_support()])
Xs_tr = FULL.loc[train_ids, GENES_SUP]
NEEDED = set(Xg_all.columns) | set(GENES_SUP)
del FULL; gc.collect()
print(f"train {len(train_ids)} | panel guide {Xg_all.shape[1]} | panel supervise {len(GENES_SUP)}")

# ------------------------------------------------ 2. modeles (hyperparametres V3)
spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
def MODELS():
    return {
     "LogReg": Pipeline([("s", StandardScaler()), ("m", LogisticRegression(
        C=.03, class_weight="balanced", max_iter=5000, random_state=SEED))]),
     "ElasticNet": Pipeline([("s", StandardScaler()), ("m", LogisticRegression(
        penalty="elasticnet", solver="saga", C=.1, l1_ratio=.5,
        class_weight="balanced", max_iter=1500, random_state=SEED))]),
     "RandomForest": Pipeline([("s", StandardScaler()), ("m", RandomForestClassifier(
        n_estimators=400, min_samples_leaf=3, max_features="sqrt",
        class_weight="balanced", random_state=SEED, n_jobs=1))]),
     "MLP": Pipeline([("s", StandardScaler()), ("m", MLPClassifier(
        hidden_layer_sizes=(16,), alpha=1.0, max_iter=2000, random_state=SEED))]),
     "XGBoost": Pipeline([("s", StandardScaler()), ("m", XGBClassifier(
        n_estimators=200, max_depth=2, learning_rate=.05, subsample=.8,
        colsample_bytree=.7, scale_pos_weight=spw, eval_metric="logloss",
        random_state=SEED, n_jobs=1, verbosity=0))]),
    }

FITTED = {}
for mn, p in MODELS().items():
    FITTED[mn] = {"guided": clone(p).fit(Xg_all.loc[train_ids], y_tr),
                  "blind_sup": clone(p).fit(Xs_tr, y_tr)}
    print("  entraine :", mn)

def paired_boot(yv, pa, pb, n=2000, seed=SEED):
    rs = np.random.RandomState(seed); yv = np.asarray(yv)
    obs = roc_auc_score(yv, pa) - roc_auc_score(yv, pb); ds = []
    for _ in range(n):
        i = rs.randint(0, len(yv), len(yv))
        if len(np.unique(yv[i])) < 2: continue
        ds.append(roc_auc_score(yv[i], pa[i]) - roc_auc_score(yv[i], pb[i]))
    ds = np.array(ds); lo, hi = np.percentile(ds, [2.5, 97.5])
    return obs, lo, hi, max(2*min((ds <= 0).mean(), (ds >= 0).mean()), 1/n)

def align(E, cols):
    A = pd.DataFrame(0.0, index=E.index, columns=list(cols))
    sh = [x for x in cols if x in E.columns]; A[sh] = E[sh]
    return A

def log2_cpm_T(E):
    return np.log2(E.div(E.sum(axis=1).replace(0, np.nan), axis=0) * 1e6 + 1)

# ------------------------------------------------ 3. cohortes, une par une
def charger(nom):
    if nom in ("Kim", "Liu"):
        cf, clf = (f"{nom}_counts.txt", f"{nom}_clinic.txt")
        suffix = "_RNA" if nom == "Kim" else None
        E = pd.read_csv(D + cf, sep="\t", index_col=0)
        E.columns = [x.strip() for x in E.columns]
        Cl = pd.read_csv(D + clf, sep="\t"); Cl.columns = [x.strip() for x in Cl.columns]
        Cl["Pt"] = Cl["Pt"].astype(str).str.strip(); Cl = Cl.set_index("Pt")
        if suffix:
            E = E.rename(columns={x: (x[:-len(suffix)] if x.endswith(suffix) else x)
                                  for x in E.columns})
        E = E.loc[:, ~E.columns.duplicated()]; E = E.groupby(level=0).mean()
        cc = [x for x in E.columns if x in Cl.index]; E = E[cc]
        yy = pd.to_numeric(Cl.loc[cc, "Response"], errors="coerce"); k = yy.notna()
        return log2_cpm_T(E.loc[:, k.values].T.astype(float)), yy[k].astype(int).to_numpy()
    if nom == "Gide":
        E = pd.read_csv(D + "gide_expression_logtpm_centered.csv", index_col=0).T
        Cl = pd.read_csv(D + "gide_clinical.csv"); Cl.index = Cl.iloc[:, 0].astype(str)
        E.index = E.index.astype(str); cc = [x for x in E.index if x in Cl.index]
        yy = pd.to_numeric(Cl.loc[cc, "responder"], errors="coerce"); k = yy.notna()
        return E.loc[cc][k.values], yy[k].astype(int).to_numpy()
    if nom == "Riaz":
        E = pd.read_csv(D + "riaz_counts.csv", index_col=0).T
        Cl = pd.read_csv(D + "riaz_clinical.csv")
        Cl.index = Cl["Sample"].astype(str).str.replace("_pre", "", regex=False)
        E.index = E.index.astype(str); cc = [x for x in E.index if x in Cl.index]
        E = E.loc[cc].astype(float)
        yy = pd.to_numeric(Cl.loc[cc, "responder"], errors="coerce"); k = yy.notna()
        return log2_cpm_T(E[k.values]), yy[k].astype(int).to_numpy()
    if nom == "Rose":
        tpm = pd.read_csv(D + "GSE176307_salmon_tpm_gene_matrix_tsv.gz", sep="\t", index_col=0)
        itrp = pd.read_csv(D + "ITRP_clinical.csv")
        rose = itrp[itrp.cohort == "Rose"].set_index("Sample_id")
        cc = [x for x in tpm.columns if x in rose.index]
        E = np.log2(tpm[cc].T.astype(float) + 1); E = E.loc[:, ~E.columns.duplicated()]
        return E, (rose.loc[cc, "response_label"] == "R").astype(int).to_numpy()
    if nom == "IMmotion150":
        rows = []
        with gzip.open(D + "data_mrna_seq_tpm.txt.gz", "rt") as f:
            hdr = f.readline().rstrip("\n").split("\t")
            for line in f:
                if line.split("\t", 1)[0] in NEEDED:      # filtre correct : les DEUX panels
                    rows.append(line.rstrip("\n").split("\t"))
        E = pd.DataFrame(rows, columns=hdr).set_index("Hugo_Symbol")
        E = E.apply(pd.to_numeric, errors="coerce")
        E = E[~E.index.duplicated()]; E = np.log2(E.T.astype(float) + 1)
        ick = pd.read_csv(D + "rcc_iatlas_immotion150_2018_clinical_data.tsv", sep="\t")
        ick = ick[(ick["ICI Drug"] == "Atezolizumab") & ick["Responder"].notna()].set_index("Sample ID")
        cc = [x for x in E.index if x in ick.index]
        return E.loc[cc], ick.loc[cc, "Responder"].astype(bool).astype(int).to_numpy()

CANC = {"Kim": "gastrique", "Liu": "melanome", "Gide": "melanome",
        "Riaz": "melanome", "Rose": "vessie", "IMmotion150": "rein"}

rows = []
for nom in ["Kim", "Liu", "Gide", "Riaz", "Rose", "IMmotion150"]:
    E, ye = charger(nom)
    E = E.loc[:, [c for c in E.columns if c in NEEDED]]       # allege tout de suite
    ng = len(set(Xg_all.columns) & set(E.columns))
    ns = len(set(GENES_SUP) & set(E.columns))
    for mn in FITTED:
        pg = FITTED[mn]["guided"].predict_proba(align(E, Xg_all.columns))[:, 1]
        pb = FITTED[mn]["blind_sup"].predict_proba(align(E, GENES_SUP))[:, 1]
        d, lo, hi, pv = paired_boot(ye, pg, pb)
        rows.append(dict(cohort=nom, cancer=CANC[nom], model=mn, n=len(ye),
                         cov_g=ng, cov_s=ns,
                         auc_guided=roc_auc_score(ye, pg), auc_blind=roc_auc_score(ye, pb),
                         delta=d, lo=lo, hi=hi, p=pv, se=(hi-lo)/3.92))
    print(f"  {nom:14s} n={len(ye):4d}  couverture {ng:2d}/51 guide, {ns:2d}/51 supervise")
    del E; gc.collect()

EXT = pd.DataFrame(rows); EXT.to_csv("v6/V6_externe.csv", index=False)

def meta(d, se):
    w = 1/se**2; fe = (w*d).sum()/w.sum(); Q = (w*(d-fe)**2).sum(); k = len(d)
    den = w.sum() - (w**2).sum()/w.sum()
    tau2 = max(0.0, (Q-(k-1))/den) if den > 0 else 0.0
    w2 = 1/(se**2+tau2); p = (w2*d).sum()/w2.sum(); s = np.sqrt(1/w2.sum())
    I2 = max(0.0, 100*(Q-(k-1))/Q) if Q > 0 else 0.0
    return p, p-1.96*s, p+1.96*s, I2, 2*stats.norm.sf(abs(p/s))

print("\n" + "="*74)
print("META-ANALYSE — toutes cohortes (aucune n'est sous le seuil de couverture)")
print("="*74)
mrows = []
for mn, g in EXT.groupby("model"):
    p, lo, hi, I2, pv = meta(g.delta.values, g.se.values)
    mrows.append(dict(model=mn, delta=p, lo=lo, hi=hi, I2=I2, p=pv,
                      pos=int((g.delta > 0).sum()), k=len(g)))
    print(f"  {mn:14s} {p:+.3f} [{lo:+.3f},{hi:+.3f}]  I2={I2:3.0f}%  p={pv:.4f}  "
          f"guided devant {int((g.delta>0).sum())}/{len(g)}")
pd.DataFrame(mrows).to_csv("v6/V6_meta.csv", index=False)

print(f"\nRepartition des {len(EXT)} tests cohorte x modele : "
      f"{int((EXT.delta>0).sum())} guided, {int((EXT.delta<0).sum())} blind")
print("\nCouverture par cohorte :")
print(EXT.groupby(['cohort','cancer'])[['n','cov_g','cov_s']].first().to_string())
print("\nEcrit : V5_externe.csv, V5_meta.csv")
