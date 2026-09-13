# -*- coding: utf-8 -*-
"""
DERNIERES ANALYSES
  A. Hyperparametres regles par CV sur le TRAIN uniquement, pour chaque bras separement.
     Bras aveugle : selection refaite dans chaque pli, donc le reglage est imbrique.
  B. Meme cancer (Rose, vessie) contre autres cancers (5 cohortes).
"""
import os, gc, gzip, warnings, itertools
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold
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
np.random.seed(SEED)

Xg = pd.read_csv(D+"features_guided_panel.csv", index_col=0)
clin = pd.read_csv(D+"imvigor210_clinical.csv").set_index("sample_id")
ya = clin.loc[Xg.index, "responder"]; m = ya.notna()
Xg = Xg[m.values]; Xg = Xg.loc[:, (Xg.std() > 1e-8) & Xg.notna().all()]
y_all = pd.to_numeric(ya[m]).astype(int).to_numpy(); ids = list(Xg.index)
cnt = pd.read_csv(D+"imvigor210_counts.csv", index_col=0); gen = pd.read_csv(D+"imvigor210_genes.csv")
expr = cnt.apply(pd.to_numeric, errors="coerce").fillna(0)
expr.index = gen["symbol"].astype(str).values; expr = expr.groupby(level=0).mean()
del cnt, gen; gc.collect()
FULL = np.log2((expr/expr.sum(axis=0).replace(0, np.nan))*1e6+1).T.astype(np.float32)
del expr; gc.collect(); FULL = FULL.loc[[i for i in ids if i in FULL.index]]
tr_i, _ = train_test_split(np.arange(len(y_all)), test_size=60, stratify=y_all, random_state=SEED)
train_ids = [ids[i] for i in tr_i]; y_tr = y_all[tr_i]
FULL_TR = FULL.loc[train_ids]
USABLE = FULL_TR.std().loc[lambda s: s > 1e-8].index.tolist()
GENES_SUP = list(pd.Index(USABLE)[SelectKBest(f_classif, k=K).fit(FULL_TR[USABLE], y_tr).get_support()])
GUI = [g for g in Xg.columns if g in FULL.columns]
NEEDED = set(GUI) | set(GENES_SUP)
spw = float((y_tr == 0).sum()/max((y_tr == 1).sum(), 1))
print(f"train {len(train_ids)} | guide {len(GUI)} | aveugle {len(GENES_SUP)}")

# ------------------------------------------------ grilles
def mk(nom, prm):
    if nom == "LogReg":
        return Pipeline([("s", StandardScaler()), ("m", LogisticRegression(
            C=prm["C"], class_weight="balanced", max_iter=5000, random_state=SEED))])
    if nom == "ElasticNet":
        return Pipeline([("s", StandardScaler()), ("m", LogisticRegression(
            penalty="elasticnet", solver="saga", C=prm["C"], l1_ratio=prm["l1"],
            class_weight="balanced", max_iter=1200, random_state=SEED))])
    if nom == "RandomForest":
        return Pipeline([("s", StandardScaler()), ("m", RandomForestClassifier(
            n_estimators=300, min_samples_leaf=prm["leaf"], max_features=prm["mf"],
            class_weight="balanced", random_state=SEED, n_jobs=1))])
    if nom == "XGBoost":
        return Pipeline([("s", StandardScaler()), ("m", XGBClassifier(
            n_estimators=prm["n"], max_depth=prm["d"], learning_rate=.05, subsample=.8,
            colsample_bytree=.7, scale_pos_weight=spw, eval_metric="logloss",
            random_state=SEED, n_jobs=1, verbosity=0))])
    if nom == "MLP":
        return Pipeline([("s", StandardScaler()), ("m", MLPClassifier(
            hidden_layer_sizes=(prm["h"],), alpha=prm["a"], max_iter=1500, random_state=SEED))])

GRILLES = {
 "LogReg":       [{"C": c} for c in [.003, .01, .03, .1, .3, 1.]],
 "ElasticNet":   [{"C": c, "l1": l} for c in [.01, .1, 1.] for l in [.2, .5, .8]],
 "RandomForest": [{"leaf": l, "mf": f} for l in [1, 3, 8] for f in ["sqrt", 0.3]],
 "XGBoost":      [{"d": d, "n": n} for d in [2, 3] for n in [200, 400]],
 "MLP":          [{"h": h, "a": a} for h in [8, 16, 32] for a in [.1, 1., 10.]],
}

FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(y_tr)), y_tr))
# panels aveugles par pli, calcules une seule fois
PLIS = []
for tr, te in FOLDS:
    idtr = [train_ids[i] for i in tr]
    U = FULL_TR.loc[idtr].std().loc[lambda z: z > 1e-8].index
    g = list(U[SelectKBest(f_classif, k=K).fit(FULL_TR.loc[idtr, U], y_tr[tr]).get_support()])
    PLIS.append(g)

print("\n=== A. REGLAGE DES HYPERPARAMETRES (CV 5 plis sur le train seul) ===")
BEST = {}
for nom, grille in GRILLES.items():
    for bras in ["guide", "aveugle"]:
        scores = []
        for prm in grille:
            oof = np.zeros(len(y_tr))
            for k, (tr, te) in enumerate(FOLDS):
                if bras == "guide":
                    Xa, Xb = Xg.loc[[train_ids[i] for i in tr]], Xg.loc[[train_ids[i] for i in te]]
                else:
                    g = PLIS[k]
                    Xa = FULL_TR.loc[[train_ids[i] for i in tr], g]
                    Xb = FULL_TR.loc[[train_ids[i] for i in te], g]
                oof[te] = clone(mk(nom, prm)).fit(Xa, y_tr[tr]).predict_proba(Xb)[:, 1]
            scores.append((roc_auc_score(y_tr, oof), prm))
        scores.sort(key=lambda z: -z[0])
        BEST[(nom, bras)] = scores[0]
        print(f"  {nom:13s} {bras:8s} -> {scores[0][1]}  (AUC interne {scores[0][0]:.3f})")

pd.DataFrame([dict(modele=n, bras=b, params=str(v[1]), auc_interne=v[0])
              for (n, b), v in BEST.items()]).to_csv(OUT+"AUDIT_hyperparams.csv", index=False)

# ------------------------------------------------ cohortes
def align(E, cols):
    A = pd.DataFrame(0., index=E.index, columns=list(cols))
    sh = [x for x in cols if x in E.columns]; A[sh] = E[sh]; return A
def l2c(E): return np.log2(E.div(E.sum(axis=1).replace(0, np.nan), axis=0)*1e6+1)

def charger(nom):
    if nom in ("Kim", "Liu"):
        suf = "_RNA" if nom == "Kim" else None
        E = pd.read_csv(D+f"{nom}_counts.txt", sep="\t", index_col=0); E.columns = [x.strip() for x in E.columns]
        Cl = pd.read_csv(D+f"{nom}_clinic.txt", sep="\t"); Cl.columns = [x.strip() for x in Cl.columns]
        Cl["Pt"] = Cl["Pt"].astype(str).str.strip(); Cl = Cl.set_index("Pt")
        if suf: E = E.rename(columns={x: (x[:-len(suf)] if x.endswith(suf) else x) for x in E.columns})
        E = E.loc[:, ~E.columns.duplicated()].groupby(level=0).mean()
        cc = [x for x in E.columns if x in Cl.index]; E = E[cc]
        yy = pd.to_numeric(Cl.loc[cc, "Response"], errors="coerce"); k = yy.notna()
        return l2c(E.loc[:, k.values].T.astype(float)), yy[k].astype(int).to_numpy()
    if nom == "Gide":
        E = pd.read_csv(D+"gide_expression_logtpm_centered.csv", index_col=0).T
        Cl = pd.read_csv(D+"gide_clinical.csv"); Cl.index = Cl.iloc[:, 0].astype(str)
        E.index = E.index.astype(str); cc = [x for x in E.index if x in Cl.index]
        yy = pd.to_numeric(Cl.loc[cc, "responder"], errors="coerce"); k = yy.notna()
        return E.loc[cc][k.values], yy[k].astype(int).to_numpy()
    if nom == "Riaz":
        E = pd.read_csv(D+"riaz_counts.csv", index_col=0).T; Cl = pd.read_csv(D+"riaz_clinical.csv")
        Cl.index = Cl["Sample"].astype(str).str.replace("_pre", "", regex=False)
        E.index = E.index.astype(str); cc = [x for x in E.index if x in Cl.index]; E = E.loc[cc].astype(float)
        yy = pd.to_numeric(Cl.loc[cc, "responder"], errors="coerce"); k = yy.notna()
        return l2c(E[k.values]), yy[k].astype(int).to_numpy()
    if nom == "Rose":
        tpm = pd.read_csv(D+"GSE176307_salmon_tpm_gene_matrix_tsv.gz", sep="\t", index_col=0)
        itrp = pd.read_csv(D+"ITRP_clinical.csv"); rose = itrp[itrp.cohort == "Rose"].set_index("Sample_id")
        cc = [x for x in tpm.columns if x in rose.index]
        E = np.log2(tpm[cc].T.astype(float)+1); E = E.loc[:, ~E.columns.duplicated()]
        return E, (rose.loc[cc, "response_label"] == "R").astype(int).to_numpy()
    rows = []; p = D+"data_mrna_seq_tpm.txt"
    op = (lambda: gzip.open(p+".gz", "rt")) if os.path.exists(p+".gz") else (lambda: open(p))
    with op() as f:
        hdr = f.readline().rstrip("\n").split("\t")
        for line in f:
            if line.split("\t", 1)[0] in NEEDED: rows.append(line.rstrip("\n").split("\t"))
    E = pd.DataFrame(rows, columns=hdr).set_index("Hugo_Symbol").apply(pd.to_numeric, errors="coerce")
    E = E[~E.index.duplicated()]; E = np.log2(E.T.astype(float)+1)
    ick = pd.read_csv(D+"rcc_iatlas_immotion150_2018_clinical_data.tsv", sep="\t")
    ick = ick[(ick["ICI Drug"] == "Atezolizumab") & ick["Responder"].notna()].set_index("Sample ID")
    cc = [x for x in E.index if x in ick.index]
    return E.loc[cc], ick.loc[cc, "Responder"].astype(bool).astype(int).to_numpy()

CANC = {"Rose": "vessie", "Kim": "gastrique", "Liu": "melanome", "Gide": "melanome",
        "Riaz": "melanome", "IMmotion150": "rein"}
COH = {}
for nom in CANC:
    E, ye = charger(nom); COH[nom] = (E.loc[:, [c for c in E.columns if c in NEEDED]], ye)
    del E; gc.collect()

def paired_boot(yv, pa, pb, n=1500, seed=SEED):
    rs = np.random.RandomState(seed); yv = np.asarray(yv)
    obs = roc_auc_score(yv, pa)-roc_auc_score(yv, pb); ds = []
    for _ in range(n):
        i = rs.randint(0, len(yv), len(yv))
        if len(np.unique(yv[i])) < 2: continue
        ds.append(roc_auc_score(yv[i], pa[i])-roc_auc_score(yv[i], pb[i]))
    ds = np.array(ds); lo, hi = np.percentile(ds, [2.5, 97.5])
    return obs, lo, hi, max(2*min((ds <= 0).mean(), (ds >= 0).mean()), 1/n)

def meta(d, se):
    w = 1/se**2; fe = (w*d).sum()/w.sum(); Q = (w*(d-fe)**2).sum(); k = len(d)
    den = w.sum()-(w**2).sum()/w.sum(); tau2 = max(0., (Q-(k-1))/den) if den > 0 else 0.
    w2 = 1/(se**2+tau2); p = (w2*d).sum()/w2.sum(); s = np.sqrt(1/w2.sum())
    I2 = max(0., 100*(Q-(k-1))/Q) if Q > 0 else 0.
    return p, p-1.96*s, p+1.96*s, I2, 2*stats.norm.sf(abs(p/s))

print("\n=== TRANSFERT AVEC HYPERPARAMETRES REGLES ===")
rows = []
for nom in GRILLES:
    mg = clone(mk(nom, BEST[(nom, "guide")][1])).fit(Xg.loc[train_ids], y_tr)
    mb = clone(mk(nom, BEST[(nom, "aveugle")][1])).fit(FULL_TR[GENES_SUP], y_tr)
    for coh, (E, ye) in COH.items():
        pg = mg.predict_proba(align(E, GUI))[:, 1]
        pb = mb.predict_proba(align(E, GENES_SUP))[:, 1]
        d, lo, hi, pv = paired_boot(ye, pg, pb)
        rows.append(dict(model=nom, cohort=coh, cancer=CANC[coh], n=len(ye),
                         auc_guided=roc_auc_score(ye, pg), auc_blind=roc_auc_score(ye, pb),
                         delta=d, lo=lo, hi=hi, p=pv, se=(hi-lo)/3.92))
T = pd.DataFrame(rows); T.to_csv(OUT+"AUDIT_transfert_regle.csv", index=False)
mr = []
for nom, g in T.groupby("model"):
    p_, lo, hi, I2, pv = meta(g.delta.values, g.se.values)
    mr.append(dict(model=nom, delta=p_, lo=lo, hi=hi, I2=I2, p=pv, pos=int((g.delta > 0).sum())))
    print(f"  {nom:13s} dAUC = {p_:+.3f} [{lo:+.3f},{hi:+.3f}]  I2={I2:3.0f}%  p={pv:.4f}  {int((g.delta>0).sum())}/6")
pd.DataFrame(mr).to_csv(OUT+"AUDIT_meta_regle.csv", index=False)

print("\n=== B. MEME CANCER CONTRE AUTRE CANCER ===")
res = []
for lab, sub in [("Vessie (Rose) — meme cancer", T[T.cohort == "Rose"]),
                 ("Autres cancers (5 cohortes)", T[T.cohort != "Rose"])]:
    p_, lo, hi, I2, pv = meta(sub.delta.values, sub.se.values)
    res.append(dict(groupe=lab, k=len(sub), delta=p_, lo=lo, hi=hi, I2=I2, p=pv,
                    auc_guided=sub.auc_guided.mean(), auc_blind=sub.auc_blind.mean()))
    print(f"  {lab:30s} dAUC = {p_:+.3f} [{lo:+.3f},{hi:+.3f}]  p={pv:.4f}  "
          f"AUC guide {sub.auc_guided.mean():.3f} | aveugle {sub.auc_blind.mean():.3f}")
pd.DataFrame(res).to_csv(OUT+"AUDIT_meme_cancer.csv", index=False)
print("\nEcrit : AUDIT_hyperparams, AUDIT_transfert_regle, AUDIT_meta_regle, AUDIT_meme_cancer")
