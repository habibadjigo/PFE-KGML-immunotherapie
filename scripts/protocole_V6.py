# -*- coding: utf-8 -*-
"""
PFE — PROTOCOLE V5 : reproduction integrale et reproductible du protocole V3
============================================================================
Reconstitue depuis PFE_NOTEBOOK_FINAL.ipynb, avec les hyperparametres exacts.
Tout part des donnees brutes. Aucun CSV de resultat n'est suppose disponible.

Usage :  python3 protocole_V5.py
Sortie : F_*.csv, TABLEAU_RECAP.csv dans le dossier courant.
"""
import os, sys, warnings, gzip
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import torch, torch.nn as nn
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from xgboost import XGBClassifier

HAS_XGB = True
HAS_TORCH = True
SEED = 42
K = 51
D = os.environ.get("PFE_DATA", "./data_v5/")
OUT = "./v6/"
os.makedirs(OUT, exist_ok=True)
np.random.seed(SEED); torch.manual_seed(SEED)
print(f"donnees : {D}")





Xg_all = pd.read_csv(D + "features_guided_panel.csv", index_col=0)
Xv_all = pd.read_csv(D + "features_blind_top51.csv", index_col=0)
clin = pd.read_csv(D + "imvigor210_clinical.csv").set_index("sample_id")
ya = clin.loc[Xg_all.index, "responder"]; msk = ya.notna()
Xg_all, Xv_all = Xg_all[msk.values], Xv_all[msk.values]
y_all = pd.to_numeric(ya[msk]).astype(int).to_numpy()
qc = lambda X: X.loc[:, (X.std() > 1e-8) & X.notna().all()]
Xg_all, Xv_all = qc(Xg_all), qc(Xv_all)
ids = list(Xg_all.index)

cnt = pd.read_csv(D + "imvigor210_counts.csv", index_col=0)
gen = pd.read_csv(D + "imvigor210_genes.csv")
assert len(cnt) == len(gen), f"desalignement {len(cnt)} vs {len(gen)}"
expr = cnt.apply(pd.to_numeric, errors="coerce").fillna(0)
expr.index = gen["symbol"].astype(str).values; expr = expr.groupby(level=0).mean()
del gen
FULL = np.log2((expr / expr.sum(axis=0).replace(0, np.nan)) * 1e6 + 1).T
FULL = FULL.loc[[i for i in ids if i in FULL.index]]

tr_i, ho_i = train_test_split(np.arange(len(y_all)), test_size=60, stratify=y_all, random_state=SEED)
train_ids = [ids[i] for i in tr_i]; heldout_ids = [ids[i] for i in ho_i]
y_tr, y_ho = y_all[tr_i], y_all[ho_i]
USABLE = FULL.loc[train_ids].std().loc[lambda s: s > 1e-8].index.tolist()
Xf_tr = FULL.loc[train_ids, USABLE]

print("=" * 78); print("1. DONNEES"); print("=" * 78)
print(f"IMvigor210 : {len(y_all)} patients, {y_all.sum()} repondeurs "
      f"| train {len(train_ids)} | held-out {len(heldout_ids)}")



def log2_cpm_T(E):
    return np.log2(E.div(E.sum(axis=1).replace(0, np.nan), axis=0) * 1e6 + 1)

def load_irnet(cf, clf, suffix=None):
    E = pd.read_csv(D + cf, sep="\t", index_col=0); E.columns = [x.strip() for x in E.columns]
    Cl = pd.read_csv(D + clf, sep="\t"); Cl.columns = [x.strip() for x in Cl.columns]
    Cl["Pt"] = Cl["Pt"].astype(str).str.strip(); Cl = Cl.set_index("Pt")
    if suffix:
        E = E.rename(columns={x: (x[:-len(suffix)] if x.endswith(suffix) else x) for x in E.columns})
    E = E.loc[:, ~E.columns.duplicated()]; E = E.groupby(level=0).mean()
    cc = [x for x in E.columns if x in Cl.index]; E = E[cc]
    yy = pd.to_numeric(Cl.loc[cc, "Response"], errors="coerce"); k = yy.notna()
    return log2_cpm_T(E.loc[:, k.values].T.astype(float)), yy[k].astype(int).to_numpy()

COH = {}
COH["Kim"] = load_irnet("Kim_counts.txt", "Kim_clinic.txt", "_RNA")
COH["Liu"] = load_irnet("Liu_counts.txt", "Liu_clinic.txt")
E = pd.read_csv(D + "gide_expression_logtpm_centered.csv", index_col=0).T
Cl = pd.read_csv(D + "gide_clinical.csv"); Cl.index = Cl.iloc[:, 0].astype(str)
E.index = E.index.astype(str); cc = [x for x in E.index if x in Cl.index]
yy = pd.to_numeric(Cl.loc[cc, "responder"], errors="coerce"); k = yy.notna()
COH["Gide"] = (E.loc[cc][k.values], yy[k].astype(int).to_numpy())
E = pd.read_csv(D + "riaz_counts.csv", index_col=0).T
Cl = pd.read_csv(D + "riaz_clinical.csv")
Cl.index = Cl["Sample"].astype(str).str.replace("_pre", "", regex=False)
E.index = E.index.astype(str); cc = [x for x in E.index if x in Cl.index]
E = E.loc[cc].astype(float)
yy = pd.to_numeric(Cl.loc[cc, "responder"], errors="coerce"); k = yy.notna()
COH["Riaz"] = (log2_cpm_T(E[k.values]), yy[k].astype(int).to_numpy())
tpm = pd.read_csv(D + "GSE176307_salmon_tpm_gene_matrix_tsv.gz", sep="\t", index_col=0)
itrp = pd.read_csv(D + "ITRP_clinical.csv"); rose = itrp[itrp.cohort == "Rose"].set_index("Sample_id")
cc = [x for x in tpm.columns if x in rose.index]
E = np.log2(tpm[cc].T.astype(float) + 1); E = E.loc[:, ~E.columns.duplicated()]
COH["Rose"] = (E, (rose.loc[cc, "response_label"] == "R").astype(int).to_numpy())
rows = []
_p = D + "data_mrna_seq_tpm.txt"
_op = (lambda: gzip.open(_p + ".gz", "rt")) if os.path.exists(_p + ".gz") else (lambda: open(_p))
with _op() as f:
    hdr = f.readline().rstrip("\n").split("\t")
    for line in f: rows.append(line.rstrip("\n").split("\t"))
E = pd.DataFrame(rows, columns=hdr).set_index("Hugo_Symbol").apply(pd.to_numeric, errors="coerce")
E = E[~E.index.duplicated()]; E = np.log2(E.T.astype(float) + 1)
ic = pd.read_csv(D + "rcc_iatlas_immotion150_2018_clinical_data.tsv", sep="\t")
ic = ic[(ic["ICI Drug"] == "Atezolizumab") & ic["Responder"].notna()].set_index("Sample ID")
cc = [x for x in E.index if x in ic.index]
COH["IMmotion150"] = (E.loc[cc], ic.loc[cc, "Responder"].astype(bool).astype(int).to_numpy())



sel_tr = SelectKBest(f_classif, k=K).fit(Xf_tr, y_tr)
GENES_SUP = list(Xf_tr.columns[sel_tr.get_support()])
PANELS = {"guided": (Xg_all, list(Xg_all.columns)),
          "blind_sup": (FULL, GENES_SUP),
          "blind_var": (Xv_all, list(Xv_all.columns))}

print("\n" + "=" * 78); print("2. COUVERTURE DES GENES PAR COHORTE"); print("=" * 78)
print(f"{'cohorte':14s} {'n':>4s} {'Guided':>8s} {'BlindSup':>9s} {'BlindVar':>9s} {'commun G/BS':>12s}")
cov = []
for cn, (E, ye) in COH.items():
    g = [x for x in Xg_all.columns if x in E.columns]
    s = [x for x in GENES_SUP if x in E.columns]
    v = [x for x in Xv_all.columns if x in E.columns]
    cov.append(dict(cohort=cn, n=len(ye), g=len(g), s=len(s), v=len(v)))
    print(f"{cn:14s} {len(ye):4d} {len(g):6d}/51 {len(s):7d}/51 {len(v):7d}/51 {min(len(g),len(s)):12d}")
COV = pd.DataFrame(cov); COV.to_csv(OUT + "F_couverture.csv", index=False)
EXCLUDE = COV.loc[COV.s < 10, "cohort"].tolist()
print(f"\ncohortes ou le panel supervise a moins de 10 genes disponibles : {EXCLUDE}")
print("-> exclues de l'analyse principale a couverture equilibree")



spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
SIGNATURES = {
 "GEP":["CCL5","CD27","CD274","CD276","CD8A","CMKLR1","CXCL9","CXCR6","HLA-DQA1","HLA-DRB1",
        "HLA-E","IDO1","LAG3","NKG7","PDCD1LG2","PSMB10","STAT1","TIGIT"],
 "TGFb":["ACTA2","ACTG2","ADAM12","COL4A1","COL5A1","COL5A2","COL6A2","COL6A3","COL8A1","COMP",
         "FN1","GREM1","TAGLN","TGFB1","TGFBR2","VCAN","FBN1","SPARC","THBS2"],
 "CYT":["GZMA","PRF1"],"CD8":["CD8A","CD8B","GZMA","GZMB","GZMK","IFNG","EOMES","TBX21"],
 "Treg":["FOXP3","IL2RA","CTLA4","IKZF2","TNFRSF18","TNFRSF4"]}
SIG_SIGNS = {"GEP":1,"CD8":1,"CYT":1,"TGFb":-1,"Treg":0}; SN = list(SIGNATURES)

class SigNet(nn.Module):
    def __init__(s_, mask, signs):
        super().__init__()
        s_.register_buffer("mask", torch.tensor(mask)); s_.register_buffer("signs", torch.tensor(signs))
        s_.gw = nn.Parameter(torch.randn(*mask.shape)*.05)
        s_.ow = nn.Parameter(torch.zeros(mask.shape[1])); s_.b = nn.Parameter(torch.zeros(1))
    def eff(s_):
        sp = nn.functional.softplus(s_.ow)
        return torch.where(s_.signs > 0, sp, torch.where(s_.signs < 0, -sp, s_.ow))
    def forward(s_, x): return (torch.tanh(x @ (s_.gw*s_.mask))*s_.eff()).sum(1) + s_.b

class DenseN(nn.Module):
    def __init__(s_, ni, nh):
        super().__init__(); s_.l1 = nn.Linear(ni, nh); s_.l2 = nn.Linear(nh, 1)
    def forward(s_, x): return s_.l2(torch.tanh(s_.l1(x))).squeeze(1)

class TorchClf:
    """SignatureNet si le panel contient les signatures, sinon reseau dense de meme taille."""
    def __init__(self, seed=SEED): self.seed = seed
    def get_params(self, deep=True): return {"seed": self.seed}
    def set_params(self, **p):
        for k_, v in p.items(): setattr(self, k_, v)
        return self
    def fit(self, X, yy):
        torch.manual_seed(self.seed)
        cols = list(X.columns); Xv = X.to_numpy(dtype=float)
        self.sc_ = StandardScaler().fit(Xv)
        Z = torch.tensor(self.sc_.transform(Xv), dtype=torch.float32)
        yt = torch.tensor(np.asarray(yy, dtype=float), dtype=torch.float32)
        M = np.zeros((len(cols), len(SN)), dtype=np.float32)
        for j, s in enumerate(SN):
            for g in SIGNATURES[s]:
                if g in cols: M[cols.index(g), j] = 1.0
        self.masked_ = M.sum() > 0
        self.m_ = (SigNet(M, np.array([SIG_SIGNS[s] for s in SN], dtype=np.float32))
                   if self.masked_ else DenseN(Xv.shape[1], len(SN)))
        pw = torch.tensor([(yt == 0).sum()/max(float((yt == 1).sum()), 1.0)], dtype=torch.float32)
        lf = nn.BCEWithLogitsLoss(pos_weight=pw)
        opt = torch.optim.Adam(self.m_.parameters(), lr=.02, weight_decay=1e-2)
        for _ in range(400):
            opt.zero_grad(); lf(self.m_(Z), yt).backward(); opt.step()
        self.m_.eval(); return self
    def predict_proba(self, X):
        Z = torch.tensor(self.sc_.transform(X.to_numpy(dtype=float)), dtype=torch.float32)
        with torch.no_grad(): p = torch.sigmoid(self.m_(Z)).numpy()
        return np.column_stack([1-p, p])

def MODELS(seed=SEED):
    d = {
     "LogReg": Pipeline([("sc", StandardScaler()),
        ("m", LogisticRegression(C=.03, class_weight="balanced", max_iter=5000, random_state=seed))]),
     "ElasticNet": Pipeline([("sc", StandardScaler()),
        ("m", LogisticRegression(penalty="elasticnet", solver="saga", C=.1, l1_ratio=.5,
             class_weight="balanced", max_iter=1500, random_state=seed))]),
     "RandomForest": RandomForestClassifier(n_estimators=400, min_samples_leaf=3,
        max_features="sqrt", class_weight="balanced", random_state=seed, n_jobs=-1),
     "MLP": Pipeline([("sc", StandardScaler()),
        ("m", MLPClassifier(hidden_layer_sizes=(16,), alpha=1.0, max_iter=3000, random_state=seed))]),
     "SignatureNet": TorchClf(seed=seed),
    }
    if HAS_XGB:
        d["XGBoost"] = XGBClassifier(n_estimators=200, max_depth=2, learning_rate=.05,
            subsample=.8, colsample_bytree=.7, scale_pos_weight=spw, eval_metric="logloss",
            random_state=seed, n_jobs=-1, verbosity=0)
    return d

STOCHASTIC = {"RandomForest", "MLP", "SignatureNet", "XGBoost"}
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)
FOLDS = list(CV.split(np.zeros(len(y_tr)), y_tr))

def fitclone(m, X, yy):
    return TorchClf(seed=m.seed).fit(X, yy) if isinstance(m, TorchClf) else clone(m).fit(X, yy)

def paired_boot(yv, pa, pb, n=3000, seed=SEED):
    rs = np.random.RandomState(seed)
    obs = roc_auc_score(yv, pa) - roc_auc_score(yv, pb); d = []
    for _ in range(n):
        i = rs.randint(0, len(yv), len(yv))
        if len(np.unique(yv[i])) < 2: continue
        d.append(roc_auc_score(yv[i], pa[i]) - roc_auc_score(yv[i], pb[i]))
    d = np.array(d); lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2*min((d <= 0).mean(), (d >= 0).mean())
    return obs, lo, hi, min(max(p, 1/(len(d)+1)), 1.0)

verdict = lambda lo, hi: ("Guided superieur" if lo > 0 else
                          ("Blind superieur" if hi < 0 else "non significatif"))



print("\n" + "=" * 78); print("3. VALIDATION CROISEE INTERNE (selection imbriquee)"); print("=" * 78)
print(f"{'modele':14s} {'Guided':>8s} {'BlindSup':>9s} {'dAUC':>8s} {'IC95':>20s} {'p':>8s}  verdict")
int_rows = []
for mn, proto in MODELS().items():
    pg = np.zeros(len(y_tr)); pb = np.zeros(len(y_tr))
    for a, b in FOLDS:
        pg[b] = fitclone(proto, Xg_all.loc[train_ids].iloc[a], y_tr[a]) \
                .predict_proba(Xg_all.loc[train_ids].iloc[b])[:, 1]
        s = SelectKBest(f_classif, k=K).fit(Xf_tr.iloc[a], y_tr[a])
        g = list(Xf_tr.columns[s.get_support()])
        pb[b] = fitclone(proto, Xf_tr.iloc[a][g], y_tr[a]).predict_proba(Xf_tr.iloc[b][g])[:, 1]
    ag, ab = roc_auc_score(y_tr, pg), roc_auc_score(y_tr, pb)
    d, lo, hi, pv = paired_boot(y_tr, pg, pb)
    int_rows.append(dict(model=mn, auc_guided=ag, auc_blind_sup=ab,
                         delta=d, lo=lo, hi=hi, p=pv, verdict=verdict(lo, hi)))
    print(f"{mn:14s} {ag:8.3f} {ab:9.3f} {d:+8.3f} [{lo:+.3f},{hi:+.3f}] {pv:8.4f}  {verdict(lo,hi)}")
INT = pd.DataFrame(int_rows); INT.to_csv(OUT + "F_interne.csv", index=False)



print("\n" + "=" * 78); print("4. HELD-OUT SCELLE (60 patients)"); print("=" * 78)
print(f"{'modele':14s} {'Guided':>8s} {'BlindSup':>9s} {'dAUC':>8s} {'IC95':>20s} {'p':>8s}")
ho_rows = []
for mn, proto in MODELS().items():
    mg = fitclone(proto, Xg_all.loc[train_ids], y_tr)
    mb = fitclone(proto, Xf_tr[GENES_SUP], y_tr)
    pg = mg.predict_proba(Xg_all.loc[heldout_ids])[:, 1]
    pb = mb.predict_proba(FULL.loc[heldout_ids, GENES_SUP])[:, 1]
    d, lo, hi, pv = paired_boot(y_ho, pg, pb)
    ho_rows.append(dict(model=mn, auc_guided=roc_auc_score(y_ho, pg),
                        auc_blind_sup=roc_auc_score(y_ho, pb), delta=d, lo=lo, hi=hi, p=pv))
    print(f"{mn:14s} {roc_auc_score(y_ho,pg):8.3f} {roc_auc_score(y_ho,pb):9.3f} "
          f"{d:+8.3f} [{lo:+.3f},{hi:+.3f}] {pv:8.4f}")
HO = pd.DataFrame(ho_rows); HO.to_csv(OUT + "F_heldout.csv", index=False)



def align(E, cols):
    A = pd.DataFrame(0.0, index=E.index, columns=list(cols))
    sh = [x for x in cols if x in E.columns]; A[sh] = E[sh]
    return A

print("\n" + "=" * 78)
print("5. TRANSFERT — deux protocoles de couverture")
print("=" * 78)
FITTED = {mn: {"guided": fitclone(p, Xg_all.loc[train_ids], y_tr),
               "blind_sup": fitclone(p, Xf_tr[GENES_SUP], y_tr)}
          for mn, p in MODELS().items()}
ext_rows = []
for cn, (E, ye) in COH.items():
    ng = len([x for x in Xg_all.columns if x in E.columns])
    ns = len([x for x in GENES_SUP if x in E.columns])
    for mn in FITTED:
        pg = FITTED[mn]["guided"].predict_proba(align(E, Xg_all.columns))[:, 1]
        pb = FITTED[mn]["blind_sup"].predict_proba(align(E, GENES_SUP))[:, 1]
        d, lo, hi, pv = paired_boot(ye, pg, pb)
        ext_rows.append(dict(cohort=cn, model=mn, n=len(ye), cov_g=ng, cov_s=ns,
                             auc_guided=roc_auc_score(ye, pg), auc_blind_sup=roc_auc_score(ye, pb),
                             delta=d, lo=lo, hi=hi, p=pv))
EXT = pd.DataFrame(ext_rows); EXT["se"] = (EXT.hi - EXT.lo)/3.92
EXT.to_csv(OUT + "F_externe.csv", index=False)

def meta(d, se):
    w = 1/se**2; fe = (w*d).sum()/w.sum(); Q = (w*(d-fe)**2).sum(); k = len(d)
    den = w.sum() - (w**2).sum()/w.sum()
    tau2 = max(0.0, (Q-(k-1))/den) if den > 0 else 0.0
    w2 = 1/(se**2+tau2); p = (w2*d).sum()/w2.sum(); s = np.sqrt(1/w2.sum())
    I2 = max(0.0, 100*(Q-(k-1))/Q) if Q > 0 else 0.0
    return p, p-1.96*s, p+1.96*s, I2, 2*stats.norm.sf(abs(p/s))

for label, sub in [("A — toutes les cohortes", EXT),
                   ("B — cohortes a couverture suffisante du panel supervise (>=10/51)",
                    EXT[~EXT.cohort.isin(EXCLUDE)])]:
    print(f"\n{label}")
    print(f"  {'modele':14s} {'dAUC':>8s} {'IC95':>20s} {'I2':>5s} {'p':>8s}  {'pos':>5s}")
    est = []
    for mn, g in sub.groupby("model"):
        p, lo, hi, I2, pv = meta(g.delta.values, g.se.values)
        est.append(p)
        print(f"  {mn:14s} {p:+8.3f} [{lo:+.3f},{hi:+.3f}] {I2:4.0f}% {pv:8.4f}  "
              f"{int((g.delta>0).sum())}/{len(g)}")
    byc = sub.groupby("cohort").delta.mean()
    npos = int((byc > 0).sum())
    psg = stats.binomtest(npos, len(byc), .5, alternative="greater").pvalue
    print(f"  --- cohortes a effet moyen positif : {npos}/{len(byc)}  (signes p = {psg:.4f})")
    print(f"  --- estimations par modele : mediane {np.median(est):+.3f} "
          f"[min {min(est):+.3f} ; max {max(est):+.3f}]")
    print(f"      (pas de p-value globale : les modeles partagent les memes patients)")



print("\n" + "=" * 78); print("6. STABILITE DE LA SELECTION SUPERVISEE"); print("=" * 78)
jac = lambda a, b: len(set(a) & set(b))/max(len(set(a) | set(b)), 1)
rs = np.random.RandomState(0); panels = []
for _ in range(100):
    i = rs.choice(len(y_tr), len(y_tr), replace=True)
    if len(np.unique(y_tr[i])) < 2: continue
    s = SelectKBest(f_classif, k=K).fit(Xf_tr.iloc[i], y_tr[i])
    panels.append(list(Xf_tr.columns[s.get_support()]))
J = [jac(panels[a], panels[b]) for a in range(len(panels)) for b in range(a+1, len(panels))]
freq = pd.Series([g for p in panels for g in p]).value_counts()/len(panels)
print(f"\n{len(panels)} rechantillonnages bootstrap du train, selection refaite a zero")
print(f"  Jaccard : moyenne {np.mean(J):.3f} | mediane {np.median(J):.3f} "
      f"| [{np.percentile(J,5):.3f} ; {np.percentile(J,95):.3f}]")
print(f"  genes distincts apparus au moins une fois : {len(freq)}")
for s_ in [.5, .8, .9]:
    print(f"  genes selectionnes dans >= {int(s_*100)} % des tirages : {(freq >= s_).sum()}")
print("\n  10 genes les plus frequemment selectionnes :")
for g, f_ in freq.head(10).items(): print(f"    {g:16s} {100*f_:5.0f} %")
print("\n  Le panel Guided est fixe a priori : sa stabilite vaut 1 par construction,")
print("  ce n'est pas un resultat empirique mais une propriete du dispositif.")
freq.to_csv(OUT + "F_stabilite_freq.csv", header=["frequence"])



print("\n" + "=" * 78); print("7. MULTI-SEEDS (modeles stochastiques)"); print("=" * 78)
ms = []
for mn in [m for m in MODELS() if m in STOCHASTIC]:
    ds = []
    for sd in range(5):
        proto = MODELS(seed=sd)[mn]
        mg = fitclone(proto, Xg_all.loc[train_ids], y_tr)
        mb = fitclone(proto, Xf_tr[GENES_SUP], y_tr)
        vals = []
        for cn, (E, ye) in COH.items():
            if cn in EXCLUDE: continue
            pg = mg.predict_proba(align(E, Xg_all.columns))[:, 1]
            pb = mb.predict_proba(align(E, GENES_SUP))[:, 1]
            vals.append(roc_auc_score(ye, pg) - roc_auc_score(ye, pb))
        ds.append(np.mean(vals))
    ms.append(dict(model=mn, mean=np.mean(ds), sd=np.std(ds, ddof=1),
                   mn_=min(ds), mx=max(ds), pos=int(sum(np.array(ds) > 0)), n=len(ds)))
    print(f"  {mn:14s} dAUC moyen {np.mean(ds):+.3f} +/- {np.std(ds,ddof=1):.3f} "
          f"[{min(ds):+.3f} ; {max(ds):+.3f}]  signe positif {sum(np.array(ds)>0)}/{len(ds)}")
pd.DataFrame(ms).to_csv(OUT + "F_multiseed.csv", index=False)

json.dump({"exclude": EXCLUDE, "genes_sup": GENES_SUP,
           "jaccard_mean": float(np.mean(J)), "jaccard_median": float(np.median(J)),
           "n_genes_seen": int(len(freq)),
           "n_ge50": int((freq >= .5).sum()), "n_ge80": int((freq >= .8).sum())},
          open(D + "F_meta.json", "w"), indent=1)
print("\n-> F_interne.csv, F_heldout.csv, F_externe.csv, F_couverture.csv,")
print("   F_stabilite_freq.csv, F_multiseed.csv, F_meta.json")