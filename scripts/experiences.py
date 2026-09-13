# -*- coding: utf-8 -*-
"""
Deux experiences pour renforcer le projet :
  A. Riaz stratifie par pretraitement (NIV3-PROG anti-CTLA-4 vs NIV3-NAIVE)
  B. Contrainte contre capacite : le transfert augmente-t-il quand on contraint le modele ?
"""
import os, gc, gzip, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score
from sklearn.base import clone

SEED, K, D, OUT = 42, 51, "./data_v5/", "./v6/"
np.random.seed(SEED)

# ---------------------------------------------------------- entrainement
Xg = pd.read_csv(D + "features_guided_panel.csv", index_col=0)
clin = pd.read_csv(D + "imvigor210_clinical.csv").set_index("sample_id")
ya = clin.loc[Xg.index, "responder"]; m = ya.notna()
Xg = Xg[m.values]; Xg = Xg.loc[:, (Xg.std() > 1e-8) & Xg.notna().all()]
y_all = pd.to_numeric(ya[m]).astype(int).to_numpy(); ids = list(Xg.index)

cnt = pd.read_csv(D + "imvigor210_counts.csv", index_col=0)
gen = pd.read_csv(D + "imvigor210_genes.csv")
expr = cnt.apply(pd.to_numeric, errors="coerce").fillna(0)
expr.index = gen["symbol"].astype(str).values
expr = expr.groupby(level=0).mean(); del cnt, gen; gc.collect()
FULL = np.log2((expr / expr.sum(axis=0).replace(0, np.nan)) * 1e6 + 1).T.astype(np.float32)
del expr; gc.collect()
FULL = FULL.loc[[i for i in ids if i in FULL.index]]

tr_i, _ = train_test_split(np.arange(len(y_all)), test_size=60, stratify=y_all, random_state=SEED)
train_ids = [ids[i] for i in tr_i]; y_tr = y_all[tr_i]
USABLE = FULL.loc[train_ids].std().loc[lambda s: s > 1e-8].index.tolist()
sel = SelectKBest(f_classif, k=K).fit(FULL.loc[train_ids, USABLE], y_tr)
GENES_SUP = list(pd.Index(USABLE)[sel.get_support()])
NEEDED = set(Xg.columns) | set(GENES_SUP)
Xg_tr = Xg.loc[train_ids]; Xs_tr = FULL.loc[train_ids, GENES_SUP]
del FULL; gc.collect()
print(f"train {len(train_ids)} | guide {Xg_tr.shape[1]} | aveugle {len(GENES_SUP)}")

def paired_boot(yv, pa, pb, n=2000, seed=SEED):
    rs = np.random.RandomState(seed); yv = np.asarray(yv)
    obs = roc_auc_score(yv, pa) - roc_auc_score(yv, pb); ds = []
    for _ in range(n):
        i = rs.randint(0, len(yv), len(yv))
        if len(np.unique(yv[i])) < 2: continue
        ds.append(roc_auc_score(yv[i], pa[i]) - roc_auc_score(yv[i], pb[i]))
    ds = np.array(ds); lo, hi = np.percentile(ds, [2.5, 97.5])
    return obs, lo, hi, max(2*min((ds <= 0).mean(), (ds >= 0).mean()), 1/n)

def meta(d, se):
    w = 1/se**2; fe = (w*d).sum()/w.sum(); Q = (w*(d-fe)**2).sum(); k = len(d)
    den = w.sum()-(w**2).sum()/w.sum()
    tau2 = max(0.0, (Q-(k-1))/den) if den > 0 else 0.0
    w2 = 1/(se**2+tau2); p = (w2*d).sum()/w2.sum(); s = np.sqrt(1/w2.sum())
    I2 = max(0.0, 100*(Q-(k-1))/Q) if Q > 0 else 0.0
    return p, p-1.96*s, p+1.96*s, I2, 2*stats.norm.sf(abs(p/s))

def align(E, cols):
    A = pd.DataFrame(0.0, index=E.index, columns=list(cols))
    sh = [x for x in cols if x in E.columns]; A[sh] = E[sh]
    return A

def log2_cpm_T(E):
    return np.log2(E.div(E.sum(axis=1).replace(0, np.nan), axis=0) * 1e6 + 1)

# ---------------------------------------------------------- cohortes
def charger(nom):
    if nom in ("Kim", "Liu"):
        suffix = "_RNA" if nom == "Kim" else None
        E = pd.read_csv(D + f"{nom}_counts.txt", sep="\t", index_col=0)
        E.columns = [x.strip() for x in E.columns]
        Cl = pd.read_csv(D + f"{nom}_clinic.txt", sep="\t")
        Cl.columns = [x.strip() for x in Cl.columns]
        Cl["Pt"] = Cl["Pt"].astype(str).str.strip(); Cl = Cl.set_index("Pt")
        if suffix:
            E = E.rename(columns={x: (x[:-len(suffix)] if x.endswith(suffix) else x) for x in E.columns})
        E = E.loc[:, ~E.columns.duplicated()]; E = E.groupby(level=0).mean()
        cc = [x for x in E.columns if x in Cl.index]; E = E[cc]
        yy = pd.to_numeric(Cl.loc[cc, "Response"], errors="coerce"); k = yy.notna()
        return log2_cpm_T(E.loc[:, k.values].T.astype(float)), yy[k].astype(int).to_numpy(), None
    if nom == "Gide":
        E = pd.read_csv(D + "gide_expression_logtpm_centered.csv", index_col=0).T
        Cl = pd.read_csv(D + "gide_clinical.csv"); Cl.index = Cl.iloc[:, 0].astype(str)
        E.index = E.index.astype(str); cc = [x for x in E.index if x in Cl.index]
        yy = pd.to_numeric(Cl.loc[cc, "responder"], errors="coerce"); k = yy.notna()
        return E.loc[cc][k.values], yy[k].astype(int).to_numpy(), None
    if nom == "Riaz":
        E = pd.read_csv(D + "riaz_counts.csv", index_col=0).T
        Cl = pd.read_csv(D + "riaz_clinical.csv")
        Cl.index = Cl["Sample"].astype(str).str.replace("_pre", "", regex=False)
        E.index = E.index.astype(str); cc = [x for x in E.index if x in Cl.index]
        E = E.loc[cc].astype(float); sub = Cl.loc[cc, "Cohort"]
        yy = pd.to_numeric(Cl.loc[cc, "responder"], errors="coerce"); k = yy.notna()
        return log2_cpm_T(E[k.values]), yy[k].astype(int).to_numpy(), sub[k.values].to_numpy()
    if nom == "Rose":
        tpm = pd.read_csv(D + "GSE176307_salmon_tpm_gene_matrix_tsv.gz", sep="\t", index_col=0)
        itrp = pd.read_csv(D + "ITRP_clinical.csv")
        rose = itrp[itrp.cohort == "Rose"].set_index("Sample_id")
        cc = [x for x in tpm.columns if x in rose.index]
        E = np.log2(tpm[cc].T.astype(float) + 1); E = E.loc[:, ~E.columns.duplicated()]
        return E, (rose.loc[cc, "response_label"] == "R").astype(int).to_numpy(), None
    if nom == "IMmotion150":
        rows = []
        p = D + "data_mrna_seq_tpm.txt"
        op = (lambda: gzip.open(p + ".gz", "rt")) if os.path.exists(p + ".gz") else (lambda: open(p))
        with op() as f:
            hdr = f.readline().rstrip("\n").split("\t")
            for line in f:
                if line.split("\t", 1)[0] in NEEDED: rows.append(line.rstrip("\n").split("\t"))
        E = pd.DataFrame(rows, columns=hdr).set_index("Hugo_Symbol").apply(pd.to_numeric, errors="coerce")
        E = E[~E.index.duplicated()]; E = np.log2(E.T.astype(float) + 1)
        ick = pd.read_csv(D + "rcc_iatlas_immotion150_2018_clinical_data.tsv", sep="\t")
        ick = ick[(ick["ICI Drug"] == "Atezolizumab") & ick["Responder"].notna()].set_index("Sample ID")
        cc = [x for x in E.index if x in ick.index]
        return E.loc[cc], ick.loc[cc, "Responder"].astype(bool).astype(int).to_numpy(), None

COH = {}
for nom in ["Kim", "Liu", "Gide", "Riaz", "Rose", "IMmotion150"]:
    E, ye, sub = charger(nom)
    E = E.loc[:, [c for c in E.columns if c in NEEDED]]
    COH[nom] = (align(E, Xg.columns), align(E, GENES_SUP), ye, sub)
    del E; gc.collect()
print("cohortes chargées")

# ================================================== A. RIAZ STRATIFIE
print("\n" + "="*72)
print("A. RIAZ — stratification par pretraitement anti-CTLA-4")
print("="*72)
Ag, Ab, ye, sub = COH["Riaz"]
print(pd.Series(sub).value_counts().to_string())

MODELES = {
 "LogReg": Pipeline([("s", StandardScaler()), ("m", LogisticRegression(
    C=.03, class_weight="balanced", max_iter=5000, random_state=SEED))]),
 "ElasticNet": Pipeline([("s", StandardScaler()), ("m", LogisticRegression(
    penalty="elasticnet", solver="saga", C=.1, l1_ratio=.5, class_weight="balanced",
    max_iter=1500, random_state=SEED))]),
}
rows = []
for mn, p in MODELES.items():
    mg = clone(p).fit(Xg_tr, y_tr); mb = clone(p).fit(Xs_tr, y_tr)
    pg = mg.predict_proba(Ag)[:, 1]; pb = mb.predict_proba(Ab)[:, 1]
    for grp in ["TOUS", "NIV3-NAIVE", "NIV3-PROG"]:
        k = np.ones(len(ye), bool) if grp == "TOUS" else (sub == grp)
        if k.sum() < 12 or len(np.unique(ye[k])) < 2: continue
        d, lo, hi, pv = paired_boot(ye[k], pg[k], pb[k])
        rows.append(dict(modele=mn, groupe=grp, n=int(k.sum()), repondeurs=int(ye[k].sum()),
                         auc_guided=roc_auc_score(ye[k], pg[k]), auc_blind=roc_auc_score(ye[k], pb[k]),
                         delta=d, lo=lo, hi=hi, p=pv))
        print(f"  {mn:11s} {grp:11s} n={int(k.sum()):3d} ({int(ye[k].sum())} rep.)  "
              f"guide {rows[-1]['auc_guided']:.3f} | aveugle {rows[-1]['auc_blind']:.3f}  "
              f"dAUC={d:+.3f} [{lo:+.3f},{hi:+.3f}] p={pv:.3f}")
pd.DataFrame(rows).to_csv(OUT + "riaz_stratifie.csv", index=False)

# ================================ B. CONTRAINTE CONTRE CAPACITE
print("\n" + "="*72)
print("B. CONTRAINTE CONTRE CAPACITE — le transfert suit-il la contrainte ?")
print("="*72)

def transfert(make):
    mg = make().fit(Xg_tr, y_tr); mb = make().fit(Xs_tr, y_tr)
    ds, ses = [], []
    for nom, (Ag_, Ab_, ye_, _) in COH.items():
        pg = mg.predict_proba(Ag_)[:, 1]; pb = mb.predict_proba(Ab_)[:, 1]
        d, lo, hi, _ = paired_boot(ye_, pg, pb, n=800)
        ds.append(d); ses.append((hi-lo)/3.92)
    pool, lo, hi, I2, pv = meta(np.array(ds), np.array(ses))
    return pool, lo, hi, pv, int(sum(np.array(ds) > 0)), np.mean([
        roc_auc_score(ye_, mg.predict_proba(Ag_)[:, 1]) for _, (Ag_, _, ye_, _) in COH.items()])

print("\nRegression logistique — force de regularisation (C petit = tres contraint)")
res = []
for C in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]:
    f = lambda C=C: Pipeline([("s", StandardScaler()), ("m", LogisticRegression(
        C=C, class_weight="balanced", max_iter=5000, random_state=SEED))])
    pool, lo, hi, pv, pos, aucg = transfert(f)
    res.append(dict(famille="LogReg", parametre=f"C={C}", contrainte=1/C, delta=pool,
                    lo=lo, hi=hi, p=pv, cohortes_pos=pos, auc_guided_moy=aucg))
    print(f"  C={C:<6} dAUC poole = {pool:+.3f} [{lo:+.3f},{hi:+.3f}] p={pv:.4f}  "
          f"guide devant {pos}/6")

print("\nMLP — capacite du reseau (couche cachee)")
for h in [(2,), (4,), (8,), (16,), (32,), (64,), (128,)]:
    f = lambda h=h: Pipeline([("s", StandardScaler()), ("m", MLPClassifier(
        hidden_layer_sizes=h, alpha=1.0, max_iter=2000, random_state=SEED))])
    pool, lo, hi, pv, pos, aucg = transfert(f)
    res.append(dict(famille="MLP", parametre=f"h={h[0]}", contrainte=1/h[0], delta=pool,
                    lo=lo, hi=hi, p=pv, cohortes_pos=pos, auc_guided_moy=aucg))
    print(f"  h={h[0]:<5} dAUC poole = {pool:+.3f} [{lo:+.3f},{hi:+.3f}] p={pv:.4f}  "
          f"guide devant {pos}/6")

pd.DataFrame(res).to_csv(OUT + "contrainte_capacite.csv", index=False)
print("\nEcrit : v6/riaz_stratifie.csv, v6/contrainte_capacite.csv")
