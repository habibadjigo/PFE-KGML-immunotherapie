# -*- coding: utf-8 -*-
"""SignatureNet : held-out et transfert externe, donnees corrigees."""
import os, gc, gzip, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score

SEED, K, D, OUT = 42, 51, "./data_v5/", "./v6/"
np.random.seed(SEED); torch.manual_seed(SEED)
exec(open("_signet_block.py").read())

# ------------------------------------------------ donnees
Xg_all = pd.read_csv(D + "features_guided_panel.csv", index_col=0)
clin = pd.read_csv(D + "imvigor210_clinical.csv").set_index("sample_id")
ya = clin.loc[Xg_all.index, "responder"]; msk = ya.notna()
Xg_all = Xg_all[msk.values]
Xg_all = Xg_all.loc[:, (Xg_all.std() > 1e-8) & Xg_all.notna().all()]
y_all = pd.to_numeric(ya[msk]).astype(int).to_numpy(); ids = list(Xg_all.index)

cnt = pd.read_csv(D + "imvigor210_counts.csv", index_col=0)
gen = pd.read_csv(D + "imvigor210_genes.csv")
expr = cnt.apply(pd.to_numeric, errors="coerce").fillna(0)
expr.index = gen["symbol"].astype(str).values
expr = expr.groupby(level=0).mean(); del cnt, gen; gc.collect()
FULL = np.log2((expr / expr.sum(axis=0).replace(0, np.nan)) * 1e6 + 1).T.astype(np.float32)
del expr; gc.collect()
FULL = FULL.loc[[i for i in ids if i in FULL.index]]

tr_i, ho_i = train_test_split(np.arange(len(y_all)), test_size=60,
                              stratify=y_all, random_state=SEED)
train_ids = [ids[i] for i in tr_i]; heldout_ids = [ids[i] for i in ho_i]
y_tr, y_ho = y_all[tr_i], y_all[ho_i]
USABLE = FULL.loc[train_ids].std().loc[lambda s: s > 1e-8].index.tolist()
sel = SelectKBest(f_classif, k=K).fit(FULL.loc[train_ids, USABLE], y_tr)
GENES_SUP = list(pd.Index(USABLE)[sel.get_support()])
NEEDED = set(Xg_all.columns) | set(GENES_SUP)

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

# ------------------------------------------------ modeles
mg = TorchClf(seed=SEED).fit(Xg_all.loc[train_ids], y_tr)          # masque actif
mb = TorchClf(seed=SEED).fit(FULL.loc[train_ids, GENES_SUP], y_tr)  # reseau dense equivalent
print("guide  — masque actif :", mg.masked_)
print("aveugle — masque actif :", mb.masked_, "(reseau dense de meme taille sinon)")

pg = mg.predict_proba(Xg_all.loc[heldout_ids])[:, 1]
pb = mb.predict_proba(FULL.loc[heldout_ids, GENES_SUP])[:, 1]
d, lo, hi, pv = paired_boot(y_ho, pg, pb)
print(f"\nHELD-OUT  guide {roc_auc_score(y_ho, pg):.3f} | aveugle {roc_auc_score(y_ho, pb):.3f} "
      f"| dAUC {d:+.3f} [{lo:+.3f},{hi:+.3f}] p={pv:.4f}")
ho_row = dict(model="SignatureNet", auc_guided=roc_auc_score(y_ho, pg),
              auc_blind=roc_auc_score(y_ho, pb), delta=d, lo=lo, hi=hi, p=pv)

# ------------------------------------------------ cohortes externes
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
        return E.loc[cc], ick.loc[cc, "Responder"].astype(bool).astype(int).to_numpy()

CANC = {"Kim": "gastrique", "Liu": "melanome", "Gide": "melanome",
        "Riaz": "melanome", "Rose": "vessie", "IMmotion150": "rein"}
rows = []
print()
for nom in ["Kim", "Liu", "Gide", "Riaz", "Rose", "IMmotion150"]:
    E, ye = charger(nom)
    E = E.loc[:, [c for c in E.columns if c in NEEDED]]
    pg = mg.predict_proba(align(E, Xg_all.columns))[:, 1]
    pb = mb.predict_proba(align(E, GENES_SUP))[:, 1]
    d, lo, hi, pv = paired_boot(ye, pg, pb)
    rows.append(dict(cohort=nom, cancer=CANC[nom], model="SignatureNet", n=len(ye),
                     cov_g=len(set(Xg_all.columns) & set(E.columns)),
                     cov_s=len(set(GENES_SUP) & set(E.columns)),
                     auc_guided=roc_auc_score(ye, pg), auc_blind=roc_auc_score(ye, pb),
                     delta=d, lo=lo, hi=hi, p=pv, se=(hi-lo)/3.92))
    print(f"  {nom:14s} n={len(ye):4d}  dAUC={d:+.3f} [{lo:+.3f},{hi:+.3f}]  p={pv:.3f}")
    del E; gc.collect()

T = pd.DataFrame(rows)
def meta(d, se):
    w = 1/se**2; fe = (w*d).sum()/w.sum(); Q = (w*(d-fe)**2).sum(); k = len(d)
    den = w.sum()-(w**2).sum()/w.sum()
    tau2 = max(0.0, (Q-(k-1))/den) if den > 0 else 0.0
    w2 = 1/(se**2+tau2); p = (w2*d).sum()/w2.sum(); s = np.sqrt(1/w2.sum())
    I2 = max(0.0, 100*(Q-(k-1))/Q) if Q > 0 else 0.0
    return p, p-1.96*s, p+1.96*s, I2, 2*stats.norm.sf(abs(p/s))
pool, lo, hi, I2, pv = meta(T.delta.values, T.se.values)
print(f"\nSignatureNet poole : dAUC = {pool:+.3f} [{lo:+.3f} ; {hi:+.3f}]  I2={I2:.0f}%  p={pv:.4f}"
      f"  | guide devant {int((T.delta>0).sum())}/6")

T.to_csv(OUT + "signaturenet_externe.csv", index=False)
pd.DataFrame([dict(model="SignatureNet", delta=pool, lo=lo, hi=hi, I2=I2, p=pv,
                   pos=int((T.delta > 0).sum()), k=6)]).to_csv(OUT + "signaturenet_meta.csv", index=False)
pd.DataFrame([ho_row]).to_csv(OUT + "signaturenet_heldout.csv", index=False)
print("\nEcrit dans v6/ : signaturenet_externe.csv, signaturenet_meta.csv, signaturenet_heldout.csv")
