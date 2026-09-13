# -*- coding: utf-8 -*-
"""
LE BIOMARQUEUR CLINIQUE TRANSFERE-T-IL ?
Le TMB bat le panel guide sur IMvigor210 (0,728 contre 0,701). Mais tient-il
hors de sa cohorte d'origine ? Quatre cohortes externes ont un TMB exploitable.
On y compare, sur les MEMES patients : TMB seul, panel guide, panel aveugle.
"""
import os, gc, gzip, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score

SEED, K, D, OUT = 42, 51, "./data_v5/", "./v6/"
np.random.seed(SEED)

# ---------------- entrainement ----------------
Xgf = pd.read_csv(D+"features_guided_panel.csv", index_col=0)
clin = pd.read_csv(D+"imvigor210_clinical.csv").set_index("sample_id")
ya = clin.loc[Xgf.index, "responder"]; m = ya.notna(); Xgf = Xgf[m.values]
y_all = pd.to_numeric(ya[m]).astype(int).to_numpy(); ids = list(Xgf.index)
cnt = pd.read_csv(D+"imvigor210_counts.csv", index_col=0); gen = pd.read_csv(D+"imvigor210_genes.csv")
e = cnt.apply(pd.to_numeric, errors="coerce").fillna(0); e.index = gen["symbol"].astype(str).values
e = e.groupby(level=0).mean(); del cnt, gen; gc.collect()
FULL = np.log2((e/e.sum(axis=0).replace(0, np.nan))*1e6+1).T.astype(np.float32)
del e; gc.collect(); FULL = FULL.loc[[i for i in ids if i in FULL.index]]
tr_i, _ = train_test_split(np.arange(len(y_all)), test_size=60, stratify=y_all, random_state=SEED)
train_ids = [ids[i] for i in tr_i]; y_tr = y_all[tr_i]
U = FULL.loc[train_ids].std().loc[lambda s: s > 1e-8].index.tolist()
GS = list(pd.Index(U)[SelectKBest(f_classif, k=K).fit(FULL.loc[train_ids, U], y_tr).get_support()])
GG = [g for g in Xgf.columns if g in FULL.columns and FULL[g].std() > 1e-8]
NEEDED = set(GG) | set(GS)
XG_TR, XB_TR = FULL.loc[train_ids, GG].copy(), FULL.loc[train_ids, GS].copy()

# TMB d'entrainement
tmb_tr = np.log1p(clin.loc[train_ids, "FMOne.mutation.burden.per.MB"])
tmb_tr = tmb_tr.fillna(tmb_tr.median())
del FULL; gc.collect()

LR = lambda C=.01: Pipeline([("s", StandardScaler()), ("m", LogisticRegression(
    C=C, class_weight="balanced", max_iter=4000, random_state=SEED))])
mg = LR().fit(XG_TR, y_tr)
mb = LR().fit(XB_TR, y_tr)
mt = LR(C=1.).fit(tmb_tr.values.reshape(-1, 1), y_tr)
print(f"modeles entraines sur {len(train_ids)} patients")

# ---------------- cohortes avec TMB ----------------
def align(E, cols):
    A = pd.DataFrame(0., index=E.index, columns=list(cols))
    sh = [x for x in cols if x in E.columns]; A[sh] = E[sh]; return A
def l2c(E): return np.log2(E.div(E.sum(axis=1).replace(0, np.nan), axis=0)*1e6+1)

itrp = pd.read_csv(D+"ITRP_clinical.csv")

def charger(nom):
    """renvoie (expression, y, tmb) — tmb aligne sur les memes patients"""
    if nom == "Rose":
        tpm = pd.read_csv(D+"GSE176307_salmon_tpm_gene_matrix_tsv.gz", sep="\t", index_col=0)
        sub = itrp[itrp.cohort == "Rose"].set_index("Sample_id")
        cc = [x for x in tpm.columns if x in sub.index]
        E = np.log2(tpm[cc].T.astype(float)+1); E = E.loc[:, ~E.columns.duplicated()]
        del tpm; gc.collect()
        yy = (sub.loc[cc, "response_label"] == "R").astype(int).to_numpy()
        return E, yy, sub.loc[cc, "TMB"].astype(float).to_numpy()
    if nom == "Liu":
        E = pd.read_csv(D+"Liu_counts.txt", sep="\t", index_col=0)
        E.columns = [x.strip() for x in E.columns]
        Cl = pd.read_csv(D+"Liu_clinic.txt", sep="\t"); Cl.columns = [x.strip() for x in Cl.columns]
        Cl["Pt"] = Cl["Pt"].astype(str).str.strip(); Cl = Cl.set_index("Pt")
        E = E.loc[:, ~E.columns.duplicated()].groupby(level=0).mean()
        cc = [x for x in E.columns if x in Cl.index]; E = E[cc]
        yy = pd.to_numeric(Cl.loc[cc, "Response"], errors="coerce"); k = yy.notna()
        Ee = l2c(E.loc[:, k.values].T.astype(float)); yy = yy[k].astype(int)
        sub = itrp[itrp.cohort == "Liu"].set_index("Sample_id")
        tm = pd.Series({p: (sub.loc[p, "TMB"] if p in sub.index else np.nan) for p in Ee.index})
        return Ee, yy.to_numpy(), tm.astype(float).to_numpy()
    if nom == "Riaz":
        E = pd.read_csv(D+"riaz_counts.csv", index_col=0).T; Cl = pd.read_csv(D+"riaz_clinical.csv")
        Cl.index = Cl["Sample"].astype(str).str.replace("_pre", "", regex=False)
        E.index = E.index.astype(str); cc = [x for x in E.index if x in Cl.index]; E = E.loc[cc].astype(float)
        yy = pd.to_numeric(Cl.loc[cc, "responder"], errors="coerce"); k = yy.notna()
        Ee = l2c(E[k.values]); yy = yy[k].astype(int)
        sub = itrp[itrp.cohort == "Riaz"].set_index("Sample_id")
        tm = pd.Series({p: (sub.loc[p, "TMB"] if p in sub.index else np.nan) for p in Ee.index})
        return Ee, yy.to_numpy(), tm.astype(float).to_numpy()
    if nom == "IMmotion150":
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
        return (E.loc[cc], ick.loc[cc, "Responder"].astype(bool).astype(int).to_numpy(),
                ick.loc[cc, "TMB (nonsynonymous)"].astype(float).to_numpy())

def boot_auc(yv, pr, n=2000, seed=SEED):
    rs = np.random.RandomState(seed); yv = np.asarray(yv); a = []
    for _ in range(n):
        i = rs.randint(0, len(yv), len(yv))
        if len(np.unique(yv[i])) < 2: continue
        a.append(roc_auc_score(yv[i], pr[i]))
    a = np.array(a); return roc_auc_score(yv, pr), np.percentile(a, 2.5), np.percentile(a, 97.5)

def pboot(yv, pa, pb, n=2000, seed=SEED):
    rs = np.random.RandomState(seed); yv = np.asarray(yv)
    obs = roc_auc_score(yv, pa)-roc_auc_score(yv, pb); ds = []
    for _ in range(n):
        i = rs.randint(0, len(yv), len(yv))
        if len(np.unique(yv[i])) < 2: continue
        ds.append(roc_auc_score(yv[i], pa[i])-roc_auc_score(yv[i], pb[i]))
    ds = np.array(ds); lo, hi = np.percentile(ds, [2.5, 97.5])
    return obs, lo, hi, max(2*min((ds <= 0).mean(), (ds >= 0).mean()), 1/n)

print("\n" + "="*84)
print("LE TMB TRANSFERE-T-IL ? — comparaison sur les memes patients")
print("="*84)
rows = []
for nom in ["Rose", "Liu", "Riaz", "IMmotion150"]:
    E, ye, tm = charger(nom)
    k = ~np.isnan(tm)
    if k.sum() < 25 or len(np.unique(ye[k])) < 2:
        print(f"  {nom}: trop peu de TMB exploitables"); continue
    E2, y2, t2 = E[k], ye[k], tm[k]
    pg = mg.predict_proba(align(E2, GG))[:, 1]
    pb = mb.predict_proba(align(E2, GS))[:, 1]
    pt = mt.predict_proba(np.log1p(t2).reshape(-1, 1))[:, 1]
    ag, agl, agh = boot_auc(y2, pg); ab, abl, abh = boot_auc(y2, pb); at, atl, ath = boot_auc(y2, pt)
    d, lo, hi, pv = pboot(y2, pg, pt)          # guide contre TMB
    rows.append(dict(cohorte=nom, n=int(k.sum()), repondeurs=int(y2.sum()),
                     auc_guide=ag, guide_lo=agl, guide_hi=agh,
                     auc_aveugle=ab, auc_tmb=at, tmb_lo=atl, tmb_hi=ath,
                     delta_guide_tmb=d, lo=lo, hi=hi, p=pv))
    print(f"  {nom:14s} n={int(k.sum()):3d}  TMB {at:.3f} [{atl:.3f},{ath:.3f}]  |  "
          f"guide {ag:.3f} [{agl:.3f},{agh:.3f}]  |  aveugle {ab:.3f}")
    print(f"  {'':14s} guide − TMB = {d:+.3f} [{lo:+.3f},{hi:+.3f}]  p={pv:.4f}")
    del E, E2; gc.collect()

T = pd.DataFrame(rows); T.to_csv(OUT+"AUDIT_tmb_transfert.csv", index=False)

def meta(d, se):
    w = 1/se**2; fe = (w*d).sum()/w.sum(); Q = (w*(d-fe)**2).sum(); k = len(d)
    den = w.sum()-(w**2).sum()/w.sum(); tau2 = max(0., (Q-(k-1))/den) if den > 0 else 0.
    w2 = 1/(se**2+tau2); p = (w2*d).sum()/w2.sum(); s = np.sqrt(1/w2.sum())
    I2 = max(0., 100*(Q-(k-1))/Q) if Q > 0 else 0.
    return p, p-1.96*s, p+1.96*s, I2, 2*stats.norm.sf(abs(p/s))

if len(T) >= 3:
    se = (T.hi-T.lo)/3.92
    p_, lo, hi, I2, pv = meta(T.delta_guide_tmb.values, se.values)
    print(f"\n  Poole sur {len(T)} cohortes : guide − TMB = {p_:+.3f} [{lo:+.3f} ; {hi:+.3f}]  "
          f"I2={I2:.0f}%  p={pv:.4f}")
    print(f"\n  AUC moyenne du TMB en externe   : {T.auc_tmb.mean():.3f}  (0,711 sur IMvigor210)")
    print(f"  AUC moyenne du panel guide      : {T.auc_guide.mean():.3f}")
    print(f"  AUC moyenne du panel aveugle    : {T.auc_aveugle.mean():.3f}")
    pd.DataFrame([dict(k=len(T), delta=p_, lo=lo, hi=hi, I2=I2, p=pv,
                       auc_tmb=T.auc_tmb.mean(), auc_guide=T.auc_guide.mean(),
                       auc_aveugle=T.auc_aveugle.mean())]).to_csv(OUT+"AUDIT_tmb_meta.csv", index=False)
print("\nEcrit : v6/AUDIT_tmb_transfert.csv, v6/AUDIT_tmb_meta.csv")
