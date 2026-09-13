# -*- coding: utf-8 -*-
"""
AUDIT 2 — les gains viennent-ils de la CONNAISSANCE, ou d'autre chose ?

  C1. Random-51 : un panel de 51 genes tires au hasard bat-il l'aveugle supervise ?
  C2. Prior aleatoire : la regularisation vers un prior PERMUTE fait-elle aussi bien ?
  C3. Masque aleatoire : un masque de meme densite mais sans sens biologique ?
  C4. Decomposition : le gain vient-il du guide qui monte ou de l'aveugle qui s'effondre ?
"""
import os, gc, gzip, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score
from sklearn.base import clone

SEED, K, D, OUT = 42, 51, "./data_v5/", "./v6/"
np.random.seed(SEED); torch.manual_seed(SEED)
exec(open("_signet_block.py").read().split("class TorchClf")[0])   # SIGNATURES, SIG_SIGNS, SN, SigNet, DenseN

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

tr_i, ho_i = train_test_split(np.arange(len(y_all)), test_size=60, stratify=y_all, random_state=SEED)
train_ids = [ids[i] for i in tr_i]; y_tr = y_all[tr_i]
USABLE = FULL.loc[train_ids].std().loc[lambda s: s > 1e-8].index.tolist()
GENES_SUP = list(pd.Index(USABLE)[SelectKBest(f_classif, k=K).fit(FULL.loc[train_ids, USABLE], y_tr).get_support()])
GEN = list(Xg.columns)
NEEDED = set(GEN) | set(GENES_SUP)

def paired_boot(yv, pa, pb, n=800, seed=SEED):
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
    return p, p-1.96*s, p+1.96*s, I2, 2*stats.norm.sf(abs(p/s)), tau2

def align(E, cols):
    A = pd.DataFrame(0., index=E.index, columns=list(cols))
    sh = [x for x in cols if x in E.columns]; A[sh] = E[sh]; return A

def log2_cpm_T(E): return np.log2(E.div(E.sum(axis=1).replace(0, np.nan), axis=0)*1e6+1)

def charger(nom):
    if nom in ("Kim", "Liu"):
        suf = "_RNA" if nom == "Kim" else None
        E = pd.read_csv(D+f"{nom}_counts.txt", sep="\t", index_col=0); E.columns = [x.strip() for x in E.columns]
        Cl = pd.read_csv(D+f"{nom}_clinic.txt", sep="\t"); Cl.columns = [x.strip() for x in Cl.columns]
        Cl["Pt"] = Cl["Pt"].astype(str).str.strip(); Cl = Cl.set_index("Pt")
        if suf: E = E.rename(columns={x: (x[:-len(suf)] if x.endswith(suf) else x) for x in E.columns})
        E = E.loc[:, ~E.columns.duplicated()]; E = E.groupby(level=0).mean()
        cc = [x for x in E.columns if x in Cl.index]; E = E[cc]
        yy = pd.to_numeric(Cl.loc[cc, "Response"], errors="coerce"); k = yy.notna()
        return log2_cpm_T(E.loc[:, k.values].T.astype(float)), yy[k].astype(int).to_numpy()
    if nom == "Gide":
        E = pd.read_csv(D+"gide_expression_logtpm_centered.csv", index_col=0).T
        Cl = pd.read_csv(D+"gide_clinical.csv"); Cl.index = Cl.iloc[:, 0].astype(str)
        E.index = E.index.astype(str); cc = [x for x in E.index if x in Cl.index]
        yy = pd.to_numeric(Cl.loc[cc, "responder"], errors="coerce"); k = yy.notna()
        return E.loc[cc][k.values], yy[k].astype(int).to_numpy()
    if nom == "Riaz":
        E = pd.read_csv(D+"riaz_counts.csv", index_col=0).T
        Cl = pd.read_csv(D+"riaz_clinical.csv"); Cl.index = Cl["Sample"].astype(str).str.replace("_pre", "", regex=False)
        E.index = E.index.astype(str); cc = [x for x in E.index if x in Cl.index]; E = E.loc[cc].astype(float)
        yy = pd.to_numeric(Cl.loc[cc, "responder"], errors="coerce"); k = yy.notna()
        return log2_cpm_T(E[k.values]), yy[k].astype(int).to_numpy()
    if nom == "Rose":
        tpm = pd.read_csv(D+"GSE176307_salmon_tpm_gene_matrix_tsv.gz", sep="\t", index_col=0)
        itrp = pd.read_csv(D+"ITRP_clinical.csv"); rose = itrp[itrp.cohort == "Rose"].set_index("Sample_id")
        cc = [x for x in tpm.columns if x in rose.index]
        E = np.log2(tpm[cc].T.astype(float)+1); E = E.loc[:, ~E.columns.duplicated()]
        return E, (rose.loc[cc, "response_label"] == "R").astype(int).to_numpy()
    if nom == "IMmotion150":
        rows = []; p = D+"data_mrna_seq_tpm.txt"
        op = (lambda: gzip.open(p+".gz", "rt")) if os.path.exists(p+".gz") else (lambda: open(p))
        with op() as f:
            hdr = f.readline().rstrip("\n").split("\t")
            for line in f:
                if line.split("\t", 1)[0] in NEEDED_ALL: rows.append(line.rstrip("\n").split("\t"))
        E = pd.DataFrame(rows, columns=hdr).set_index("Hugo_Symbol").apply(pd.to_numeric, errors="coerce")
        E = E[~E.index.duplicated()]; E = np.log2(E.T.astype(float)+1)
        ick = pd.read_csv(D+"rcc_iatlas_immotion150_2018_clinical_data.tsv", sep="\t")
        ick = ick[(ick["ICI Drug"] == "Atezolizumab") & ick["Responder"].notna()].set_index("Sample ID")
        cc = [x for x in E.index if x in ick.index]
        return E.loc[cc], ick.loc[cc, "Responder"].astype(bool).astype(int).to_numpy()

# panels aleatoires tires AVANT de charger les cohortes (pour le filtre IMmotion)
rng = np.random.default_rng(SEED)
RAND51 = [list(rng.choice(USABLE, K, replace=False)) for _ in range(5)]
NEEDED_ALL = set(GEN) | set(GENES_SUP) | set(g for p in RAND51 for g in p)

COH = {}
for nom in ["Kim", "Liu", "Gide", "Riaz", "Rose", "IMmotion150"]:
    E, ye = charger(nom); E = E.loc[:, [c for c in E.columns if c in NEEDED_ALL]]
    COH[nom] = (E, ye); del E; gc.collect()
print("cohortes chargées\n")

LR = lambda: Pipeline([("s", StandardScaler()), ("m", LogisticRegression(
    C=.03, class_weight="balanced", max_iter=5000, random_state=SEED))])

def transfert_panels(cols_a, cols_b, make=LR):
    ma = make().fit(FULL.loc[train_ids, cols_a], y_tr)
    mb = make().fit(FULL.loc[train_ids, cols_b], y_tr)
    ds, ses, aa, ab = [], [], [], []
    for nom, (E, ye) in COH.items():
        pa = ma.predict_proba(align(E, cols_a))[:, 1]; pb = mb.predict_proba(align(E, cols_b))[:, 1]
        d, lo, hi, _ = paired_boot(ye, pa, pb)
        ds.append(d); ses.append((hi-lo)/3.92)
        aa.append(roc_auc_score(ye, pa)); ab.append(roc_auc_score(ye, pb))
    p, lo, hi, I2, pv, _ = meta(np.array(ds), np.array(ses))
    return p, lo, hi, pv, int(sum(np.array(ds) > 0)), np.mean(aa), np.mean(ab)

res = []
print("="*78)
print("C1. RANDOM-51 — un panel aleatoire bat-il l'aveugle supervise ?")
print("="*78)
GUI = [g for g in GEN if g in FULL.columns]
p, lo, hi, pv, pos, ag, ab = transfert_panels(GUI, GENES_SUP)
print(f"  Guide vs aveugle      dAUC = {p:+.3f} [{lo:+.3f},{hi:+.3f}] p={pv:.4f}  "
      f"AUC ext : guide {ag:.3f} | aveugle {ab:.3f}  ({pos}/6)")
res.append(dict(controle="Guide vs aveugle", delta=p, lo=lo, hi=hi, p=pv, pos=pos,
                auc_a=ag, auc_b=ab))
rnd = []
for i, R51 in enumerate(RAND51):
    R51 = [g for g in R51 if g in FULL.columns]
    p2, lo2, hi2, pv2, pos2, ag2, ab2 = transfert_panels(R51, GENES_SUP)
    rnd.append(p2)
    print(f"  Random-51 #{i+1} vs aveugle  dAUC = {p2:+.3f} [{lo2:+.3f},{hi2:+.3f}] p={pv2:.4f}  "
          f"AUC ext : aleatoire {ag2:.3f}  ({pos2}/6)")
    res.append(dict(controle=f"Random-51 #{i+1} vs aveugle", delta=p2, lo=lo2, hi=hi2,
                    p=pv2, pos=pos2, auc_a=ag2, auc_b=ab2))
print(f"\n  -> Random-51 moyen : {np.mean(rnd):+.3f} (ecart-type {np.std(rnd):.3f})")
print(f"     Guide : {p:+.3f}. Le guide depasse-t-il l'aleatoire ? "
      f"{'OUI' if p > np.mean(rnd)+2*np.std(rnd) else 'PAS NETTEMENT'}")

print("\n" + "="*78)
print("C2 / C3. PRIOR ET MASQUE ALEATOIRES — connaissance ou simple contrainte ?")
print("="*78)
MASK = np.zeros((len(GEN), len(SN)), dtype=np.float32)
for j, s in enumerate(SN):
    for g in SIGNATURES[s]:
        if g in GEN: MASK[GEN.index(g), j] = 1.
SIGNS = np.array([SIG_SIGNS[s] for s in SN], dtype=np.float32)
W_PRIOR = (MASK @ SIGNS).astype(np.float32); W_PRIOR /= (np.abs(W_PRIOR).max()+1e-9)

class Reg:
    def __init__(s, w0, lam=1., seed=SEED): s.w0, s.lam, s.seed = w0, lam, seed
    def fit(s, X, yy):
        torch.manual_seed(s.seed)
        s.sc_ = StandardScaler().fit(X.to_numpy(dtype=float))
        Z = torch.tensor(s.sc_.transform(X.to_numpy(dtype=float)), dtype=torch.float32)
        yt = torch.tensor(np.asarray(yy, float), dtype=torch.float32)
        pw = torch.tensor([(yt == 0).sum()/max(float((yt == 1).sum()), 1.)])
        lf = nn.BCEWithLogitsLoss(pos_weight=pw)
        s.m_ = nn.Linear(Z.shape[1], 1); w0t = torch.tensor(s.w0)
        opt = torch.optim.Adam(s.m_.parameters(), lr=.02, weight_decay=1e-2)
        for _ in range(400):
            opt.zero_grad()
            loss = lf(s.m_(Z).squeeze(1), yt) + s.lam*((s.m_.weight.view(-1)-w0t)**2).sum()
            loss.backward(); opt.step()
        return s
    def predict_proba(s, X):
        Z = torch.tensor(s.sc_.transform(X.to_numpy(dtype=float)), dtype=torch.float32)
        with torch.no_grad(): p = torch.sigmoid(s.m_(Z).squeeze(1)).numpy()
        return np.column_stack([1-p, p])

class Arch:
    def __init__(s, mask, signs, seed=SEED): s.mask, s.signs, s.seed = mask, signs, seed
    def fit(s, X, yy):
        torch.manual_seed(s.seed)
        s.sc_ = StandardScaler().fit(X.to_numpy(dtype=float))
        Z = torch.tensor(s.sc_.transform(X.to_numpy(dtype=float)), dtype=torch.float32)
        yt = torch.tensor(np.asarray(yy, float), dtype=torch.float32)
        pw = torch.tensor([(yt == 0).sum()/max(float((yt == 1).sum()), 1.)])
        lf = nn.BCEWithLogitsLoss(pos_weight=pw)
        s.m_ = SigNet(s.mask, s.signs)
        opt = torch.optim.Adam(s.m_.parameters(), lr=.02, weight_decay=1e-2)
        for _ in range(400):
            opt.zero_grad(); lf(s.m_(Z), yt).backward(); opt.step()
        return s
    def predict_proba(s, X):
        Z = torch.tensor(s.sc_.transform(X.to_numpy(dtype=float)), dtype=torch.float32)
        with torch.no_grad(): p = torch.sigmoid(s.m_(Z)).numpy()
        return np.column_stack([1-p, p])

def transfert_obj(make_a, cols_a, make_b, cols_b):
    ma = make_a().fit(FULL.loc[train_ids, cols_a], y_tr)
    mb = make_b().fit(FULL.loc[train_ids, cols_b], y_tr)
    ds, ses, aa = [], [], []
    for nom, (E, ye) in COH.items():
        pa = ma.predict_proba(align(E, cols_a))[:, 1]; pb = mb.predict_proba(align(E, cols_b))[:, 1]
        d, lo, hi, _ = paired_boot(ye, pa, pb); ds.append(d); ses.append((hi-lo)/3.92)
        aa.append(roc_auc_score(ye, pa))
    p, lo, hi, I2, pv, _ = meta(np.array(ds), np.array(ses))
    return p, lo, hi, pv, int(sum(np.array(ds) > 0)), np.mean(aa)

BASE = lambda: Reg(np.zeros(len(GUI), dtype=np.float32), lam=0.)   # aveugle sans prior
GUIidx = [GEN.index(g) for g in GUI]
Wg = W_PRIOR[GUIidx]; Mg = MASK[GUIidx]

print("\n  Regularisation vers un prior (lambda=1)")
p, lo, hi, pv, pos, ag = transfert_obj(lambda: Reg(Wg, 1.), GUI, BASE, GENES_SUP)
print(f"    prior VRAI      dAUC = {p:+.3f} [{lo:+.3f},{hi:+.3f}] p={pv:.4f}  AUC ext {ag:.3f}  ({pos}/6)")
res.append(dict(controle="Prior vrai (lam=1)", delta=p, lo=lo, hi=hi, p=pv, pos=pos, auc_a=ag, auc_b=np.nan))
perm = []
for i in range(5):
    wp = Wg.copy(); rng.shuffle(wp)
    p2, lo2, hi2, pv2, pos2, ag2 = transfert_obj(lambda wp=wp: Reg(wp, 1.), GUI, BASE, GENES_SUP)
    perm.append(p2)
    print(f"    prior permute #{i+1} dAUC = {p2:+.3f} [{lo2:+.3f},{hi2:+.3f}] p={pv2:.4f}  AUC ext {ag2:.3f}")
    res.append(dict(controle=f"Prior permute #{i+1}", delta=p2, lo=lo2, hi=hi2, p=pv2, pos=pos2, auc_a=ag2, auc_b=np.nan))
p0, lo0, hi0, pv0, pos0, ag0 = transfert_obj(lambda: Reg(np.zeros(len(GUI), dtype=np.float32), 1.), GUI, BASE, GENES_SUP)
print(f"    prior NUL (retrecissement seul) dAUC = {p0:+.3f}  AUC ext {ag0:.3f}")
res.append(dict(controle="Prior nul (shrinkage seul)", delta=p0, lo=lo0, hi=hi0, p=pv0, pos=pos0, auc_a=ag0, auc_b=np.nan))

print("\n  Architecture masquee")
p, lo, hi, pv, pos, ag = transfert_obj(lambda: Arch(Mg, SIGNS), GUI, BASE, GENES_SUP)
print(f"    masque VRAI      dAUC = {p:+.3f} [{lo:+.3f},{hi:+.3f}] p={pv:.4f}  AUC ext {ag:.3f}  ({pos}/6)")
res.append(dict(controle="Masque vrai", delta=p, lo=lo, hi=hi, p=pv, pos=pos, auc_a=ag, auc_b=np.nan))
rmask = []
for i in range(5):
    Mr = np.zeros_like(Mg); flat = Mr.reshape(-1)
    flat[rng.choice(Mr.size, int(Mg.sum()), replace=False)] = 1.
    p2, lo2, hi2, pv2, pos2, ag2 = transfert_obj(lambda Mr=Mr: Arch(Mr, SIGNS), GUI, BASE, GENES_SUP)
    rmask.append(p2)
    print(f"    masque aleatoire #{i+1} dAUC = {p2:+.3f} [{lo2:+.3f},{hi2:+.3f}] p={pv2:.4f}  AUC ext {ag2:.3f}")
    res.append(dict(controle=f"Masque aleatoire #{i+1}", delta=p2, lo=lo2, hi=hi2, p=pv2, pos=pos2, auc_a=ag2, auc_b=np.nan))

pd.DataFrame(res).to_csv(OUT+"AUDIT_controles_negatifs.csv", index=False)

print("\n" + "="*78)
print("C4. DECOMPOSITION — le gain vient d'ou ?")
print("="*78)
rows = []
for C in [0.001, 0.01, 0.1, 1.0, 10.0]:
    mk = lambda C=C: Pipeline([("s", StandardScaler()), ("m", LogisticRegression(
        C=C, class_weight="balanced", max_iter=5000, random_state=SEED))])
    ma = mk().fit(FULL.loc[train_ids, GUI], y_tr); mb = mk().fit(FULL.loc[train_ids, GENES_SUP], y_tr)
    ag = np.mean([roc_auc_score(ye, ma.predict_proba(align(E, GUI))[:, 1]) for E, ye in COH.values()])
    ab = np.mean([roc_auc_score(ye, mb.predict_proba(align(E, GENES_SUP))[:, 1]) for E, ye in COH.values()])
    rows.append(dict(C=C, auc_guide=ag, auc_aveugle=ab, ecart=ag-ab))
    print(f"  C={C:<7} AUC externe : guide {ag:.3f} | aveugle {ab:.3f} | ecart {ag-ab:+.3f}")
pd.DataFrame(rows).to_csv(OUT+"AUDIT_decomposition.csv", index=False)
print("\nEcrit : v6/AUDIT_controles_negatifs.csv, v6/AUDIT_decomposition.csv")
