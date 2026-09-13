# -*- coding: utf-8 -*-
"""
GRILLE KGML — les six points d'injection de connaissance, sur un dispositif unique.

  N0  aucun          panel aveugle (SelectKBest imbrique), modele lineaire nu
  N1  variables      panel guide (51 genes, 5 signatures)
  N2  perte          + penalite directionnelle sur les signes attendus
  N3  architecture   masque gene->signature (53 connexions sur 255)
  N4  regularisation + attraction des poids vers un prior explicite
  N5  hybride        score biologique explicite + ML sur le residu
  N6  initialisation poids initialises au prior, puis apprentissage libre

Meme base (modele lineaire en torch), memes donnees, meme protocole.
Seul le point d'injection change.
"""
import os, gc, gzip, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score

SEED, K, D, OUT = 42, 51, "./data_v5/", "./v6/"
np.random.seed(SEED); torch.manual_seed(SEED)

SIGNATURES = {
 "GEP": ["CCL5","CD27","CD274","CD276","CD8A","CMKLR1","CXCL9","CXCR6","HLA-DQA1","HLA-DRB1",
         "HLA-E","IDO1","LAG3","NKG7","PDCD1LG2","PSMB10","STAT1","TIGIT"],
 "TGFb": ["ACTA2","ACTG2","ADAM12","COL4A1","COL5A1","COL5A2","COL6A2","COL6A3","COL8A1","COMP",
          "FN1","GREM1","TAGLN","TGFB1","TGFBR2","VCAN","FBN1","SPARC","THBS2"],
 "CYT": ["GZMA","PRF1"],
 "CD8": ["CD8A","CD8B","GZMA","GZMB","GZMK","IFNG","EOMES","TBX21"],
 "Treg": ["FOXP3","IL2RA","CTLA4","IKZF2","TNFRSF18","TNFRSF4"]}
SIG_SIGNS = {"GEP": 1, "CD8": 1, "CYT": 1, "TGFb": -1, "Treg": 0}
SN = list(SIGNATURES)

# ============================================================ donnees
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

tr_i, ho_i = train_test_split(np.arange(len(y_all)), test_size=60, stratify=y_all, random_state=SEED)
train_ids = [ids[i] for i in tr_i]; heldout_ids = [ids[i] for i in ho_i]
y_tr, y_ho = y_all[tr_i], y_all[ho_i]
USABLE = FULL.loc[train_ids].std().loc[lambda s: s > 1e-8].index.tolist()
sel = SelectKBest(f_classif, k=K).fit(FULL.loc[train_ids, USABLE], y_tr)
GENES_SUP = list(pd.Index(USABLE)[sel.get_support()])
NEEDED = set(Xg.columns) | set(GENES_SUP)
GEN = list(Xg.columns)

Xg_tr, Xg_ho = Xg.loc[train_ids], Xg.loc[heldout_ids]
Xs_tr, Xs_ho = FULL.loc[train_ids, GENES_SUP], FULL.loc[heldout_ids, GENES_SUP]
FULL_TR = FULL.loc[train_ids]           # conserve pour la selection imbriquee
del FULL; gc.collect()
print(f"train {len(train_ids)} | held-out {len(heldout_ids)} | guide {len(GEN)} | aveugle {len(GENES_SUP)}")

# masque gene x signature et vecteur de prior
MASK = np.zeros((len(GEN), len(SN)), dtype=np.float32)
for j, s in enumerate(SN):
    for g in SIGNATURES[s]:
        if g in GEN: MASK[GEN.index(g), j] = 1.0
SIGNS = np.array([SIG_SIGNS[s] for s in SN], dtype=np.float32)
# prior sur les poids gene->reponse : somme des signes des signatures d'appartenance
W_PRIOR = (MASK @ SIGNS).astype(np.float32)
W_PRIOR = W_PRIOR / (np.abs(W_PRIOR).max() + 1e-9)
print(f"masque : {int(MASK.sum())} connexions sur {MASK.size} | "
      f"prior non nul sur {int((W_PRIOR != 0).sum())} genes")

# ============================================================ modeles
class LinModel(nn.Module):
    def __init__(s, ni, w0=None):
        super().__init__(); s.lin = nn.Linear(ni, 1)
        if w0 is not None:
            with torch.no_grad(): s.lin.weight.copy_(torch.tensor(w0).view(1, -1))
    def forward(s, x): return s.lin(x).squeeze(1)

class SigNet(nn.Module):
    def __init__(s, mask, signs):
        super().__init__()
        s.register_buffer("mask", torch.tensor(mask)); s.register_buffer("signs", torch.tensor(signs))
        s.gw = nn.Parameter(torch.randn(*mask.shape) * .05)
        s.ow = nn.Parameter(torch.zeros(mask.shape[1])); s.b = nn.Parameter(torch.zeros(1))
    def eff(s):
        sp = nn.functional.softplus(s.ow)
        return torch.where(s.signs > 0, sp, torch.where(s.signs < 0, -sp, s.ow))
    def forward(s, x): return (torch.tanh(x @ (s.gw * s.mask)) * s.eff()).sum(1) + s.b

def sig_scores(Z, mask):
    """score moyen par signature, a partir des donnees standardisees"""
    cnt_ = torch.tensor(mask).sum(0).clamp(min=1)
    return (Z @ torch.tensor(mask)) / cnt_

class KGML:
    """Un point d'injection = un mode. Meme optimiseur, meme budget, memes donnees."""
    def __init__(self, mode, seed=SEED, lam=1.0, epochs=400, lr=.02, wd=1e-2):
        self.mode, self.seed, self.lam = mode, seed, lam
        self.epochs, self.lr, self.wd = epochs, lr, wd

    def fit(self, X, yy):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        cols = list(X.columns); Xv = X.to_numpy(dtype=float)
        self.sc_ = StandardScaler().fit(Xv)
        Z = torch.tensor(self.sc_.transform(Xv), dtype=torch.float32)
        yt = torch.tensor(np.asarray(yy, dtype=float), dtype=torch.float32)
        pw = torch.tensor([(yt == 0).sum()/max(float((yt == 1).sum()), 1.)], dtype=torch.float32)
        lf = nn.BCEWithLogitsLoss(pos_weight=pw)

        guide = (cols == GEN)                      # le mode guide suppose le panel guide
        mask = MASK if guide else np.zeros((len(cols), len(SN)), dtype=np.float32)
        w0 = W_PRIOR if guide else np.zeros(len(cols), dtype=np.float32)

        if self.mode == "architecture" and guide:
            self.m_ = SigNet(mask, SIGNS)
        elif self.mode == "initialisation" and guide:
            self.m_ = LinModel(len(cols), w0 * .5)
        elif self.mode == "hybride" and guide:
            self.sig_ = sig_scores(Z, mask) * torch.tensor(SIGNS)   # score biologique signe
            self.m_ = LinModel(len(cols) + 1)
        else:
            self.m_ = LinModel(len(cols))

        opt = torch.optim.Adam(self.m_.parameters(), lr=self.lr, weight_decay=self.wd)
        w0t = torch.tensor(w0)
        for _ in range(self.epochs):
            opt.zero_grad()
            if self.mode == "hybride" and guide:
                out = self.m_(torch.cat([Z, self.sig_.sum(1, keepdim=True)], 1))
            else:
                out = self.m_(Z)
            loss = lf(out, yt)
            if self.mode == "perte" and guide:
                # penalite directionnelle : le score agrege de chaque signature
                # doit contribuer dans le sens attendu
                w = self.m_.lin.weight.view(-1)
                contrib = (torch.tensor(mask) * w.unsqueeze(1)).sum(0)
                viol = torch.relu(-torch.tensor(SIGNS) * contrib)
                loss = loss + self.lam * viol.sum()
            if self.mode == "regularisation" and guide:
                w = self.m_.lin.weight.view(-1)
                loss = loss + self.lam * ((w - w0t)**2).sum()
            loss.backward(); opt.step()
        self.m_.eval(); self.cols_ = cols; self.guide_ = guide
        return self

    def predict_proba(self, X):
        Z = torch.tensor(self.sc_.transform(X.to_numpy(dtype=float)), dtype=torch.float32)
        with torch.no_grad():
            if self.mode == "hybride" and self.guide_:
                s = (sig_scores(Z, MASK) * torch.tensor(SIGNS)).sum(1, keepdim=True)
                p = torch.sigmoid(self.m_(torch.cat([Z, s], 1))).numpy()
            else:
                p = torch.sigmoid(self.m_(Z)).numpy()
        return np.column_stack([1-p, p])

NIVEAUX = [
 ("N0 · aucun",          "aveugle",         "aucune connaissance"),
 ("N1 · variables",      "variables",       "panel guide (51 genes)"),
 ("N2 · perte",          "perte",           "+ penalite directionnelle"),
 ("N3 · architecture",   "architecture",    "+ masque gene->signature"),
 ("N4 · regularisation", "regularisation",  "+ attraction vers le prior"),
 ("N5 · hybride",        "hybride",         "+ score biologique explicite"),
 ("N6 · initialisation", "initialisation",  "poids initialises au prior"),
]

# ============================================================ evaluation
def paired_boot(yv, pa, pb, n=1500, seed=SEED):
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
    tau2 = max(0., (Q-(k-1))/den) if den > 0 else 0.
    w2 = 1/(se**2+tau2); p = (w2*d).sum()/w2.sum(); s = np.sqrt(1/w2.sum())
    I2 = max(0., 100*(Q-(k-1))/Q) if Q > 0 else 0.
    return p, p-1.96*s, p+1.96*s, I2, 2*stats.norm.sf(abs(p/s))

def align(E, cols):
    A = pd.DataFrame(0., index=E.index, columns=list(cols))
    sh = [x for x in cols if x in E.columns]; A[sh] = E[sh]
    return A

def log2_cpm_T(E):
    return np.log2(E.div(E.sum(axis=1).replace(0, np.nan), axis=0)*1e6+1)

def charger(nom):
    if nom in ("Kim", "Liu"):
        suf = "_RNA" if nom == "Kim" else None
        E = pd.read_csv(D+f"{nom}_counts.txt", sep="\t", index_col=0)
        E.columns = [x.strip() for x in E.columns]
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
        Cl = pd.read_csv(D+"riaz_clinical.csv")
        Cl.index = Cl["Sample"].astype(str).str.replace("_pre", "", regex=False)
        E.index = E.index.astype(str); cc = [x for x in E.index if x in Cl.index]
        E = E.loc[cc].astype(float)
        yy = pd.to_numeric(Cl.loc[cc, "responder"], errors="coerce"); k = yy.notna()
        return log2_cpm_T(E[k.values]), yy[k].astype(int).to_numpy()
    if nom == "Rose":
        tpm = pd.read_csv(D+"GSE176307_salmon_tpm_gene_matrix_tsv.gz", sep="\t", index_col=0)
        itrp = pd.read_csv(D+"ITRP_clinical.csv")
        rose = itrp[itrp.cohort == "Rose"].set_index("Sample_id")
        cc = [x for x in tpm.columns if x in rose.index]
        E = np.log2(tpm[cc].T.astype(float)+1); E = E.loc[:, ~E.columns.duplicated()]
        return E, (rose.loc[cc, "response_label"] == "R").astype(int).to_numpy()
    if nom == "IMmotion150":
        rows = []
        p = D+"data_mrna_seq_tpm.txt"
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

COH = {}
for nom in ["Kim", "Liu", "Gide", "Riaz", "Rose", "IMmotion150"]:
    E, ye = charger(nom)
    E = E.loc[:, [c for c in E.columns if c in NEEDED]]
    COH[nom] = (align(E, GEN), align(E, GENES_SUP), ye)
    del E; gc.collect()
print("cohortes chargées\n")

# ============================================================ boucle
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)
FOLDS = list(CV.split(np.zeros(len(y_tr)), y_tr))
ref_oof, ref_ho, ref_ext = None, None, None
lignes, ext_lignes = [], []

print("="*84)
print("GRILLE KGML — les six points d'injection")
print("="*84)
for label, mode, desc in NIVEAUX:
    Xtr = Xs_tr if mode == "aveugle" else Xg_tr
    Xho = Xs_ho if mode == "aveugle" else Xg_ho
    oof = np.zeros(len(y_tr))
    for tr, te in FOLDS:
        if mode == "aveugle":
            # selection AVEUGLE REFAITE dans chaque pli : pas de fuite
            idtr = [train_ids[i] for i in tr]; idte = [train_ids[i] for i in te]
            U = FULL_TR.loc[idtr].std().loc[lambda z: z > 1e-8].index
            s2 = SelectKBest(f_classif, k=K).fit(FULL_TR.loc[idtr, U], y_tr[tr])
            g = U[s2.get_support()]
            Xa, Xb = FULL_TR.loc[idtr, g], FULL_TR.loc[idte, g]
        else:
            Xa, Xb = Xtr.iloc[tr], Xtr.iloc[te]
        oof[te] = KGML(mode).fit(Xa, y_tr[tr]).predict_proba(Xb)[:, 1]
    mfull = KGML(mode).fit(Xtr, y_tr)
    pho = mfull.predict_proba(Xho)[:, 1]
    auc_i, auc_h = roc_auc_score(y_tr, oof), roc_auc_score(y_ho, pho)

    ds, ses, per = [], [], {}
    for nom, (Ag, Ab, ye) in COH.items():
        pp = mfull.predict_proba(Ab if mode == "aveugle" else Ag)[:, 1]
        per[nom] = roc_auc_score(ye, pp)
    if mode == "aveugle":
        ref_oof, ref_ho, ref_ext = oof, pho, {n: mfull.predict_proba(COH[n][1])[:, 1] for n in COH}
        d_i = d_h = 0.0; pool = lo = hi = 0.0; pv = 1.0; pos = 0; I2 = 0.0
    else:
        d_i, lo_i, hi_i, p_i = paired_boot(y_tr, oof, ref_oof)
        d_h, lo_h, hi_h, p_h = paired_boot(y_ho, pho, ref_ho)
        for nom, (Ag, Ab, ye) in COH.items():
            pg = mfull.predict_proba(Ag)[:, 1]
            d, lo_, hi_, pvc = paired_boot(ye, pg, ref_ext[nom], n=800)
            ds.append(d); ses.append((hi_-lo_)/3.92)
            ext_lignes.append(dict(niveau=label, cohorte=nom, delta=d, lo=lo_, hi=hi_, p=pvc))
        pool, lo, hi, I2, pv = meta(np.array(ds), np.array(ses))
        pos = int(sum(np.array(ds) > 0))

    lignes.append(dict(niveau=label, description=desc, auc_interne=auc_i, auc_heldout=auc_h,
                       auc_externe_moy=np.mean(list(per.values())),
                       delta_interne=d_i, delta_heldout=d_h,
                       transfert=pool, lo=lo, hi=hi, I2=I2, p=pv, cohortes_pos=pos,
                       **{f"auc_{n}": v for n, v in per.items()}))
    print(f"{label:22s} AUC interne {auc_i:.3f} | held-out {auc_h:.3f} | externe moy {np.mean(list(per.values())):.3f}"
          + (f" | transfert {pool:+.3f} [{lo:+.3f},{hi:+.3f}] p={pv:.4f} {pos}/6" if mode != "aveugle" else "  (référence)"))

G = pd.DataFrame(lignes); G.to_csv(OUT + "kgml_grille.csv", index=False)
pd.DataFrame(ext_lignes).to_csv(OUT + "kgml_grille_cohortes.csv", index=False)

def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    r = np.empty(n, int); r[o] = np.arange(1, n+1)
    q = p*n/r; qs = q[o][::-1]; qs = np.minimum.accumulate(qs); q[o[::-1]] = qs
    return np.minimum(q, 1.)
sub = G[G.niveau != "N0 · aucun"].copy(); sub["q_BH"] = bh(sub.p.values)
sub.to_csv(OUT + "kgml_grille_bh.csv", index=False)
print("\nAprès Benjamini-Hochberg sur les 6 niveaux :")
print(sub[["niveau", "transfert", "p", "q_BH", "cohortes_pos"]].round(4).to_string(index=False))
print("\nEcrit : v6/kgml_grille.csv, kgml_grille_cohortes.csv, kgml_grille_bh.csv")
