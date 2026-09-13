# -*- coding: utf-8 -*-
"""
AUDIT 3 — analyses manquantes du cahier des charges.
  H2  courbes d'apprentissage : le prior aide-t-il davantage quand n est faible ?
  H3  invariance biologique par signature, et association au dAUC
  A   ablation SignatureNet composant par composant
  L   analyse de Liu
  B   nature des genes selectionnes par le bras aveugle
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

SEED, K, D, OUT = 42, 51, "./data_v5/", "./v6/"
np.random.seed(SEED); torch.manual_seed(SEED)
exec(open("_signet_block.py").read().split("class TorchClf")[0])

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
GUI = [g for g in Xg.columns if g in FULL.columns]
NEEDED = set(GUI) | set(GENES_SUP)

LR = lambda C=.03: Pipeline([("s", StandardScaler()), ("m", LogisticRegression(
    C=C, class_weight="balanced", max_iter=5000, random_state=SEED))])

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
                if line.split("\t", 1)[0] in NEEDED: rows.append(line.rstrip("\n").split("\t"))
        E = pd.DataFrame(rows, columns=hdr).set_index("Hugo_Symbol").apply(pd.to_numeric, errors="coerce")
        E = E[~E.index.duplicated()]; E = np.log2(E.T.astype(float)+1)
        ick = pd.read_csv(D+"rcc_iatlas_immotion150_2018_clinical_data.tsv", sep="\t")
        ick = ick[(ick["ICI Drug"] == "Atezolizumab") & ick["Responder"].notna()].set_index("Sample ID")
        cc = [x for x in E.index if x in ick.index]
        return E.loc[cc], ick.loc[cc, "Responder"].astype(bool).astype(int).to_numpy()

COH = {}
for nom in ["Kim", "Liu", "Gide", "Riaz", "Rose", "IMmotion150"]:
    E, ye = charger(nom); COH[nom] = (E.loc[:, [c for c in E.columns if c in NEEDED]], ye)
    del E; gc.collect()
print("cohortes chargées\n")

# =========================================== H2. COURBES D'APPRENTISSAGE
print("="*76); print("H2. COURBES D'APPRENTISSAGE — le prior aide-t-il quand n est faible ?"); print("="*76)
rng = np.random.default_rng(SEED)
rows = []
for n in [50, 75, 100, 150, 200, 238]:
    ae_g, ae_b = [], []
    for rep in range(5):
        idx = rng.choice(len(train_ids), n, replace=False)
        while y_tr[idx].sum() < 5:
            idx = rng.choice(len(train_ids), n, replace=False)
        sub = [train_ids[i] for i in idx]; ys = y_tr[idx]
        U = FULL.loc[sub].std().loc[lambda z: z > 1e-8].index
        gb = list(U[SelectKBest(f_classif, k=K).fit(FULL.loc[sub, U], ys).get_support()])
        mg = LR().fit(FULL.loc[sub, GUI], ys); mb = LR().fit(FULL.loc[sub, gb], ys)
        ae_g.append(np.mean([roc_auc_score(ye, mg.predict_proba(align(E, GUI))[:, 1]) for E, ye in COH.values()]))
        ae_b.append(np.mean([roc_auc_score(ye, mb.predict_proba(align(E, gb))[:, 1]) for E, ye in COH.values()]))
    rows.append(dict(n=n, auc_ext_guide=np.mean(ae_g), sd_guide=np.std(ae_g),
                     auc_ext_aveugle=np.mean(ae_b), sd_aveugle=np.std(ae_b),
                     ecart=np.mean(ae_g)-np.mean(ae_b)))
    print(f"  n={n:4d}  AUC externe : guide {np.mean(ae_g):.3f} | aveugle {np.mean(ae_b):.3f} | "
          f"ecart {np.mean(ae_g)-np.mean(ae_b):+.3f}")
LC = pd.DataFrame(rows); LC.to_csv(OUT+"AUDIT_learning_curves.csv", index=False)
rr = stats.pearsonr(LC.n, LC.ecart)
print(f"\n  Correlation n / ecart : r = {rr[0]:+.3f} (p = {rr[1]:.3f}, 6 points)")
print("  -> H2 NON SOUTENUE : l'ecart croit avec n" if rr[0] > 0 else
      "  -> H2 SOUTENUE : l'ecart decroit quand n augmente")

# =========================================== H3. INVARIANCE BIOLOGIQUE
print("\n" + "="*76); print("H3. INVARIANCE BIOLOGIQUE PAR SIGNATURE"); print("="*76)
def score_sig(E, s):
    g = [x for x in SIGNATURES[s] if x in E.columns]
    if len(g) < 2: return None
    Z = (E[g]-E[g].mean())/(E[g].std()+1e-9)
    return Z.mean(axis=1).values

Etr = FULL.loc[train_ids]
ref = {}
for s in SN:
    v = score_sig(Etr, s)
    ref[s] = np.corrcoef(v, y_tr)[0, 1] if v is not None else np.nan
print("  Correlation signature/reponse sur IMvigor210 (train) :")
for s in SN: print(f"    {s:6s} r = {ref[s]:+.3f}")

ext_d = pd.read_csv(OUT+"externe_7modeles.csv") if os.path.exists(OUT+"externe_7modeles.csv") else None
inv = []
for nom, (E, ye) in COH.items():
    d = {"cohorte": nom}
    ok = 0
    for s in SN:
        v = score_sig(E, s)
        r_ = np.corrcoef(v, ye)[0, 1] if v is not None else np.nan
        d[f"r_{s}"] = r_
        if not np.isnan(r_) and not np.isnan(ref[s]) and np.sign(r_) == np.sign(ref[s]): ok += 1
    d["signes_concordants"] = ok
    if ext_d is not None:
        sub = ext_d[(ext_d.cohort == nom) & ext_d.delta.notna()]
        d["dAUC_moyen"] = sub.delta.mean() if len(sub) else np.nan
    inv.append(d)
INV = pd.DataFrame(inv)
print("\n  Concordance de signe (sur 5 signatures) et gain observe :")
print(INV[["cohorte", "signes_concordants", "dAUC_moyen"]].round(3).to_string(index=False))
if INV.dAUC_moyen.notna().sum() >= 4:
    a = INV.dropna(subset=["dAUC_moyen"])
    rr2 = stats.pearsonr(a.signes_concordants, a.dAUC_moyen)
    print(f"\n  Association invariance / dAUC : r = {rr2[0]:+.3f} (p = {rr2[1]:.3f}, n = {len(a)} cohortes)")
    print("  -> EXPLORATOIRE : trop peu de points pour conclure")
INV.to_csv(OUT+"AUDIT_invariance.csv", index=False)

# =========================================== ABLATION
print("\n" + "="*76); print("ABLATION SIGNATURENET — quel composant apporte quoi ?"); print("="*76)
MASK = np.zeros((len(GUI), len(SN)), dtype=np.float32)
for j, s in enumerate(SN):
    for g in SIGNATURES[s]:
        if g in GUI: MASK[GUI.index(g), j] = 1.
SIGNS = np.array([SIG_SIGNS[s] for s in SN], dtype=np.float32)
LIBRE = np.zeros(len(SN), dtype=np.float32)

class Net:
    def __init__(s, mask, signs, dense=False, seed=SEED):
        s.mask, s.signs, s.dense, s.seed = mask, signs, dense, seed
    def fit(s, X, yy):
        torch.manual_seed(s.seed)
        s.sc_ = StandardScaler().fit(X.to_numpy(dtype=float))
        Z = torch.tensor(s.sc_.transform(X.to_numpy(dtype=float)), dtype=torch.float32)
        yt = torch.tensor(np.asarray(yy, float), dtype=torch.float32)
        pw = torch.tensor([(yt == 0).sum()/max(float((yt == 1).sum()), 1.)])
        lf = nn.BCEWithLogitsLoss(pos_weight=pw)
        s.m_ = DenseN(Z.shape[1], len(SN)) if s.dense else SigNet(s.mask, s.signs)
        opt = torch.optim.Adam(s.m_.parameters(), lr=.02, weight_decay=1e-2)
        for _ in range(400):
            opt.zero_grad(); lf(s.m_(Z), yt).backward(); opt.step()
        return s
    def predict_proba(s, X):
        Z = torch.tensor(s.sc_.transform(X.to_numpy(dtype=float)), dtype=torch.float32)
        with torch.no_grad(): p = torch.sigmoid(s.m_(Z)).numpy()
        return np.column_stack([1-p, p])

VAR = [("Aveugle + LogReg (reference)",    lambda: LR(),                         GENES_SUP),
       ("Features guidees + LogReg",       lambda: LR(),                         GUI),
       ("Masque seul, signes libres",      lambda: Net(MASK, LIBRE),             GUI),
       ("Masque + contraintes de signe",   lambda: Net(MASK, SIGNS),             GUI),
       ("Reseau dense comparable",         lambda: Net(MASK, SIGNS, dense=True), GUI)]
abl = []
for lab, mk, cols in VAR:
    mm = mk().fit(FULL.loc[train_ids, cols], y_tr)
    ae = [roc_auc_score(ye, mm.predict_proba(align(E, cols))[:, 1]) for E, ye in COH.values()]
    abl.append(dict(variante=lab, auc_externe_moy=np.mean(ae), auc_min=np.min(ae), auc_max=np.max(ae)))
    print(f"  {lab:32s} AUC externe moyenne {np.mean(ae):.3f}  [{np.min(ae):.3f} ; {np.max(ae):.3f}]")
pd.DataFrame(abl).to_csv(OUT+"AUDIT_ablation.csv", index=False)

# =========================================== LIU
print("\n" + "="*76); print("LIU — pourquoi le signal est-il faible ?"); print("="*76)
E, ye = COH["Liu"]
print(f"  n={len(ye)}, repondeurs {int(ye.sum())} ({ye.mean():.0%})")
print(f"  couverture : guide {len(set(GUI)&set(E.columns))}/51 | aveugle {len(set(GENES_SUP)&set(E.columns))}/51")
for s in SN:
    v = score_sig(E, s)
    if v is not None:
        print(f"    {s:6s} r(signature, reponse) = {np.corrcoef(v, ye)[0,1]:+.3f}   (IMvigor210 : {ref[s]:+.3f})")

# =========================================== NATURE DES GENES AVEUGLES
print("\n" + "="*76); print("NATURE DES GENES SELECTIONNES PAR LE BRAS AVEUGLE"); print("="*76)
allsig = set(g for v in SIGNATURES.values() for g in v)
loc = [g for g in GENES_SUP if g.startswith("LOC")]
orf = [g for g in GENES_SUP if "orf" in g.lower()]
print(f"  {len(GENES_SUP)} genes selectionnes :")
print(f"    loci non caracterises (LOC…)       : {len(loc)}")
print(f"    cadres de lecture ouverts (orf)    : {len(orf)}")
print(f"    appartenant a une signature immune : {len(set(GENES_SUP)&allsig)}")
print(f"    exemples : {', '.join(sorted(GENES_SUP)[:12])}")
pd.DataFrame({"gene": GENES_SUP,
              "non_caracterise": [int(g.startswith("LOC") or "orf" in g.lower()) for g in GENES_SUP],
              "signature_immune": [int(g in allsig) for g in GENES_SUP]}).to_csv(OUT+"AUDIT_genes_aveugles.csv", index=False)
print("\nEcrit dans v6/ : AUDIT_learning_curves, AUDIT_invariance, AUDIT_ablation, AUDIT_genes_aveugles")
