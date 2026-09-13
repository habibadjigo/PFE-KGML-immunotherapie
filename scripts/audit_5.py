# -*- coding: utf-8 -*-
"""
CORRECTIONS DEMANDEES
  A. Preprocessing STRICTEMENT identique : les 51 genes guides extraits de la MEME
     matrice, avec la MEME normalisation que le bras aveugle.
  B. Rose analyse MODELE PAR MODELE (pas de meta-analyse sur des modeles correles).
  C. Benjamini-Hochberg sur la famille des 5 modeles regles.
  D. AUC du bras aveugle : intervalle de confiance contre 0,5.
"""
import os, gc, gzip, warnings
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

Xg_file = pd.read_csv(D+"features_guided_panel.csv", index_col=0)
clin = pd.read_csv(D+"imvigor210_clinical.csv").set_index("sample_id")
ya = clin.loc[Xg_file.index, "responder"]; m = ya.notna()
Xg_file = Xg_file[m.values]
y_all = pd.to_numeric(ya[m]).astype(int).to_numpy(); ids = list(Xg_file.index)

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

# ---- LE POINT CLE : les genes guides extraits de la MEME matrice ----
GENES_GUI = [g for g in Xg_file.columns if g in FULL.columns and FULL[g].std() > 1e-8]
XG_MEME = FULL[GENES_GUI]                      # meme normalisation que l'aveugle
XG_FICH = np.log1p(Xg_file[GENES_GUI])         # fichier fourni, ancienne voie
print(f"guide : {len(GENES_GUI)} genes | aveugle : {len(GENES_SUP)} genes")
r = np.mean([np.corrcoef(XG_MEME.iloc[i], XG_FICH.iloc[i])[0, 1] for i in range(30)])
print(f"correlation moyenne entre les deux representations du panel guide : r = {r:.3f}")
NEEDED = set(GENES_GUI) | set(GENES_SUP)
spw = float((y_tr == 0).sum()/max((y_tr == 1).sum(), 1))

MODELES = {
 "LogReg":       lambda: Pipeline([("s", StandardScaler()), ("m", LogisticRegression(
                    C=.01, class_weight="balanced", max_iter=5000, random_state=SEED))]),
 "ElasticNet":   lambda: Pipeline([("s", StandardScaler()), ("m", LogisticRegression(
                    penalty="elasticnet", solver="saga", C=.1, l1_ratio=.8,
                    class_weight="balanced", max_iter=1200, random_state=SEED))]),
 "RandomForest": lambda: Pipeline([("s", StandardScaler()), ("m", RandomForestClassifier(
                    n_estimators=300, min_samples_leaf=1, max_features="sqrt",
                    class_weight="balanced", random_state=SEED, n_jobs=1))]),
 "XGBoost":      lambda: Pipeline([("s", StandardScaler()), ("m", XGBClassifier(
                    n_estimators=200, max_depth=3, learning_rate=.05, subsample=.8,
                    colsample_bytree=.7, scale_pos_weight=spw, eval_metric="logloss",
                    random_state=SEED, n_jobs=1, verbosity=0))]),
 "MLP":          lambda: Pipeline([("s", StandardScaler()), ("m", MLPClassifier(
                    hidden_layer_sizes=(16,), alpha=10., max_iter=1500, random_state=SEED))]),
}

def paired_boot(yv, pa, pb, n=2000, seed=SEED):
    rs = np.random.RandomState(seed); yv = np.asarray(yv)
    obs = roc_auc_score(yv, pa)-roc_auc_score(yv, pb); ds = []
    for _ in range(n):
        i = rs.randint(0, len(yv), len(yv))
        if len(np.unique(yv[i])) < 2: continue
        ds.append(roc_auc_score(yv[i], pa[i])-roc_auc_score(yv[i], pb[i]))
    ds = np.array(ds); lo, hi = np.percentile(ds, [2.5, 97.5])
    return obs, lo, hi, max(2*min((ds <= 0).mean(), (ds >= 0).mean()), 1/n)

def boot_auc(yv, pr, n=2000, seed=SEED):
    rs = np.random.RandomState(seed); yv = np.asarray(yv); a = []
    for _ in range(n):
        i = rs.randint(0, len(yv), len(yv))
        if len(np.unique(yv[i])) < 2: continue
        a.append(roc_auc_score(yv[i], pr[i]))
    a = np.array(a); return roc_auc_score(yv, pr), *np.percentile(a, [2.5, 97.5])

def meta(d, se):
    w = 1/se**2; fe = (w*d).sum()/w.sum(); Q = (w*(d-fe)**2).sum(); k = len(d)
    den = w.sum()-(w**2).sum()/w.sum(); tau2 = max(0., (Q-(k-1))/den) if den > 0 else 0.
    w2 = 1/(se**2+tau2); p = (w2*d).sum()/w2.sum(); s = np.sqrt(1/w2.sum())
    I2 = max(0., 100*(Q-(k-1))/Q) if Q > 0 else 0.
    return p, p-1.96*s, p+1.96*s, I2, 2*stats.norm.sf(abs(p/s))

def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    r_ = np.empty(n, int); r_[o] = np.arange(1, n+1)
    q = p*n/r_; qs = q[o][::-1]; qs = np.minimum.accumulate(qs); q[o[::-1]] = qs
    return np.minimum(q, 1.)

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

COH = {}
for nom in ["Rose", "Kim", "Liu", "Gide", "Riaz", "IMmotion150"]:
    E, ye = charger(nom); COH[nom] = (E.loc[:, [c for c in E.columns if c in NEEDED]], ye)
    del E; gc.collect()
print("cohortes chargées\n")

# ============================ A. PRETRAITEMENT IDENTIQUE
print("="*76)
print("A. LE PANEL GUIDE EXTRAIT DE LA MEME MATRICE QUE L'AVEUGLE")
print("="*76)
rows = []
for nom, mkf in MODELES.items():
    for lab, Xtr in [("meme matrice", XG_MEME.loc[train_ids]), ("fichier fourni", XG_FICH.loc[train_ids])]:
        mg = mkf().fit(Xtr, y_tr)
        mb = mkf().fit(FULL_TR[GENES_SUP], y_tr)
        ds, ses = [], []
        for coh, (E, ye) in COH.items():
            pg = mg.predict_proba(align(E, GENES_GUI))[:, 1]
            pb = mb.predict_proba(align(E, GENES_SUP))[:, 1]
            d, lo, hi, _ = paired_boot(ye, pg, pb, n=1200)
            ds.append(d); ses.append((hi-lo)/3.92)
        pool, lo, hi, I2, pv = meta(np.array(ds), np.array(ses))
        rows.append(dict(modele=nom, representation=lab, delta=pool, lo=lo, hi=hi, I2=I2, p=pv,
                         pos=int(sum(np.array(ds) > 0))))
        print(f"  {nom:13s} {lab:15s} dAUC = {pool:+.3f} [{lo:+.3f},{hi:+.3f}] p={pv:.4f}  {int(sum(np.array(ds)>0))}/6")
PP = pd.DataFrame(rows); PP.to_csv(OUT+"AUDIT_preproc_identique.csv", index=False)

# ============================ C. BH sur la famille reglee (meme matrice)
sub = PP[PP.representation == "meme matrice"].copy()
sub["q_BH"] = bh(sub.p.values)
sub.to_csv(OUT+"AUDIT_meta_regle_bh.csv", index=False)
print("\n=== C. BENJAMINI-HOCHBERG sur la famille des 5 modeles regles ===")
print(sub[["modele", "delta", "p", "q_BH", "pos"]].round(4).to_string(index=False))

# ============================ B. ROSE, MODELE PAR MODELE
print("\n" + "="*76)
print("B. MEME CANCER CONTRE AUTRES CANCERS — modele par modele")
print("="*76)
rows = []
for nom, mkf in MODELES.items():
    mg = mkf().fit(XG_MEME.loc[train_ids], y_tr)
    mb = mkf().fit(FULL_TR[GENES_SUP], y_tr)
    per = {}
    for coh, (E, ye) in COH.items():
        pg = mg.predict_proba(align(E, GENES_GUI))[:, 1]
        pb = mb.predict_proba(align(E, GENES_SUP))[:, 1]
        d, lo, hi, pv = paired_boot(ye, pg, pb, n=1500)
        per[coh] = dict(d=d, lo=lo, hi=hi, p=pv, se=(hi-lo)/3.92,
                        ag=roc_auc_score(ye, pg), ab=roc_auc_score(ye, pb))
    r_ = per["Rose"]
    autres = [per[c] for c in per if c != "Rose"]
    pool, plo, phi, I2, ppv = meta(np.array([a["d"] for a in autres]),
                                   np.array([a["se"] for a in autres]))
    rows.append(dict(modele=nom,
                     rose_delta=r_["d"], rose_lo=r_["lo"], rose_hi=r_["hi"], rose_p=r_["p"],
                     rose_auc_guided=r_["ag"], rose_auc_blind=r_["ab"],
                     autres_delta=pool, autres_lo=plo, autres_hi=phi, autres_I2=I2, autres_p=ppv,
                     autres_auc_guided=np.mean([a["ag"] for a in autres]),
                     autres_auc_blind=np.mean([a["ab"] for a in autres])))
    print(f"  {nom:13s} Rose  {r_['d']:+.3f} [{r_['lo']:+.3f},{r_['hi']:+.3f}]  "
          f"(guide {r_['ag']:.3f} | aveugle {r_['ab']:.3f})")
    print(f"  {'':13s} 5 autres cohortes  {pool:+.3f} [{plo:+.3f},{phi:+.3f}] I2={I2:.0f}%  "
          f"(guide {np.mean([a['ag'] for a in autres]):.3f} | aveugle {np.mean([a['ab'] for a in autres]):.3f})")
RS = pd.DataFrame(rows); RS.to_csv(OUT+"AUDIT_rose_par_modele.csv", index=False)
n_sup = int((RS.rose_delta > RS.autres_delta).sum())
print(f"\n  Rose > autres cohortes pour {n_sup} modeles sur {len(RS)}")
print("  -> aucune mise en commun entre modeles : ils partagent les memes patients.")

# ============================ D. AUC AVEUGLE CONTRE 0,5
print("\n" + "="*76)
print("D. L'AUC EXTERNE DU BRAS AVEUGLE EST-ELLE SOUS LE HASARD ?")
print("="*76)
mb = MODELES["LogReg"]().fit(FULL_TR[GENES_SUP], y_tr)
rows = []
for coh, (E, ye) in COH.items():
    pb = mb.predict_proba(align(E, GENES_SUP))[:, 1]
    a, lo, hi = boot_auc(ye, pb)
    rows.append(dict(cohorte=coh, n=len(ye), auc=a, lo=lo, hi=hi,
                     sous_hasard=int(hi < 0.5)))
    print(f"  {coh:14s} AUC = {a:.3f} [{lo:.3f} ; {hi:.3f}]"
          + ("   IC entierement sous 0,5" if hi < .5 else ""))
AB = pd.DataFrame(rows); AB.to_csv(OUT+"AUDIT_aveugle_vs_hasard.csv", index=False)
print(f"\n  Cohortes ou l'IC exclut 0,5 par le bas : {int(AB.sous_hasard.sum())}/6")
print("  -> formulation prudente a retenir : discrimination externe PROCHE DU HASARD.")
print("\nEcrit : AUDIT_preproc_identique, AUDIT_meta_regle_bh, AUDIT_rose_par_modele, AUDIT_aveugle_vs_hasard")
