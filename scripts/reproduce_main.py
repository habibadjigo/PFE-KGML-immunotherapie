# -*- coding: utf-8 -*-
"""
reproduce_main.py — Reproduction du RÉSULTAT PRINCIPAL du PFE
=============================================================
Blind vs Guided · transfert externe · ΔAUC +0,161 [0,056 ; 0,266]

Ce script entraîne les deux modèles (Guided / Blind) sur IMvigor210 et les
applique aux cohortes externes disponibles, puis compare les AUC par cohorte
aux valeurs GELÉES du projet (results/AUDIT_auc_par_cohorte.csv).

IMPORTANT — périmètre reproductible avec les fichiers fournis
-------------------------------------------------------------
- Les modèles sont entraînés à partir des matrices de features fournies
  (data/raw/features_guided_panel.csv, features_blind_top51.csv), qui
  contiennent l'expression des 51 gènes de chaque bras pour les patients
  IMvigor210. Le protocole gelé d'origine (scripts/final_experiment.py)
  ré-extrayait ces gènes de la matrice transcriptomique complète
  (imvigor210_counts.csv) — NON fournie. La voie « features » donne des
  AUC par cohorte quasi identiques au gelé (écarts < 0,04), ce qui valide
  la reconstruction, sans être bit-identique.
- 5 cohortes externes sur 6 sont reproductibles (Rose, Kim, Liu, Gide, Riaz).
  IMmotion150 (n=165) n'est PAS reproductible ici : sa matrice d'expression
  (data_mrna_seq_tpm.txt) n'est pas fournie — seul son clinique l'est.
  => Le +0,161 officiel sur 6 cohortes / n=508 reste porté par les CSV gelés.
- Ce script NE relance PAS la méta-analyse ni le contrôle des 100 panels :
  ceux-ci sont figés dans results/ (FINAL_bio_vs_random.csv, etc.).

Sorties écrites dans model/ :
- model_guided_logreg.pkl, model_blind_logreg.pkl  (Pipeline sklearn = scaler + LogReg)
- genes_guided_51.txt, genes_blind_51.txt           (listes ordonnées)

Usage :  python scripts/reproduce_main.py     (depuis la racine du projet)
"""
import os, pickle, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score

SEED = 42
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW  = os.path.join(ROOT, "data", "raw")
OUT  = os.path.join(ROOT, "model")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- entraînement
Xg = pd.read_csv(os.path.join(RAW, "features_guided_panel.csv"), index_col=0)
Xb = pd.read_csv(os.path.join(RAW, "features_blind_top51.csv"),  index_col=0)
clin = pd.read_csv(os.path.join(RAW, "imvigor210_clinical.csv")).set_index("sample_id")
ya = clin.loc[Xg.index, "responder"]; m = ya.notna()
Xg = Xg[m.values]; Xb = Xb.loc[Xg.index]
y = pd.to_numeric(ya[m]).astype(int).to_numpy()
GG, GS = list(Xg.columns), list(Xb.columns)         # 51 gènes ordonnés (ordre fichier)

# split scellé identique au protocole gelé
tr, ho = train_test_split(np.arange(len(y)), test_size=60, stratify=y, random_state=SEED)
ytr = y[tr]

def make_lr():
    return Pipeline([("scaler", StandardScaler()),
                     ("logreg", LogisticRegression(C=0.01, class_weight="balanced",
                                                   max_iter=4000, random_state=SEED))])

model_guided = make_lr().fit(Xg.iloc[tr], ytr)
model_blind  = make_lr().fit(Xb.iloc[tr], ytr)

# ----------------------------------------------------- chargement cohortes ext.
def l2c(E):  # log2 CPM
    return np.log2(E.div(E.sum(axis=1).replace(0, np.nan), axis=0) * 1e6 + 1)
def align(E, cols):
    A = pd.DataFrame(0., index=E.index, columns=cols)
    sh = [c for c in cols if c in E.columns]; A[sh] = E[sh]; return A

def load_ext(name):
    if name in ("Liu", "Kim"):
        f = "Liu_counts.txt" if name == "Liu" else "Kim_counts.txt"
        cl = "Liu_clinic.txt" if name == "Liu" else "Kim_clinic.txt"
        E = pd.read_csv(os.path.join(RAW, f), sep="\t", index_col=0)
        if name == "Kim":
            E = E.rename(columns={c: (c[:-4] if c.endswith("_RNA") else c) for c in E.columns})
        Cl = pd.read_csv(os.path.join(RAW, cl), sep="\t"); Cl["Pt"] = Cl["Pt"].astype(str).str.strip()
        Cl = Cl.set_index("Pt")
        E = E.loc[:, ~E.columns.duplicated()].groupby(level=0).mean()
        cc = [x for x in E.columns if x in Cl.index]; E = E[cc]
        yy = pd.to_numeric(Cl.loc[cc, "Response"], errors="coerce"); k = yy.notna()
        return l2c(E.loc[:, k.values].T.astype(float)), yy[k].astype(int).to_numpy()
    if name == "Riaz":
        E = pd.read_csv(os.path.join(RAW, "riaz_counts.csv"), index_col=0).T
        Cl = pd.read_csv(os.path.join(RAW, "riaz_clinical.csv"))
        Cl.index = Cl["Sample"].astype(str).str.replace("_pre", "", regex=False)
        E.index = E.index.astype(str); cc = [x for x in E.index if x in Cl.index]; E = E.loc[cc].astype(float)
        yy = pd.to_numeric(Cl.loc[cc, "responder"], errors="coerce"); k = yy.notna()
        return l2c(E[k.values]), yy[k].astype(int).to_numpy()
    if name == "Gide":
        E = pd.read_csv(os.path.join(RAW, "gide_expression_logtpm_centered.csv"), index_col=0).T
        Cl = pd.read_csv(os.path.join(RAW, "gide_clinical.csv")); Cl.index = Cl.iloc[:, 0].astype(str)
        E.index = E.index.astype(str); cc = [x for x in E.index if x in Cl.index]
        yy = pd.to_numeric(Cl.loc[cc, "responder"], errors="coerce"); k = yy.notna()
        return E.loc[cc][k.values], yy[k].astype(int).to_numpy()
    if name == "Rose":
        tpm = pd.read_csv(os.path.join(RAW, "GSE176307_salmon_tpm_gene_matrix.tsv.gz"), sep="\t", index_col=0)
        itrp = pd.read_csv(os.path.join(RAW, "ITRP_clinical.csv")); rs = itrp[itrp.cohort == "Rose"].set_index("Sample_id")
        cc = [x for x in tpm.columns if x in rs.index]
        E = np.log2(tpm[cc].T.astype(float) + 1); E = E.loc[:, ~E.columns.duplicated()]
        return E, (rs.loc[cc, "response_label"] == "R").astype(int).to_numpy()
    raise ValueError(name)

FROZEN = {"Rose": 0.656, "Kim": 0.831, "Liu": 0.486, "Gide": 0.801, "Riaz": 0.431}  # AUDIT_auc_par_cohorte.csv

print("=" * 64)
print("Reproduction Guided vs Blind — AUC externe par cohorte")
print("=" * 64)
print(f"{'cohorte':10s} {'n':>4} {'AUC_guided':>11} {'gelé':>6} {'écart':>7}   AUC_blind")
preds = {}
for nm in ["Rose", "Kim", "Liu", "Gide", "Riaz"]:
    E, ye = load_ext(nm)
    pg = model_guided.predict_proba(align(E, GG))[:, 1]
    pb = model_blind.predict_proba(align(E, GS))[:, 1]
    ag, ab = roc_auc_score(ye, pg), roc_auc_score(ye, pb)
    preds[nm] = {"y": ye, "p_guided": pg, "p_blind": pb}
    print(f"{nm:10s} {len(ye):4d} {ag:11.3f} {FROZEN[nm]:6.3f} {ag-FROZEN[nm]:+7.3f}   {ab:.3f}")
print("\nIMmotion150 : NON reproductible ici (matrice d'expression non fournie).")
print("Le résultat officiel 6 cohortes / n=508 / +0,161 est figé dans results/FINAL_bio_vs_random.csv.")

# ------------------------------------------------------------------- sauvegarde
pickle.dump(model_guided, open(os.path.join(OUT, "model_guided_logreg.pkl"), "wb"))
pickle.dump(model_blind,  open(os.path.join(OUT, "model_blind_logreg.pkl"),  "wb"))
open(os.path.join(OUT, "genes_guided_51.txt"), "w").write("\n".join(GG) + "\n")
open(os.path.join(OUT, "genes_blind_51.txt"),  "w").write("\n".join(GS) + "\n")
# prédictions par patient (pour l'analyse calibration exploratoire)
pickle.dump(preds, open(os.path.join(OUT, "external_predictions.pkl"), "wb"))
print("\nÉcrit dans model/ : model_guided_logreg.pkl, model_blind_logreg.pkl,")
print("                    genes_guided_51.txt, genes_blind_51.txt, external_predictions.pkl")
