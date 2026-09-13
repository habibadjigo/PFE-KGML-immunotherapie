# -*- coding: utf-8 -*-
"""
construire_simulateur.py
========================
Genere l'interface interface/Simulateur_KGML.html a partir du modele gele.

Page HTML autonome, sans serveur ni dependance a l'execution. Les valeurs
affichees sont calculees en amont par ce script :
  1. chargement du modele guide (model/model_guided_logreg.pkl) ;
  2. application aux patients des cohortes externes ;
  3. calcul, par patient, du score, du profil des 5 axes et de la
     contribution locale de chaque gene ;
  4. serialisation des resultats en JSON ;
  5. insertion du JSON dans le gabarit (Simulateur_KGML_template.html).

Sortie : Simulateur_KGML.html, ouvrable dans un navigateur sans installation.
Aucun calcul cote navigateur ; chaque valeur est reproductible a partir du modele.

Usage : python interface/construire_simulateur.py   (depuis la racine du projet)
"""
import os, json, pickle, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW   = os.path.join(ROOT, "data", "raw")
MODEL = os.path.join(ROOT, "model")
IFACE = os.path.join(ROOT, "interface")

# ------------------------------------------------------------------ 1) modele
# Pipeline scikit-learn : StandardScaler + LogisticRegression (C=0,01, ponderee).
# Charge depuis le fichier gele, sans reentrainement.
model  = pickle.load(open(os.path.join(MODEL, "model_guided_logreg.pkl"), "rb"))
GG     = [l.strip() for l in open(os.path.join(MODEL, "genes_guided_51.txt")) if l.strip()]
scaler = model.named_steps["scaler"]
lr     = model.named_steps["logreg"]
mean_, scale_ = scaler.mean_, scaler.scale_          # standardisation apprise sur le train
coef          = lr.coef_.ravel()                     # poids appris pour chacun des 51 genes

# --------------------------------------------------- 2) cinq axes immunitaires
# Definitions issues du protocole (scripts/protocole_V6.py). Usage descriptif
# du patient ; le modele utilise les 51 genes individuellement.
SIGNATURES = {
 "GEP":["CCL5","CD27","CD274","CD276","CD8A","CMKLR1","CXCL9","CXCR6","HLA-DQA1","HLA-DRB1",
        "HLA-E","IDO1","LAG3","NKG7","PDCD1LG2","PSMB10","STAT1","TIGIT"],
 "TGFb":["ACTA2","ACTG2","ADAM12","COL4A1","COL5A1","COL5A2","COL6A2","COL6A3","COL8A1","COMP",
         "FN1","GREM1","TAGLN","TGFB1","TGFBR2","VCAN","FBN1","SPARC","THBS2"],
 "CYT":["GZMA","PRF1"],
 "CD8":["CD8A","CD8B","GZMA","GZMB","GZMK","IFNG","EOMES","TBX21"],
 "Treg":["FOXP3","IL2RA","CTLA4","IKZF2","TNFRSF18","TNFRSF4"]}

# ------------------------------------------ 3) chargement des cohortes externes
# Meme logique que scripts/reproduce_main.py : lecture de chaque cohorte,
# mise a l'echelle log2-CPM, alignement des colonnes sur les 51 genes.
def l2c(E):
    return np.log2(E.div(E.sum(axis=1).replace(0, np.nan), axis=0) * 1e6 + 1)

def align(E, cols):
    A = pd.DataFrame(0., index=E.index, columns=cols)
    shared = [c for c in cols if c in E.columns]
    A[shared] = E[shared]
    return A

def load_ext(name):
    if name in ("Liu", "Kim"):
        f  = "Liu_counts.txt" if name == "Liu" else "Kim_counts.txt"
        cl = "Liu_clinic.txt" if name == "Liu" else "Kim_clinic.txt"
        E = pd.read_csv(os.path.join(RAW, f), sep="\t", index_col=0)
        if name == "Kim":
            E = E.rename(columns={c: (c[:-4] if c.endswith("_RNA") else c) for c in E.columns})
        Cl = pd.read_csv(os.path.join(RAW, cl), sep="\t")
        Cl["Pt"] = Cl["Pt"].astype(str).str.strip(); Cl = Cl.set_index("Pt")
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

# etiquettes lisibles par cohorte (cancer, traitement, prefixe d'identifiant)
META = {
 "Rose": ("Cancer de la vessie (urothélial métastatique)", "Anti-PD-1 / PD-L1",   "ROSE"),
 "Kim":  ("Cancer gastrique métastatique",                 "Pembrolizumab (anti-PD-1)", "KIM"),
 "Liu":  ("Mélanome métastatique",                         "Anti-PD-1",           "LIU"),
 "Gide": ("Mélanome métastatique",                         "Anti-PD-1 (+/- anti-CTLA-4)", "GIDE"),
 "Riaz": ("Mélanome métastatique",                         "Nivolumab (anti-PD-1)", "RIAZ"),
}

# --------------------------------- 4) score + profil + contributions, patient par patient
patients = []
axis_stats = {s: [] for s in SIGNATURES}
maxabs_contrib = 0.0

for coh in ["Rose", "Kim", "Liu", "Gide", "Riaz"]:
    E, y = load_ext(coh)
    X = align(E, GG)                       # matrice patients x 51 genes, dans l'ordre GG
    Z = (X.values - mean_) / scale_        # standardisation avec le scaler du modele
    p = model.predict_proba(X)[:, 1]       # score du modele (proba de la classe "repond")
    cancer, ttt, pref = META[coh]
    for i, sid in enumerate(X.index):
        z = Z[i]
        # Contribution locale exacte : logit = intercept + somme(coef_j * z_j),
        # donc coef_j * z_j correspond a l'apport du gene j au score.
        contrib = coef * z
        maxabs_contrib = max(maxabs_contrib, float(np.max(np.abs(contrib))))
        pos = sorted([(GG[j], float(contrib[j])) for j in range(len(GG)) if contrib[j] > 0], key=lambda t: -t[1])[:6]
        neg = sorted([(GG[j], float(contrib[j])) for j in range(len(GG)) if contrib[j] < 0], key=lambda t:  t[1])[:6]
        # profil : moyenne standardisee des genes de chaque axe (descriptif)
        axes = {}
        for s, gl in SIGNATURES.items():
            idx = [GG.index(g) for g in gl if g in GG]
            axes[s] = float(np.mean(z[idx])); axis_stats[s].append(axes[s])
        patients.append({
            "id": f"{pref}-{i+1:03d}", "cohort": coh, "cancer": cancer, "ttt": ttt,
            "score": round(float(p[i]), 3),
            "pred":  int(p[i] >= 0.5),          # orientation au seuil brut 0,50
            "y":     int(y[i]),                 # reponse reellement observee
            "axes":  {k: round(v, 3) for k, v in axes.items()},
            "pos":   [[g, round(c, 3), round(float(z[GG.index(g)]), 2)] for g, c in pos],
            "neg":   [[g, round(c, 3), round(float(z[GG.index(g)]), 2)] for g, c in neg],
        })

axis_scale = {s: (np.percentile(np.abs(axis_stats[s]), 95) or 1.0) for s in SIGNATURES}
# Direction attendue de chaque axe (mémoire) : GEP/CD8/CYT favorables, TGF-beta
# défavorable, Treg libre (direction non tranchée).
axis_favor = {"GEP": "+", "CD8": "+", "CYT": "+", "TGFb": "-", "Treg": "0"}

# Chiffres geles du projet, non recalcules ici.
data = {
 "genes": GG,
 "axis_order": ["GEP", "CD8", "CYT", "TGFb", "Treg"],
 "axis_favor": axis_favor,
 "axis_scale": {k: round(float(v), 3) for k, v in axis_scale.items()},
 "contrib_max": round(maxabs_contrib, 3),
 "patients": patients,
 "study": {
   "delta": 0.161, "lo": 0.056, "hi": 0.266, "auc_guided": 0.643, "auc_blind": 0.481,
   "rand_mean": 0.040, "rand_sd": 0.039, "rand_max": 0.112, "rand_p": 0.0099, "z": 3.16,
   "cohorts": [["Rose", "vessie", 89, 0.656, 0.512], ["Kim", "gastrique", 45, 0.831, 0.490],
               ["Liu", "melanome", 119, 0.486, 0.384], ["Gide", "melanome", 41, 0.801, 0.474],
               ["Riaz", "melanome", 49, 0.431, 0.549], ["IMmotion150", "rein", 165, 0.656, 0.478]]
 }
}

# ----------------------------- 5) injection du JSON dans le gabarit HTML
tpl  = open(os.path.join(IFACE, "Simulateur_KGML_template.html"), encoding="utf-8").read()
html = tpl.replace("__DATA__", json.dumps(data, ensure_ascii=False))
out  = os.path.join(IFACE, "Simulateur_KGML.html")
open(out, "w", encoding="utf-8").write(html)

print(f"{len(patients)} patients traites sur 5 cohortes externes.")
print(f"Interface reconstruite : {out}")
