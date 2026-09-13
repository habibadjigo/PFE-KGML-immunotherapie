# -*- coding: utf-8 -*-
"""
TabPFN sous le protocole final — transfert externe, 6 cohortes.
===============================================================================
Meme voie de donnees que le protocole final (reproduce_main.py) :
  - matrices de features finales (features_guided_panel.csv / features_blind_top51.csv)
  - split scelle 238/60, stratifie, random_state=42
  - cohortes externes en log2(CPM+1) (Gide logTPM centre, Rose logTPM ;
    IMmotion150 recuperee via l'API cBioPortal, profil ..._rna_seq_mrna)
  - gene manquant impute par la MOYENNE DU TRAIN (jamais 0 brut)
  - bootstrap apparie par cohorte + meta-analyse DerSimonian-Laird
TabPFN est un modele de fondation tabulaire utilise SANS reglage.

Lancement :  python scripts/tabpfn_final_protocol.py
Authentification TabPFN (poids sur depot HuggingFace a acces controle) :
  definir la variable d'environnement TABPFN_TOKEN avant l'execution.

Resultat gele : DAUC poole +0,166 [+0,033 ; +0,299], p=0,014, I2=70 %,
6 cohortes sur 6 favorables. Sortie : results/VERIF_tabpfn_6cohortes.csv
"""
import os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

SEED = 42
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW  = os.path.join(ROOT, "data", "raw") + os.sep

# ---------------- entraînement : mêmes matrices et même split que le final ----
Xg = pd.read_csv(RAW + "features_guided_panel.csv", index_col=0)
Xb = pd.read_csv(RAW + "features_blind_top51.csv",  index_col=0)
clin = pd.read_csv(RAW + "imvigor210_clinical.csv").set_index("sample_id")
ya = clin.loc[Xg.index, "responder"]; m = ya.notna()
Xg = Xg[m.values]; Xb = Xb.loc[Xg.index]
y = pd.to_numeric(ya[m]).astype(int).to_numpy()
GG, GS = list(Xg.columns), list(Xb.columns)

tr, ho = train_test_split(np.arange(len(y)), test_size=60, stratify=y, random_state=SEED)
ytr = y[tr]
MUg = Xg.iloc[tr].mean()   # moyennes du train -> imputation neutre (protocole final)
MUb = Xb.iloc[tr].mean()
print(f"train {len(tr)} | held-out {len(ho)} | répondeurs train {ytr.sum()} ({100*ytr.mean():.1f} %)")

from tabpfn import TabPFNClassifier
import torch
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print(f"TabPFN sur {DEV} (dans Colab : Exécution > Modifier le type d'exécution > GPU, sinon c'est lent)")
mg = TabPFNClassifier(device=DEV, random_state=SEED).fit(Xg.iloc[tr].to_numpy(), ytr)
mb = TabPFNClassifier(device=DEV, random_state=SEED).fit(Xb.iloc[tr].to_numpy(), ytr)

# ---------------- cohortes externes : chargement identique à reproduce_main ---
def l2c(E):
    return np.log2(E.div(E.sum(axis=1).replace(0, np.nan), axis=0) * 1e6 + 1)

def align(E, cols, MU):
    """protocole final : gène absent -> moyenne du train (pas 0 brut)"""
    A = pd.DataFrame(0., index=E.index, columns=cols)
    for c in cols:
        A[c] = E[c].values if c in E.columns else float(MU[c])
    return A

def load_ext(name):
    if name in ("Liu", "Kim"):
        f  = "Liu_counts.txt" if name == "Liu" else "Kim_counts.txt"
        cl = "Liu_clinic.txt" if name == "Liu" else "Kim_clinic.txt"
        E = pd.read_csv(RAW + f, sep="\t", index_col=0)
        if name == "Kim":
            E = E.rename(columns={c: (c[:-4] if c.endswith("_RNA") else c) for c in E.columns})
        Cl = pd.read_csv(RAW + cl, sep="\t"); Cl["Pt"] = Cl["Pt"].astype(str).str.strip()
        Cl = Cl.set_index("Pt")
        E = E.loc[:, ~E.columns.duplicated()].groupby(level=0).mean()
        cc = [x for x in E.columns if x in Cl.index]; E = E[cc]
        yy = pd.to_numeric(Cl.loc[cc, "Response"], errors="coerce"); k = yy.notna()
        return l2c(E.loc[:, k.values].T.astype(float)), yy[k].astype(int).to_numpy()
    if name == "Riaz":
        E = pd.read_csv(RAW + "riaz_counts.csv", index_col=0).T
        Cl = pd.read_csv(RAW + "riaz_clinical.csv")
        Cl.index = Cl["Sample"].astype(str).str.replace("_pre", "", regex=False)
        E.index = E.index.astype(str); cc = [x for x in E.index if x in Cl.index]
        E = E.loc[cc].astype(float)
        yy = pd.to_numeric(Cl.loc[cc, "responder"], errors="coerce"); k = yy.notna()
        return l2c(E[k.values]), yy[k].astype(int).to_numpy()
    if name == "Gide":
        E = pd.read_csv(RAW + "gide_expression_logtpm_centered.csv", index_col=0).T
        Cl = pd.read_csv(RAW + "gide_clinical.csv"); Cl.index = Cl.iloc[:, 0].astype(str)
        E.index = E.index.astype(str); cc = [x for x in E.index if x in Cl.index]
        yy = pd.to_numeric(Cl.loc[cc, "responder"], errors="coerce"); k = yy.notna()
        return E.loc[cc][k.values], yy[k].astype(int).to_numpy()
    if name == "IMmotion150":
        # Expression recuperee via l'API cBioPortal (uniquement les genes des 2 panels,
        # profil rcc_iatlas_immotion150_2018_rna_seq_mrna, TPM), puis log2(TPM+1)
        # comme le protocole final. Cache local : data/raw/immotion150_tpm_panel_genes.csv
        cache = RAW + "immotion150_tpm_panel_genes.csv"
        if not os.path.exists(cache):
            import requests
            genes = sorted(set(GG) | set(GS))
            r = requests.post(
                "https://www.cbioportal.org/api/genes/fetch?geneIdType=HUGO_GENE_SYMBOL",
                json=genes, timeout=120).json()
            ent = {g["hugoGeneSymbol"]: g["entrezGeneId"] for g in r}
            prof = "rcc_iatlas_immotion150_2018_rna_seq_mrna"
            data = requests.post(
                f"https://www.cbioportal.org/api/molecular-profiles/{prof}/molecular-data/fetch?projection=SUMMARY",
                json={"entrezGeneIds": list(ent.values()),
                      "sampleListId": "rcc_iatlas_immotion150_2018_all"}, timeout=300).json()
            inv = {v: k for k, v in ent.items()}
            df = pd.DataFrame([(d["sampleId"], inv[d["entrezGeneId"]], d["value"]) for d in data],
                              columns=["sample", "gene", "tpm"])
            M = df.pivot_table(index="sample", columns="gene", values="tpm")
            M.to_csv(cache)
            print(f"  IMmotion150 : {M.shape[0]} echantillons x {M.shape[1]} genes recuperes via l'API cBioPortal")
        E = pd.read_csv(cache, index_col=0)
        E = np.log2(E.astype(float) + 1)          # log2(TPM+1), comme le protocole final
        ic = pd.read_csv(RAW + "rcc_iatlas_immotion150_2018_clinical_data.tsv", sep="\t")
        ic = ic[(ic["ICI Drug"] == "Atezolizumab") & ic["Responder"].notna()].set_index("Sample ID")
        cc = [x for x in E.index if x in ic.index]
        return E.loc[cc], ic.loc[cc, "Responder"].astype(bool).astype(int).to_numpy()
    if name == "Rose":
        tpm = pd.read_csv(RAW + "GSE176307_salmon_tpm_gene_matrix.tsv.gz", sep="\t", index_col=0)
        itrp = pd.read_csv(RAW + "ITRP_clinical.csv")
        rs = itrp[itrp.cohort == "Rose"].set_index("Sample_id")
        cc = [x for x in tpm.columns if x in rs.index]
        E = np.log2(tpm[cc].T.astype(float) + 1); E = E.loc[:, ~E.columns.duplicated()]
        return E, (rs.loc[cc, "response_label"] == "R").astype(int).to_numpy()
    raise ValueError(name)

def paired_boot(yv, pa, pb, n=3000, seed=SEED):
    rs = np.random.RandomState(seed)
    obs = roc_auc_score(yv, pa) - roc_auc_score(yv, pb); d = []
    for _ in range(n):
        i = rs.randint(0, len(yv), len(yv))
        if len(np.unique(yv[i])) < 2: continue
        d.append(roc_auc_score(yv[i], pa[i]) - roc_auc_score(yv[i], pb[i]))
    d = np.array(d); lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return obs, lo, hi, (hi - lo) / 3.92, min(max(p, 1/(len(d)+1)), 1.0)

# ---------------- transfert ---------------------------------------------------
print("\n" + "=" * 72)
print("TabPFN — transfert externe sous le PROTOCOLE FINAL")
print("=" * 72)
print(f"{'cohorte':8s} {'n':>4} {'AUC_guided':>11} {'AUC_blind':>10} {'delta':>8} {'IC95':>20} {'p':>7}")
rows = []
COHORTES = ["Rose", "Kim", "Liu", "Gide", "Riaz", "IMmotion150"]
print("IMmotion150 : matrice des genes des panels recuperee via l'API cBioPortal si absente du cache")
for nm in COHORTES:
    E, ye = load_ext(nm)
    pg = mg.predict_proba(align(E, GG, MUg).to_numpy())[:, 1]
    pb = mb.predict_proba(align(E, GS, MUb).to_numpy())[:, 1]
    d, lo, hi, se, pv = paired_boot(ye, pg, pb)
    rows.append(dict(cohort=nm, n=len(ye), auc_guided=roc_auc_score(ye, pg),
                     auc_blind=roc_auc_score(ye, pb), delta=d, lo=lo, hi=hi, se=se, p=pv))
    print(f"{nm:8s} {len(ye):4d} {roc_auc_score(ye,pg):11.3f} {roc_auc_score(ye,pb):10.3f} "
          f"{d:+8.3f} [{lo:+.3f} ; {hi:+.3f}] {pv:7.3f}")

# méta-analyse DerSimonian-Laird (identique au protocole final)
d = np.array([r["delta"] for r in rows]); se = np.array([r["se"] for r in rows])
w = 1/se**2; fe = (w*d).sum()/w.sum(); Q = (w*(d-fe)**2).sum(); k = len(d)
den = w.sum() - (w**2).sum()/w.sum()
tau2 = max(0., (Q-(k-1))/den) if den > 0 else 0.
w2 = 1/(se**2+tau2); pool = (w2*d).sum()/w2.sum(); s = np.sqrt(1/w2.sum())
I2 = max(0., 100*(Q-(k-1))/Q) if Q > 0 else 0.
pv = 2*stats.norm.sf(abs(pool/s))
print("\n" + "-" * 72)
print(f"POOLÉ ({len(rows)} cohortes) : "
      f"{pool:+.3f} [{pool-1.96*s:+.3f} ; {pool+1.96*s:+.3f}]  p = {pv:.4f}  I² = {I2:.0f} %")
print("\nNote : TabPFN est un modele de fondation evalue sans reglage ; il est")
print("rapporte separement des cinq modeles regles du protocole final.")

pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", "VERIF_tabpfn_6cohortes.csv"), index=False)
print("\n-> results/VERIF_tabpfn_6cohortes.csv")
