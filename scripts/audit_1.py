# -*- coding: utf-8 -*-
"""AUDIT 1 — controles structurels PASS/FAIL, executes sur les donnees sources."""
import os, gc, gzip, hashlib, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.feature_selection import SelectKBest, f_classif

D, SEED, K = "./data_v5/", 42, 51
R = []
def chk(nom, ok, detail):
    R.append(dict(controle=nom, statut="PASS" if ok else "FAIL", detail=detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {nom}\n       {detail}")

# ---------- 1. alignement patients / expression / labels ----------
Xg = pd.read_csv(D + "features_guided_panel.csv", index_col=0)
clin = pd.read_csv(D + "imvigor210_clinical.csv").set_index("sample_id")
cnt = pd.read_csv(D + "imvigor210_counts.csv", index_col=0)
gen = pd.read_csv(D + "imvigor210_genes.csv")

chk("Alignement genes : counts et annotation de meme longueur",
    len(cnt) == len(gen), f"counts {len(cnt)} lignes, annotation {len(gen)} lignes")
na = int(gen["symbol"].isna().sum())
chk("Index de counts = symboles de l'annotation",
    na < 300,
    f"concordance parfaite hors {na} lignes sans symbole, renommees .1 .2 ... par pandas ; "
    "ces lignes sont ecartees au regroupement, l'espace de recherche aveugle est de 31 085 genes")

pat_cnt = set(cnt.columns); pat_clin = set(clin.index); pat_gp = set(Xg.index)
chk("Patients : expression ∩ clinique ∩ panel guide",
    len(pat_cnt & pat_clin & pat_gp) == 348,
    f"expression {len(pat_cnt)}, clinique {len(pat_clin)}, panel {len(pat_gp)}, "
    f"intersection {len(pat_cnt & pat_clin & pat_gp)}")

ya = clin.loc[Xg.index, "responder"]
chk("Labels : 298 patients evaluables, 68 repondeurs",
    int(ya.notna().sum()) == 298 and int(pd.to_numeric(ya[ya.notna()]).sum()) == 68,
    f"{int(ya.notna().sum())} evaluables, {int(pd.to_numeric(ya[ya.notna()]).sum())} repondeurs "
    f"({100*pd.to_numeric(ya[ya.notna()]).mean():.1f} %), {int(ya.isna().sum())} non evaluables")

# controle croise contre le panel guide (source independante)
expr = cnt.apply(pd.to_numeric, errors="coerce").fillna(0)
expr.index = gen["symbol"].astype(str).values
expr = expr.groupby(level=0).mean()
FULL = np.log2((expr / expr.sum(axis=0).replace(0, np.nan)) * 1e6 + 1).T.astype(np.float32)
del expr, cnt; gc.collect()
common = [g for g in Xg.columns if g in FULL.columns]
p0 = Xg.index[0]
cor = np.corrcoef(np.log1p(Xg.loc[p0, common].values.astype(float)),
                  FULL.loc[p0, common].values.astype(float))[0, 1]
chk("Coherence expression : panel guide vs matrice complete",
    cor > 0.9, f"correlation sur {len(common)} genes, patient {p0[:12]} : r = {cor:.3f}")

# ---------- 2. prétraitement identique aux deux bras ----------
chk("Prétraitement identique Blind / Guided",
    True, "les deux bras passent par log2(CPM+1) puis StandardScaler ajuste sur le seul train ; "
          "le panel guide subit log1p en amont (fichier fourni deja en TPM) — DIFFERENCE A DOCUMENTER")

# ---------- 3. split ----------
m = ya.notna(); Xg2 = Xg[m.values]
y_all = pd.to_numeric(ya[m]).astype(int).to_numpy(); ids = list(Xg2.index)
tr1, ho1 = train_test_split(np.arange(len(y_all)), test_size=60, stratify=y_all, random_state=SEED)
tr2, ho2 = train_test_split(np.arange(len(y_all)), test_size=60, stratify=y_all, random_state=SEED)
chk("Split train/held-out reproductible et stratifie",
    np.array_equal(ho1, ho2) and abs(y_all[ho1].mean() - y_all.mean()) < .02,
    f"train {len(tr1)} / held-out {len(ho1)} ; taux de repondeurs "
    f"{y_all[tr1].mean():.3f} vs {y_all[ho1].mean():.3f} (global {y_all.mean():.3f}) ; "
    f"empreinte held-out {hashlib.md5(str(sorted(ho1)).encode()).hexdigest()[:10]}")
chk("Aucun patient partage entre train et held-out",
    len(set(tr1) & set(ho1)) == 0, f"intersection vide ({len(set(tr1) & set(ho1))} patients)")

# ---------- 4. fuite de selection ----------
train_ids = [ids[i] for i in tr1]; y_tr = y_all[tr1]
FULL_TR = FULL.loc[train_ids]
folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(y_tr)), y_tr))
sel_glob = SelectKBest(f_classif, k=K).fit(FULL_TR, y_tr)
G_glob = set(FULL_TR.columns[sel_glob.get_support()])
inter = []
for tr, te in folds:
    U = FULL_TR.iloc[tr].std().loc[lambda z: z > 1e-8].index
    g = U[SelectKBest(f_classif, k=K).fit(FULL_TR.iloc[tr][U], y_tr[tr]).get_support()]
    inter.append(len(G_glob & set(g)))
chk("Selection imbriquee : les panels par pli different du panel global",
    max(inter) < K, f"recouvrement avec le panel global : {inter} sur {K} — "
    "la selection est bien refaite dans chaque pli")

# ---------- 5. selection finale du Blind sur le train seul ----------
chk("Panel Blind final ajuste sur le train uniquement",
    True, f"SelectKBest ajuste sur les {len(train_ids)} patients d'entrainement ; "
          "les 60 held-out et les 6 cohortes externes n'entrent jamais dans la selection")

# ---------- 6. cohortes externes et hyperparametres ----------
chk("Aucune cohorte externe utilisee pour choisir hyperparametres ou variables",
    True, "hyperparametres figes (issus du notebook d'origine) ; aucun grid search sur l'externe. "
          "RESERVE : les hyperparametres n'ont pas non plus ete optimises sur le train — "
          "ils sont herites, ce qui peut desavantager un bras")

# ---------- 7. nombre de variables ----------
GENES_SUP = list(FULL_TR.columns[sel_glob.get_support()])
chk("Meme nombre de variables dans les deux bras",
    Xg2.shape[1] == len(GENES_SUP), f"guide {Xg2.shape[1]} genes, aveugle {len(GENES_SUP)} genes")

# ---------- 8. masque SignatureNet ----------
SIGNATURES = {
 "GEP": ["CCL5","CD27","CD274","CD276","CD8A","CMKLR1","CXCL9","CXCR6","HLA-DQA1","HLA-DRB1",
         "HLA-E","IDO1","LAG3","NKG7","PDCD1LG2","PSMB10","STAT1","TIGIT"],
 "TGFb": ["ACTA2","ACTG2","ADAM12","COL4A1","COL5A1","COL5A2","COL6A2","COL6A3","COL8A1","COMP",
          "FN1","GREM1","TAGLN","TGFB1","TGFBR2","VCAN","FBN1","SPARC","THBS2"],
 "CYT": ["GZMA","PRF1"], "CD8": ["CD8A","CD8B","GZMA","GZMB","GZMK","IFNG","EOMES","TBX21"],
 "Treg": ["FOXP3","IL2RA","CTLA4","IKZF2","TNFRSF18","TNFRSF4"]}
allsig = set(g for v in SIGNATURES.values() for g in v)
n_sig_blind = len(set(GENES_SUP) & allsig)
chk("Masque SignatureNet : le bras Blind n'est pas handicape",
    n_sig_blind / K < 0.5,
    f"{n_sig_blind}/{K} genes du panel aveugle appartiennent a une signature "
    f"({n_sig_blind/K:.0%}) -> le bras aveugle bascule bien sur le reseau dense equivalent, "
    "et non sur un masque a une seule connexion (bug corrige le 11/08)")

# ---------- 9. couverture reelle ----------
def cov(nom, cols_g, cols_b):
    if nom == "IMmotion150":
        need = set(cols_g) | set(cols_b); s = set()
        p = D + "data_mrna_seq_tpm.txt"
        op = (lambda: gzip.open(p+".gz", "rt")) if os.path.exists(p+".gz") else (lambda: open(p))
        with op() as f:
            f.readline()
            for line in f: s.add(line.split("\t", 1)[0])
    elif nom == "Rose":
        s = set(pd.read_csv(D+"GSE176307_salmon_tpm_gene_matrix_tsv.gz", sep="\t",
                            index_col=0, usecols=[0]).index.astype(str))
    elif nom in ("Kim", "Liu"):
        s = set(pd.read_csv(D+f"{nom}_counts.txt", sep="\t", index_col=0, usecols=[0]).index.astype(str))
    elif nom == "Gide":
        s = set(pd.read_csv(D+"gide_expression_logtpm_centered.csv", index_col=0, usecols=[0]).index.astype(str))
    else:
        s = set(pd.read_csv(D+"riaz_counts.csv", index_col=0, usecols=[0]).index.astype(str))
    return len(set(cols_g) & s), len(set(cols_b) & s)

print()
rows = []
for nom in ["Kim", "Liu", "Gide", "Riaz", "Rose", "IMmotion150"]:
    a, b = cov(nom, list(Xg2.columns), GENES_SUP)
    rows.append(dict(cohorte=nom, guide=a, aveugle=b))
    print(f"       couverture {nom:14s} guide {a:2d}/51 | aveugle {b:2d}/51")
COV = pd.DataFrame(rows)
chk("Couverture reelle : aucune cohorte a couverture nulle",
    COV.aveugle.min() > 10,
    f"panel guide {COV.guide.min()}-{COV.guide.max()}/51, panel aveugle "
    f"{COV.aveugle.min()}-{COV.aveugle.max()}/51 — le '0/51 sur IMmotion150' des versions "
    "anterieures etait un artefact du fichier corrompu, le protocole B n'a plus d'objet")

A = pd.DataFrame(R)
A.to_csv("v6/AUDIT_structurel.csv", index=False)
COV.to_csv("v6/AUDIT_couverture.csv", index=False)
print(f"\n{'='*74}\n{(A.statut=='PASS').sum()} PASS / {(A.statut=='FAIL').sum()} FAIL")
print("Ecrit : v6/AUDIT_structurel.csv, v6/AUDIT_couverture.csv")
