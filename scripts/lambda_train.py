# -*- coding: utf-8 -*-
"""Balayage lambda avec le controle prior vrai vs prior permute vs prior nul : prior vrai vs prior permute vs prior nul."""
import os, gc, gzip, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score
SEED,K,D,OUT=42,51,"./data_v5/","./v6/"
np.random.seed(SEED); torch.manual_seed(SEED)
exec(open("_signet_block.py").read().split("class SigNet")[0])
Xg=pd.read_csv(D+"features_guided_panel.csv",index_col=0)
clin=pd.read_csv(D+"imvigor210_clinical.csv").set_index("sample_id")
ya=clin.loc[Xg.index,"responder"]; m=ya.notna(); Xg=Xg[m.values]
Xg=Xg.loc[:,(Xg.std()>1e-8)&Xg.notna().all()]
y_all=pd.to_numeric(ya[m]).astype(int).to_numpy(); ids=list(Xg.index)
cnt=pd.read_csv(D+"imvigor210_counts.csv",index_col=0); gen=pd.read_csv(D+"imvigor210_genes.csv")
e=cnt.apply(pd.to_numeric,errors="coerce").fillna(0); e.index=gen["symbol"].astype(str).values
e=e.groupby(level=0).mean(); del cnt,gen; gc.collect()
FULL=np.log2((e/e.sum(axis=0).replace(0,np.nan))*1e6+1).T.astype(np.float32); del e; gc.collect()
FULL=FULL.loc[[i for i in ids if i in FULL.index]]
tr_i,_=train_test_split(np.arange(len(y_all)),test_size=60,stratify=y_all,random_state=SEED)
train_ids=[ids[i] for i in tr_i]; y_tr=y_all[tr_i]
U=FULL.loc[train_ids].std().loc[lambda s:s>1e-8].index.tolist()
GS=list(pd.Index(U)[SelectKBest(f_classif,k=K).fit(FULL.loc[train_ids,U],y_tr).get_support()])
GUI=[g for g in Xg.columns if g in FULL.columns]; NEEDED=set(GUI)|set(GS)
MASK=np.zeros((len(GUI),len(SN)),dtype=np.float32)
for j,s in enumerate(SN):
    for g in SIGNATURES[s]:
        if g in GUI: MASK[GUI.index(g),j]=1.
SIGNS=np.array([SIG_SIGNS[s] for s in SN],dtype=np.float32)
W=(MASK@SIGNS).astype(np.float32); W/= (np.abs(W).max()+1e-9)
def align(E,c):
    A=pd.DataFrame(0.,index=E.index,columns=list(c)); sh=[x for x in c if x in E.columns]; A[sh]=E[sh]; return A
def l2c(E): return np.log2(E.div(E.sum(axis=1).replace(0,np.nan),axis=0)*1e6+1)
def charger(nom):
    if nom in ("Kim","Liu"):
        suf="_RNA" if nom=="Kim" else None
        E=pd.read_csv(D+f"{nom}_counts.txt",sep="\t",index_col=0); E.columns=[x.strip() for x in E.columns]
        Cl=pd.read_csv(D+f"{nom}_clinic.txt",sep="\t"); Cl.columns=[x.strip() for x in Cl.columns]
        Cl["Pt"]=Cl["Pt"].astype(str).str.strip(); Cl=Cl.set_index("Pt")
        if suf: E=E.rename(columns={x:(x[:-len(suf)] if x.endswith(suf) else x) for x in E.columns})
        E=E.loc[:,~E.columns.duplicated()].groupby(level=0).mean()
        cc=[x for x in E.columns if x in Cl.index]; E=E[cc]
        yy=pd.to_numeric(Cl.loc[cc,"Response"],errors="coerce"); k=yy.notna()
        return l2c(E.loc[:,k.values].T.astype(float)), yy[k].astype(int).to_numpy()
    if nom=="Gide":
        E=pd.read_csv(D+"gide_expression_logtpm_centered.csv",index_col=0).T
        Cl=pd.read_csv(D+"gide_clinical.csv"); Cl.index=Cl.iloc[:,0].astype(str); E.index=E.index.astype(str)
        cc=[x for x in E.index if x in Cl.index]; yy=pd.to_numeric(Cl.loc[cc,"responder"],errors="coerce"); k=yy.notna()
        return E.loc[cc][k.values], yy[k].astype(int).to_numpy()
    if nom=="Riaz":
        E=pd.read_csv(D+"riaz_counts.csv",index_col=0).T; Cl=pd.read_csv(D+"riaz_clinical.csv")
        Cl.index=Cl["Sample"].astype(str).str.replace("_pre","",regex=False); E.index=E.index.astype(str)
        cc=[x for x in E.index if x in Cl.index]; E=E.loc[cc].astype(float)
        yy=pd.to_numeric(Cl.loc[cc,"responder"],errors="coerce"); k=yy.notna()
        return l2c(E[k.values]), yy[k].astype(int).to_numpy()
    if nom=="Rose":
        tpm=pd.read_csv(D+"GSE176307_salmon_tpm_gene_matrix_tsv.gz",sep="\t",index_col=0)
        itrp=pd.read_csv(D+"ITRP_clinical.csv"); rose=itrp[itrp.cohort=="Rose"].set_index("Sample_id")
        cc=[x for x in tpm.columns if x in rose.index]
        E=np.log2(tpm[cc].T.astype(float)+1); E=E.loc[:,~E.columns.duplicated()]
        return E,(rose.loc[cc,"response_label"]=="R").astype(int).to_numpy()
    rows=[]; p=D+"data_mrna_seq_tpm.txt"
    op=(lambda: gzip.open(p+".gz","rt")) if os.path.exists(p+".gz") else (lambda: open(p))
    with op() as f:
        hdr=f.readline().rstrip("\n").split("\t")
        for line in f:
            if line.split("\t",1)[0] in NEEDED: rows.append(line.rstrip("\n").split("\t"))
    E=pd.DataFrame(rows,columns=hdr).set_index("Hugo_Symbol").apply(pd.to_numeric,errors="coerce")
    E=E[~E.index.duplicated()]; E=np.log2(E.T.astype(float)+1)
    ick=pd.read_csv(D+"rcc_iatlas_immotion150_2018_clinical_data.tsv",sep="\t")
    ick=ick[(ick["ICI Drug"]=="Atezolizumab")&ick["Responder"].notna()].set_index("Sample ID")
    cc=[x for x in E.index if x in ick.index]
    return E.loc[cc], ick.loc[cc,"Responder"].astype(bool).astype(int).to_numpy()
COH={n:charger(n) for n in ["Kim","Liu","Gide","Riaz","Rose","IMmotion150"]}
COH={k:(v[0].loc[:,[c for c in v[0].columns if c in NEEDED]],v[1]) for k,v in COH.items()}
def fit(w0,lam,seed=SEED):
    torch.manual_seed(seed)
    X=FULL.loc[train_ids,GUI].to_numpy(dtype=float); sc=StandardScaler().fit(X)
    Z=torch.tensor(sc.transform(X),dtype=torch.float32)
    yt=torch.tensor(y_tr.astype(float),dtype=torch.float32)
    pw=torch.tensor([(yt==0).sum()/max(float((yt==1).sum()),1.)])
    lf=nn.BCEWithLogitsLoss(pos_weight=pw); mdl=nn.Linear(Z.shape[1],1)
    w0t=torch.tensor(w0); opt=torch.optim.Adam(mdl.parameters(),lr=.02,weight_decay=0.)
    for _ in range(400):
        opt.zero_grad()
        (lf(mdl(Z).squeeze(1),yt)+lam*((mdl.weight.view(-1)-w0t)**2).sum()).backward(); opt.step()
    def pred(E):
        A=align(E,GUI).to_numpy(dtype=float)
        with torch.no_grad(): return torch.sigmoid(mdl(torch.tensor(sc.transform(A),dtype=torch.float32)).squeeze(1)).numpy()
    return np.mean([roc_auc_score(ye,pred(E)) for E,ye in COH.values()])

# ---- lambda choisi PAR VALIDATION CROISEE SUR LE TRAIN UNIQUEMENT ----
from sklearn.model_selection import StratifiedKFold
def fit_pred(w0, lam, Xtr, ytr, Xte, seed=SEED):
    torch.manual_seed(seed)
    sc = StandardScaler().fit(Xtr); Z = torch.tensor(sc.transform(Xtr), dtype=torch.float32)
    yt = torch.tensor(np.asarray(ytr, float), dtype=torch.float32)
    pw = torch.tensor([(yt==0).sum()/max(float((yt==1).sum()),1.)])
    lf = nn.BCEWithLogitsLoss(pos_weight=pw); mdl = nn.Linear(Z.shape[1],1)
    w0t = torch.tensor(w0); opt = torch.optim.Adam(mdl.parameters(), lr=.02, weight_decay=0.)
    for _ in range(400):
        opt.zero_grad()
        (lf(mdl(Z).squeeze(1), yt) + lam*((mdl.weight.view(-1)-w0t)**2).sum()).backward(); opt.step()
    with torch.no_grad():
        return torch.sigmoid(mdl(torch.tensor(sc.transform(Xte), dtype=torch.float32)).squeeze(1)).numpy()

Xtr_all = FULL.loc[train_ids, GUI].to_numpy(dtype=float)
LAM = [0., 0.001, 0.01, 0.03, 0.1, 0.3, 1., 3., 10., 100.]
print("Choix de lambda par CV 5 plis SUR LE TRAIN UNIQUEMENT (aucune cohorte externe)")
best, oofs = None, {}
for lam in LAM:
    oof = np.zeros(len(y_tr))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xtr_all, y_tr):
        oof[te] = fit_pred(W, lam, Xtr_all[tr], y_tr[tr], Xtr_all[te])
    a = roc_auc_score(y_tr, oof); oofs[lam] = a
    print(f"  lambda={lam:<7g} AUC interne hors pli = {a:.3f}")
    if best is None or a > oofs[best]: best = lam
print(f"\n  -> lambda retenu : {best} (AUC interne {oofs[best]:.3f})")

def ext(w0, lam):
    def pred(E):
        A = align(E, GUI).to_numpy(dtype=float)
        return fit_pred(w0, lam, Xtr_all, y_tr, A)
    return np.mean([roc_auc_score(ye, pred(E)) for E, ye in COH.values()])

rng = np.random.default_rng(SEED); PERM = [rng.permutation(W) for _ in range(3)]
av = ext(W, best); an = ext(np.zeros_like(W), best); ap = np.mean([ext(p, best) for p in PERM])
print(f"\n  AUC externe moyenne au lambda retenu ({best}) :")
print(f"    prior biologique : {av:.3f}")
print(f"    prior nul        : {an:.3f}")
print(f"    prior permute    : {ap:.3f}")
pd.DataFrame([dict(lambda_retenu=best, auc_interne_oof=oofs[best], auc_ext_prior_vrai=av,
                   auc_ext_prior_nul=an, auc_ext_prior_permute=ap)]).to_csv(OUT+"AUDIT_lambda_train.csv", index=False)
pd.DataFrame([dict(lam=k, auc_interne_oof=v) for k, v in oofs.items()]).to_csv(OUT+"AUDIT_lambda_grille_train.csv", index=False)
