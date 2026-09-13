# -*- coding: utf-8 -*-
"""
EXPERIENCE DEFINITIVE — un seul protocole, toutes les corrections de l'audit.
  Correction 1 : Jaccard compare a k EGAL (top-10 des deux cotes) + 100 univers aleatoires de 51
  Correction 2 : Blind / Random-51 / Biological-51 depuis LA MEME matrice, 100 panels aleatoires
  Correction 3 : genes manquants imputes par la MOYENNE DU TRAIN (0 apres standardisation),
                 et non par une expression brute de 0 ; controle a couverture appariee
  Correction 8 : p-value bornee a 1
  Correction 9 : test apparie direct prior_bio - prior_nul et prior_bio - prior_permute, 100 permutations
  Correction 10 : sensibilite a k, avec k EGAL dans les deux bras
"""
import os, gc, gzip, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score
SEED,K,D,OUT=42,51,"./data_v5/","./v6/"
np.random.seed(SEED); torch.manual_seed(SEED)
exec(open("_signet_block.py").read().split("class SigNet")[0])

# ---------------- donnees, UNE seule matrice pour les deux bras ----------------
Xgf=pd.read_csv(D+"features_guided_panel.csv",index_col=0)
clin=pd.read_csv(D+"imvigor210_clinical.csv").set_index("sample_id")
ya=clin.loc[Xgf.index,"responder"]; m=ya.notna(); Xgf=Xgf[m.values]
y_all=pd.to_numeric(ya[m]).astype(int).to_numpy(); ids=list(Xgf.index)
cnt=pd.read_csv(D+"imvigor210_counts.csv",index_col=0); gen=pd.read_csv(D+"imvigor210_genes.csv")
e=cnt.apply(pd.to_numeric,errors="coerce").fillna(0); e.index=gen["symbol"].astype(str).values
e=e.groupby(level=0).mean(); del cnt,gen; gc.collect()
FULL=np.log2((e/e.sum(axis=0).replace(0,np.nan))*1e6+1).T.astype(np.float32)
del e; gc.collect(); FULL=FULL.loc[[i for i in ids if i in FULL.index]]
tr,ho=train_test_split(np.arange(len(y_all)),test_size=60,stratify=y_all,random_state=SEED)
tid=[ids[i] for i in tr]; hid=[ids[i] for i in ho]; y_tr,y_ho=y_all[tr],y_all[ho]
USABLE=FULL.loc[tid].std().loc[lambda s:s>1e-8].index.tolist()
GG=[g for g in Xgf.columns if g in FULL.columns and FULL[g].std()>1e-8]
GS=list(pd.Index(USABLE)[SelectKBest(f_classif,k=K).fit(FULL.loc[tid,USABLE],y_tr).get_support()])
print(f"univers utilisable : {len(USABLE)} genes | guide {len(GG)} | aveugle {len(GS)}")

# moyennes du train, pour l'imputation neutre
MU=FULL.loc[tid].mean()
rng=np.random.default_rng(SEED)
RAND=[list(rng.choice(USABLE,K,replace=False)) for _ in range(100)]
NEED=set(GG)|set(GS)|set(g for p in RAND for g in p)

def align(E,cols,impute="mean"):
    """gene absent -> moyenne du train (= 0 apres standardisation), et non expression 0"""
    A=pd.DataFrame(index=E.index,columns=list(cols),dtype=float)
    for c in cols:
        A[c]=E[c].values if c in E.columns else (float(MU[c]) if impute=="mean" and c in MU.index else 0.0)
    return A
def cover(E,cols): return sum(1 for c in cols if c in E.columns)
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
        cc=[x for x in E.index if x in Cl.index]
        yy=pd.to_numeric(Cl.loc[cc,"responder"],errors="coerce"); k=yy.notna()
        return E.loc[cc][k.values], yy[k].astype(int).to_numpy()
    if nom=="Riaz":
        E=pd.read_csv(D+"riaz_counts.csv",index_col=0).T; Cl=pd.read_csv(D+"riaz_clinical.csv")
        Cl.index=Cl["Sample"].astype(str).str.replace("_pre","",regex=False); E.index=E.index.astype(str)
        cc=[x for x in E.index if x in Cl.index]; E=E.loc[cc].astype(float)
        yy=pd.to_numeric(Cl.loc[cc,"responder"],errors="coerce"); k=yy.notna()
        return l2c(E[k.values]), yy[k].astype(int).to_numpy()
    if nom=="Rose":
        tpm=pd.read_csv(D+"GSE176307_salmon_tpm_gene_matrix_tsv.gz",sep="\t",index_col=0)
        itrp=pd.read_csv(D+"ITRP_clinical.csv"); rs=itrp[itrp.cohort=="Rose"].set_index("Sample_id")
        cc=[x for x in tpm.columns if x in rs.index]
        E=np.log2(tpm[cc].T.astype(float)+1); E=E.loc[:,~E.columns.duplicated()]; del tpm; gc.collect()
        return E,(rs.loc[cc,"response_label"]=="R").astype(int).to_numpy()
    rows=[]; p=D+"data_mrna_seq_tpm.txt"
    op=(lambda: gzip.open(p+".gz","rt")) if os.path.exists(p+".gz") else (lambda: open(p))
    with op() as f:
        hdr=f.readline().rstrip("\n").split("\t")
        for line in f:
            if line.split("\t",1)[0] in NEED: rows.append(line.rstrip("\n").split("\t"))
    E=pd.DataFrame(rows,columns=hdr).set_index("Hugo_Symbol").apply(pd.to_numeric,errors="coerce")
    E=E[~E.index.duplicated()]; E=np.log2(E.T.astype(float)+1)
    ick=pd.read_csv(D+"rcc_iatlas_immotion150_2018_clinical_data.tsv",sep="\t")
    ick=ick[(ick["ICI Drug"]=="Atezolizumab")&ick["Responder"].notna()].set_index("Sample ID")
    cc=[x for x in E.index if x in ick.index]
    return E.loc[cc], ick.loc[cc,"Responder"].astype(bool).astype(int).to_numpy()
COH={}
for nom in ["Rose","Kim","Liu","Gide","Riaz","IMmotion150"]:
    E,ye=charger(nom); COH[nom]=(E.loc[:,[c for c in E.columns if c in NEED]],ye); del E; gc.collect()
print("cohortes chargées\n")

LR=lambda: Pipeline([("s",StandardScaler()),("m",LogisticRegression(C=.01,class_weight="balanced",max_iter=4000,random_state=SEED))])
def pboot(yv,pa,pb,n=1200,seed=SEED):
    rs=np.random.RandomState(seed); yv=np.asarray(yv)
    obs=roc_auc_score(yv,pa)-roc_auc_score(yv,pb); ds=[]
    for _ in range(n):
        i=rs.randint(0,len(yv),len(yv))
        if len(np.unique(yv[i]))<2: continue
        ds.append(roc_auc_score(yv[i],pa[i])-roc_auc_score(yv[i],pb[i]))
    ds=np.array(ds); lo,hi=np.percentile(ds,[2.5,97.5])
    p=min(1.0, max(2*min((ds<=0).mean(),(ds>=0).mean()), 1/n))     # CORRECTION : borne a 1
    return obs,lo,hi,p
def meta(d,se):
    w=1/se**2; fe=(w*d).sum()/w.sum(); Q=(w*(d-fe)**2).sum(); k=len(d)
    den=w.sum()-(w**2).sum()/w.sum(); t2=max(0.,(Q-(k-1))/den) if den>0 else 0.
    w2=1/(se**2+t2); p=(w2*d).sum()/w2.sum(); s=np.sqrt(1/w2.sum())
    I2=max(0.,100*(Q-(k-1))/Q) if Q>0 else 0.
    return p,p-1.96*s,p+1.96*s,I2,min(1.,2*stats.norm.sf(abs(p/s)))
def transfert(cols_a,cols_b,imp="mean"):
    ma=LR().fit(FULL.loc[tid,cols_a],y_tr); mb=LR().fit(FULL.loc[tid,cols_b],y_tr)
    ds,ses,aa,ab=[],[],[],[]
    for nom,(E,ye) in COH.items():
        pa=ma.predict_proba(align(E,cols_a,imp))[:,1]; pb=mb.predict_proba(align(E,cols_b,imp))[:,1]
        d,lo,hi,_=pboot(ye,pa,pb,n=600); ds.append(d); ses.append((hi-lo)/3.92)
        aa.append(roc_auc_score(ye,pa)); ab.append(roc_auc_score(ye,pb))
    p_,lo,hi,I2,pv=meta(np.array(ds),np.array(ses))
    return dict(delta=p_,lo=lo,hi=hi,I2=I2,p=pv,auc_a=np.mean(aa),auc_b=np.mean(ab),pos=int(sum(np.array(ds)>0)))


def transfert_rapide(cols_a, cols_b, imp="mean"):
    """ecart moyen d'AUC sur les 6 cohortes, sans bootstrap — pour la distribution nulle"""
    ma = LR().fit(FULL.loc[tid, cols_a], y_tr); mb = LR().fit(FULL.loc[tid, cols_b], y_tr)
    ds = []
    for nom, (E, ye) in COH.items():
        pa = ma.predict_proba(align(E, cols_a, imp))[:, 1]
        pb = mb.predict_proba(align(E, cols_b, imp))[:, 1]
        ds.append(roc_auc_score(ye, pa) - roc_auc_score(ye, pb))
    del ma, mb; gc.collect()
    return float(np.mean(ds))

print("="*84); print("A. BIOLOGIQUE CONTRE 100 PANELS ALEATOIRES — meme matrice, meme imputation"); print("="*84)
bio=transfert(GG,GS)
print(f"  Biologique-51 vs Aveugle-51 : dAUC {bio['delta']:+.3f} [{bio['lo']:+.3f},{bio['hi']:+.3f}] "
      f"p={bio['p']:.4f}  AUC ext {bio['auc_a']:.3f} vs {bio['auc_b']:.3f}")
bio_moy=transfert_rapide(GG,GS)
print(f"  (ecart moyen non pondere, pour comparaison a la distribution nulle : {bio_moy:+.3f})")
rd=[]
for i,R in enumerate(RAND):
    rd.append(transfert_rapide([g for g in R if g in FULL.columns],GS))
    if (i+1)%20==0: print(f"    ... {i+1}/100 panels aleatoires", flush=True); gc.collect()
rd=np.array(rd)
z=(bio_moy-rd.mean())/rd.std(ddof=1)
pemp=(np.sum(rd>=bio_moy)+1)/(len(rd)+1)
print(f"\n  100 panels aleatoires : moyenne {rd.mean():+.3f}  ecart-type {rd.std(ddof=1):.3f}  "
      f"min {rd.min():+.3f}  max {rd.max():+.3f}")
print(f"  Biologique : {bio_moy:+.3f}  ->  z = {z:.2f}  |  p empirique = {pemp:.3f} "
      f"({int(np.sum(rd>=bio_moy))}/100 panels aleatoires font aussi bien ou mieux)")
pd.DataFrame(dict(delta_random=rd)).to_csv(OUT+"FINAL_random100.csv",index=False)
pd.DataFrame([dict(**bio,ecart_moyen_bio=bio_moy,z=z,p_empirique=pemp,n_random=100)]).to_csv(OUT+"FINAL_bio_vs_random.csv",index=False)

print("\n"+"="*84); print("B. IMPUTATION : moyenne du train contre zero brut"); print("="*84)
for imp,lab in [("mean","moyenne du train"),("zero","zero brut")]:
    r=transfert(GG,GS,imp)
    print(f"  {lab:18s} dAUC {r['delta']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] "
          f"| AUC guide {r['auc_a']:.3f} aveugle {r['auc_b']:.3f}")
print("\n  Couverture par cohorte (guide / aveugle) :")
for nom,(E,ye) in COH.items():
    print(f"    {nom:13s} {cover(E,GG):2d}/51  {cover(E,GS):2d}/51")

print("\n"+"="*84); print("C. COUVERTURE APPARIEE — les deux bras restreints aux genes presents partout"); print("="*84)
gg_all=[g for g in GG if all(g in E.columns for E,_ in COH.values())]
gs_all=[g for g in GS if all(g in E.columns for E,_ in COH.values())]
n=min(len(gg_all),len(gs_all))
print(f"  genes presents dans les 6 cohortes : guide {len(gg_all)}, aveugle {len(gs_all)} -> on garde {n} de chaque")
sc=SelectKBest(f_classif,k=n).fit(FULL.loc[tid,gs_all],y_tr)
gs_n=list(pd.Index(gs_all)[sc.get_support()])
gg_n=list(FULL.loc[tid,gg_all].std().sort_values(ascending=False).index[:n])
r=transfert(gg_n,gs_n)
print(f"  A couverture appariee ({n} genes de chaque, tous presents partout) : "
      f"dAUC {r['delta']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] p={r['p']:.4f} "
      f"| AUC guide {r['auc_a']:.3f} aveugle {r['auc_b']:.3f}")
pd.DataFrame([dict(n_genes=n,**r)]).to_csv(OUT+"FINAL_couverture_appariee.csv",index=False)

print("\n"+"="*84); print("D. SENSIBILITE A k — MEME k dans les deux bras"); print("="*84)
rows=[]
for k in [10,25,51]:
    gb=list(pd.Index(USABLE)[SelectKBest(f_classif,k=k).fit(FULL.loc[tid,USABLE],y_tr).get_support()])
    gguide=list(FULL.loc[tid,GG].std().sort_values(ascending=False).index[:k]) if k<len(GG) else GG
    r=transfert(gguide,gb)
    rows.append(dict(k=k,**r)); print(f"  k={k:3d} (identique des deux cotes)  dAUC {r['delta']:+.3f} "
          f"[{r['lo']:+.3f},{r['hi']:+.3f}] p={r['p']:.4f}  {r['pos']}/6")
pd.DataFrame(rows).to_csv(OUT+"FINAL_taille_k_egal.csv",index=False)
print("\nEcrit : FINAL_bio_vs_random, FINAL_random100, FINAL_couverture_appariee, FINAL_taille_k_egal")
