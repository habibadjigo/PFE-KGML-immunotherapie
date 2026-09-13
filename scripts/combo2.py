# -*- coding: utf-8 -*-
"""
TEST UNIQUE PRE-SPECIFIE
Hypothese : le TMB (mutations) et le panel guide (etat immunitaire) portent
des informations complementaires. Leur combinaison devrait donc transferer
mieux que le TMB seul sur des cohortes externes.
Un seul test, deux cohortes ou le TMB est disponible. Correction BH appliquee.
"""
import os, gc, gzip, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score
SEED,K,D,OUT=42,51,"./data_v5/","./v6/"
np.random.seed(SEED)
Xgf=pd.read_csv(D+"features_guided_panel.csv",index_col=0)
clin=pd.read_csv(D+"imvigor210_clinical.csv").set_index("sample_id")
ya=clin.loc[Xgf.index,"responder"]; m=ya.notna(); Xgf=Xgf[m.values]
y_all=pd.to_numeric(ya[m]).astype(int).to_numpy(); ids=list(Xgf.index)
cnt=pd.read_csv(D+"imvigor210_counts.csv",index_col=0); gen=pd.read_csv(D+"imvigor210_genes.csv")
e=cnt.apply(pd.to_numeric,errors="coerce").fillna(0); e.index=gen["symbol"].astype(str).values
e=e.groupby(level=0).mean(); del cnt,gen; gc.collect()
FULL=np.log2((e/e.sum(axis=0).replace(0,np.nan))*1e6+1).T.astype(np.float32)
del e; gc.collect(); FULL=FULL.loc[[i for i in ids if i in FULL.index]]
tr,_=train_test_split(np.arange(len(y_all)),test_size=60,stratify=y_all,random_state=SEED)
tid=[ids[i] for i in tr]; y_tr=y_all[tr]
U=FULL.loc[tid].std().loc[lambda s:s>1e-8].index.tolist()
GS=list(pd.Index(U)[SelectKBest(f_classif,k=K).fit(FULL.loc[tid,U],y_tr).get_support()])
GG=[g for g in Xgf.columns if g in FULL.columns and FULL[g].std()>1e-8]
NEEDED=set(GG)|set(GS)
tmb_tr=np.log1p(clin.loc[tid,"FMOne.mutation.burden.per.MB"]); tmb_tr=tmb_tr.fillna(tmb_tr.median())
XG=FULL.loc[tid,GG].copy(); del FULL; gc.collect()
LR=lambda C=.01: Pipeline([("s",StandardScaler()),("m",LogisticRegression(C=C,class_weight="balanced",max_iter=4000,random_state=SEED))])
# trois modeles entraines sur le MEME train
m_tmb=LR(1.).fit(tmb_tr.values.reshape(-1,1),y_tr)
m_gui=LR().fit(XG,y_tr)
Xcomb=np.column_stack([XG.values, tmb_tr.values])
m_com=LR().fit(Xcomb,y_tr)
print("3 modeles entraines : TMB seul | guide seul | guide + TMB\n")
def align(E,c):
    A=pd.DataFrame(0.,index=E.index,columns=list(c)); sh=[x for x in c if x in E.columns]; A[sh]=E[sh]; return A
def l2c(E): return np.log2(E.div(E.sum(axis=1).replace(0,np.nan),axis=0)*1e6+1)
itrp=pd.read_csv(D+"ITRP_clinical.csv")
def charger(nom):
    if nom=="Rose":
        tpm=pd.read_csv(D+"GSE176307_salmon_tpm_gene_matrix_tsv.gz",sep="\t",index_col=0)
        sub=itrp[itrp.cohort=="Rose"].set_index("Sample_id")
        cc=[x for x in tpm.columns if x in sub.index]
        E=np.log2(tpm[cc].T.astype(float)+1); E=E.loc[:,~E.columns.duplicated()]; del tpm; gc.collect()
        return E,(sub.loc[cc,"response_label"]=="R").astype(int).to_numpy(),sub.loc[cc,"TMB"].astype(float).to_numpy()
    if nom in ("Liu","Riaz"):
        if nom=="Liu":
            E=pd.read_csv(D+"Liu_counts.txt",sep="\t",index_col=0); E.columns=[x.strip() for x in E.columns]
            Cl=pd.read_csv(D+"Liu_clinic.txt",sep="\t"); Cl.columns=[x.strip() for x in Cl.columns]
            Cl["Pt"]=Cl["Pt"].astype(str).str.strip(); Cl=Cl.set_index("Pt")
            E=E.loc[:,~E.columns.duplicated()].groupby(level=0).mean()
            cc=[x for x in E.columns if x in Cl.index]; E=E[cc]
            yy=pd.to_numeric(Cl.loc[cc,"Response"],errors="coerce"); k=yy.notna()
            Ee=l2c(E.loc[:,k.values].T.astype(float)); yy=yy[k].astype(int)
        else:
            E=pd.read_csv(D+"riaz_counts.csv",index_col=0).T; Cl=pd.read_csv(D+"riaz_clinical.csv")
            Cl.index=Cl["Sample"].astype(str).str.replace("_pre","",regex=False)
            E.index=E.index.astype(str); cc=[x for x in E.index if x in Cl.index]; E=E.loc[cc].astype(float)
            yy=pd.to_numeric(Cl.loc[cc,"responder"],errors="coerce"); k=yy.notna()
            Ee=l2c(E[k.values]); yy=yy[k].astype(int)
        sub=itrp[itrp.cohort==nom].copy()
        # les identifiants ITRP portent un suffixe : Patient166_T, Pt1_Pre
        sub["base"]=(sub.Sample_id.astype(str)
                     .str.replace(r"_T(_P)?$","",regex=True)
                     .str.replace(r"_[Pp]re$","",regex=True))
        sub=sub.drop_duplicates("base").set_index("base")
        tm=pd.Series({p:(sub.loc[p,"TMB"] if p in sub.index else np.nan) for p in Ee.index})
        return Ee, yy.to_numpy(), tm.astype(float).to_numpy()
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
    return E.loc[cc],ick.loc[cc,"Responder"].astype(bool).astype(int).to_numpy(),ick.loc[cc,"TMB (nonsynonymous)"].astype(float).to_numpy()
def pboot(yv,pa,pb,n=3000,seed=SEED):
    rs=np.random.RandomState(seed); yv=np.asarray(yv)
    obs=roc_auc_score(yv,pa)-roc_auc_score(yv,pb); ds=[]
    for _ in range(n):
        i=rs.randint(0,len(yv),len(yv))
        if len(np.unique(yv[i]))<2: continue
        ds.append(roc_auc_score(yv[i],pa[i])-roc_auc_score(yv[i],pb[i]))
    ds=np.array(ds); lo,hi=np.percentile(ds,[2.5,97.5])
    return obs,lo,hi,max(2*min((ds<=0).mean(),(ds>=0).mean()),1/n)
print("="*82); print("TEST : combinaison guide + TMB  CONTRE  TMB seul"); print("="*82)
rows=[]
for nom in ["Rose","Liu","Riaz","IMmotion150"]:
    E,ye,tm=charger(nom); k=~np.isnan(tm)
    E2,y2,t2=E[k],ye[k],np.log1p(tm[k])
    A=align(E2,GG)
    p_t=m_tmb.predict_proba(t2.reshape(-1,1))[:,1]
    p_g=m_gui.predict_proba(A)[:,1]
    p_c=m_com.predict_proba(np.column_stack([A.values,t2]))[:,1]
    d,lo,hi,pv=pboot(y2,p_c,p_t)
    rows.append(dict(cohorte=nom,n=int(k.sum()),auc_tmb=roc_auc_score(y2,p_t),
        auc_guide=roc_auc_score(y2,p_g),auc_combo=roc_auc_score(y2,p_c),
        delta=d,lo=lo,hi=hi,p=pv))
    print(f"  {nom:13s} n={int(k.sum()):3d}   TMB {roc_auc_score(y2,p_t):.3f} | guide {roc_auc_score(y2,p_g):.3f} | "
          f"COMBO {roc_auc_score(y2,p_c):.3f}")
    print(f"  {'':13s} combo − TMB = {d:+.3f} [{lo:+.3f},{hi:+.3f}]  p={pv:.4f}")
    del E,E2; gc.collect()
T=pd.DataFrame(rows)
def bh(p):
    p=np.asarray(p,float); n=len(p); o=np.argsort(p); r=np.empty(n,int); r[o]=np.arange(1,n+1)
    q=p*n/r; qs=q[o][::-1]; qs=np.minimum.accumulate(qs); q[o[::-1]]=qs; return np.minimum(q,1.)
T["q_BH"]=bh(T.p.values)
se=(T.hi-T.lo)/3.92; w=1/se**2
pool=(w*T.delta).sum()/w.sum(); s=np.sqrt(1/w.sum())
print(f"\n  Poole sur {len(T)} cohortes : {pool:+.3f} [{pool-1.96*s:+.3f} ; {pool+1.96*s:+.3f}]  "
      f"p={2*stats.norm.sf(abs(pool/s)):.4f}")
print(f"\n  Apres Benjamini-Hochberg : q = {', '.join(f'{q:.3f}' for q in T.q_BH)}")
T.to_csv(OUT+"AUDIT_combo_tmb.csv",index=False)
print("\nEcrit : v6/AUDIT_combo_tmb.csv")
