# -*- coding: utf-8 -*-
"""
POURQUOI LE GUIDE TRANSFERE-T-IL MOINS BIEN VERS CERTAINES COHORTES ?
  1. AUC du panel guide sur les TROIS cohortes de melanome (Liu, Riaz, Gide)
  2. Les 5 signatures separement : correlation avec la reponse, par cohorte
  3. Changement de direction par rapport a IMvigor210
  4. Le TMB explique-t-il les erreurs la ou il est disponible ?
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
exec(open("_signet_block.py").read().split("class SigNet")[0])   # SIGNATURES, SIG_SIGNS, SN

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
XG_TR=FULL.loc[tid,GG].copy(); FULL_TR=FULL.loc[tid].copy(); del FULL; gc.collect()
LR=lambda C=.01: Pipeline([("s",StandardScaler()),("m",LogisticRegression(C=C,class_weight="balanced",max_iter=4000,random_state=SEED))])
mg=LR().fit(XG_TR,y_tr); mb=LR().fit(FULL_TR[GS],y_tr)
def align(E,c):
    A=pd.DataFrame(0.,index=E.index,columns=list(c)); sh=[x for x in c if x in E.columns]; A[sh]=E[sh]; return A
def l2c(E): return np.log2(E.div(E.sum(axis=1).replace(0,np.nan),axis=0)*1e6+1)
itrp=pd.read_csv(D+"ITRP_clinical.csv")
def tmb_of(nom,index):
    sub=itrp[itrp.cohort==nom].copy()
    sub["base"]=(sub.Sample_id.astype(str).str.replace(r"_T(_P)?$","",regex=True)
                 .str.replace(r"_[Pp]re$","",regex=True))
    sub=sub.drop_duplicates("base").set_index("base")
    return pd.Series({p:(sub.loc[p,"TMB"] if p in sub.index else np.nan) for p in index}).astype(float).to_numpy()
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
        Ee=l2c(E.loc[:,k.values].T.astype(float))
        return Ee, yy[k].astype(int).to_numpy(), (tmb_of(nom,Ee.index) if nom=="Liu" else None)
    if nom=="Gide":
        E=pd.read_csv(D+"gide_expression_logtpm_centered.csv",index_col=0).T
        Cl=pd.read_csv(D+"gide_clinical.csv"); Cl.index=Cl.iloc[:,0].astype(str); E.index=E.index.astype(str)
        cc=[x for x in E.index if x in Cl.index]
        yy=pd.to_numeric(Cl.loc[cc,"responder"],errors="coerce"); k=yy.notna()
        return E.loc[cc][k.values], yy[k].astype(int).to_numpy(), None
    if nom=="Riaz":
        E=pd.read_csv(D+"riaz_counts.csv",index_col=0).T; Cl=pd.read_csv(D+"riaz_clinical.csv")
        Cl.index=Cl["Sample"].astype(str).str.replace("_pre","",regex=False); E.index=E.index.astype(str)
        cc=[x for x in E.index if x in Cl.index]; E=E.loc[cc].astype(float)
        yy=pd.to_numeric(Cl.loc[cc,"responder"],errors="coerce"); k=yy.notna()
        Ee=l2c(E[k.values])
        return Ee, yy[k].astype(int).to_numpy(), tmb_of("Riaz",Ee.index)
    if nom=="Rose":
        tpm=pd.read_csv(D+"GSE176307_salmon_tpm_gene_matrix_tsv.gz",sep="\t",index_col=0)
        sub=itrp[itrp.cohort=="Rose"].set_index("Sample_id")
        cc=[x for x in tpm.columns if x in sub.index]
        E=np.log2(tpm[cc].T.astype(float)+1); E=E.loc[:,~E.columns.duplicated()]; del tpm; gc.collect()
        return E,(sub.loc[cc,"response_label"]=="R").astype(int).to_numpy(),sub.loc[cc,"TMB"].astype(float).to_numpy()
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
def score_sig(E,s):
    g=[x for x in SIGNATURES[s] if x in E.columns]
    if len(g)<2: return None
    Z=(E[g]-E[g].mean())/(E[g].std()+1e-9); return Z.mean(axis=1).values
def bauc(yv,pr,n=1500,seed=SEED):
    rs=np.random.RandomState(seed); yv=np.asarray(yv); a=[]
    for _ in range(n):
        i=rs.randint(0,len(yv),len(yv))
        if len(np.unique(yv[i]))<2: continue
        a.append(roc_auc_score(yv[i],pr[i]))
    return roc_auc_score(yv,pr),*np.percentile(a,[2.5,97.5])

CANC={"Rose":"vessie","Kim":"gastrique","Liu":"melanome","Gide":"melanome","Riaz":"melanome","IMmotion150":"rein"}
ref={s:(np.corrcoef(score_sig(FULL_TR,s),y_tr)[0,1] if score_sig(FULL_TR,s) is not None else np.nan) for s in SN}
print("1. AUC DU PANEL GUIDE PAR COHORTE, avec IC")
print("="*78)
rows=[]; sigrows=[]
for nom in ["Rose","Kim","Liu","Gide","Riaz","IMmotion150"]:
    E,ye,tm=charger(nom)
    E=E.loc[:,[c for c in E.columns if c in NEEDED or any(c in SIGNATURES[s] for s in SN)]]
    pg=mg.predict_proba(align(E,GG))[:,1]; pb=mb.predict_proba(align(E,GS))[:,1]
    a,lo,hi=bauc(ye,pg); ab,_,_=bauc(ye,pb)
    rows.append(dict(cohorte=nom,cancer=CANC[nom],n=len(ye),auc_guide=a,lo=lo,hi=hi,auc_aveugle=ab))
    print(f"  {nom:13s} {CANC[nom]:10s} n={len(ye):3d}  guide {a:.3f} [{lo:.3f},{hi:.3f}]  aveugle {ab:.3f}")
    d={"cohorte":nom,"cancer":CANC[nom]}
    for s in SN:
        v=score_sig(E,s)
        d[s]=np.corrcoef(v,ye)[0,1] if v is not None else np.nan
    d["signes_ok"]=int(np.nansum([np.sign(d[s])==np.sign(ref[s]) for s in SN]))
    # TMB : explique-t-il les erreurs du guide ?
    if tm is not None and (~np.isnan(tm)).sum()>25:
        k=~np.isnan(tm)
        d["auc_tmb"]=roc_auc_score(ye[k],np.log1p(tm[k]))
        err=(ye[k]-pg[k])                     # residu du modele guide
        d["r_tmb_residu"]=np.corrcoef(np.log1p(tm[k]),err)[0,1]
        d["n_tmb"]=int(k.sum())
    sigrows.append(d); del E; gc.collect()
A=pd.DataFrame(rows); A.to_csv(OUT+"AUDIT_auc_par_cohorte.csv",index=False)
S=pd.DataFrame(sigrows); S.to_csv(OUT+"AUDIT_signatures_par_cohorte.csv",index=False)
print("\n2. LES 5 SIGNATURES SEPAREMENT — correlation avec la reponse")
print("="*78)
print(f"  {'cohorte':13s} {'cancer':10s} " + " ".join(f"{s:>7s}" for s in SN) + "  signes OK")
print(f"  {'IMvigor210':13s} {'vessie':10s} " + " ".join(f"{ref[s]:+7.3f}" for s in SN) + "   (reference)")
for _,r in S.iterrows():
    print(f"  {r.cohorte:13s} {r.cancer:10s} " + " ".join(f"{r[s]:+7.3f}" for s in SN) + f"   {int(r.signes_ok)}/5")
print("\n3. LE TMB EXPLIQUE-T-IL LES ERREURS DU MODELE GUIDE ?")
print("="*78)
for _,r in S.iterrows():
    if "auc_tmb" in r and not pd.isna(r.get("auc_tmb",np.nan)):
        print(f"  {r.cohorte:13s} n={int(r.n_tmb):3d}  AUC TMB {r.auc_tmb:.3f}  |  "
              f"correlation TMB / residu du guide = {r.r_tmb_residu:+.3f}")
print("\nEcrit : AUDIT_auc_par_cohorte.csv, AUDIT_signatures_par_cohorte.csv")
