# -*- coding: utf-8 -*-
"""
VERIFICATIONS FINALES
  1. Sensibilite a la taille du panel (k choisi SANS regarder l'externe)
  2. Calibration : courbe + score de Brier, sur le held-out scelle
  3. Analyse d'erreur : faux positifs / faux negatifs, par cohorte et par signature
  4. Domain shift : distance entre cohortes, effet cancer / cohorte / plateforme
"""
import os, gc, gzip, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score, confusion_matrix
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA
SEED,D,OUT=42,"./data_v5/","./v6/"
np.random.seed(SEED)
exec(open("_signet_block.py").read().split("class SigNet")[0])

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
U=FULL.loc[tid].std().loc[lambda s:s>1e-8].index.tolist()
GG=[g for g in Xgf.columns if g in FULL.columns and FULL[g].std()>1e-8]
sel51=SelectKBest(f_classif,k=51).fit(FULL.loc[tid,U],y_tr)
GS51=list(pd.Index(U)[sel51.get_support()])
LR=lambda C=.01: Pipeline([("s",StandardScaler()),("m",LogisticRegression(C=C,class_weight="balanced",max_iter=4000,random_state=SEED))])
def align(E,c):
    A=pd.DataFrame(0.,index=E.index,columns=list(c)); sh=[x for x in c if x in E.columns]; A[sh]=E[sh]; return A
def l2c(E): return np.log2(E.div(E.sum(axis=1).replace(0,np.nan),axis=0)*1e6+1)
def charger(nom,NEED):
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
def pboot(yv,pa,pb,n=800,seed=SEED):
    rs=np.random.RandomState(seed); yv=np.asarray(yv)
    obs=roc_auc_score(yv,pa)-roc_auc_score(yv,pb); ds=[]
    for _ in range(n):
        i=rs.randint(0,len(yv),len(yv))
        if len(np.unique(yv[i]))<2: continue
        ds.append(roc_auc_score(yv[i],pa[i])-roc_auc_score(yv[i],pb[i]))
    ds=np.array(ds); lo,hi=np.percentile(ds,[2.5,97.5])
    return obs,lo,hi,max(2*min((ds<=0).mean(),(ds>=0).mean()),1/n)
def meta(d,se):
    w=1/se**2; fe=(w*d).sum()/w.sum(); Q=(w*(d-fe)**2).sum(); k=len(d)
    den=w.sum()-(w**2).sum()/w.sum(); t2=max(0.,(Q-(k-1))/den) if den>0 else 0.
    w2=1/(se**2+t2); p=(w2*d).sum()/w2.sum(); s=np.sqrt(1/w2.sum())
    I2=max(0.,100*(Q-(k-1))/Q) if Q>0 else 0.
    return p,p-1.96*s,p+1.96*s,I2,2*stats.norm.sf(abs(p/s))

# --------- panels a evaluer, tailles variables, choisies SANS l'externe ---------
KS=[10,25,51,100,200]
PAN={}
for k in KS:
    s=SelectKBest(f_classif,k=k).fit(FULL.loc[tid,U],y_tr)
    PAN[("aveugle",k)]=list(pd.Index(U)[s.get_support()])
    if k<=len(GG):
        # sous-ensemble guide : les k genes de plus forte variance DANS LE TRAIN (pas de label)
        v=FULL.loc[tid,GG].std().sort_values(ascending=False)
        PAN[("guide",k)]=list(v.index[:k])
    else:
        PAN[("guide",k)]=GG
NEED=set(GG)|set(g for v in PAN.values() for g in v)
COH={}
for nom in ["Rose","Kim","Liu","Gide","Riaz","IMmotion150"]:
    E,ye=charger(nom,NEED); COH[nom]=(E.loc[:,[c for c in E.columns if c in NEED]],ye)
    del E; gc.collect()
print("cohortes chargées\n")

print("="*80); print("1. SENSIBILITE A LA TAILLE DU PANEL"); print("="*80)
print("  k choisi sur le train uniquement ; l'externe n'intervient jamais dans le choix.\n")
rows=[]
for k in KS:
    gcols,bcols=PAN[("guide",k)],PAN[("aveugle",k)]
    mg=LR().fit(FULL.loc[tid,gcols],y_tr); mb=LR().fit(FULL.loc[tid,bcols],y_tr)
    ds,ses,ag,ab=[],[],[],[]
    for nom,(E,ye) in COH.items():
        pg=mg.predict_proba(align(E,gcols))[:,1]; pb=mb.predict_proba(align(E,bcols))[:,1]
        d,lo,hi,_=pboot(ye,pg,pb); ds.append(d); ses.append((hi-lo)/3.92)
        ag.append(roc_auc_score(ye,pg)); ab.append(roc_auc_score(ye,pb))
    p_,lo,hi,I2,pv=meta(np.array(ds),np.array(ses))
    rows.append(dict(k=k,delta=p_,lo=lo,hi=hi,I2=I2,p=pv,pos=int(sum(np.array(ds)>0)),
                     auc_guide=np.mean(ag),auc_aveugle=np.mean(ab)))
    print(f"  k={k:3d}  dAUC = {p_:+.3f} [{lo:+.3f},{hi:+.3f}] p={pv:.4f}  {int(sum(np.array(ds)>0))}/6  "
          f"| AUC ext guide {np.mean(ag):.3f} aveugle {np.mean(ab):.3f}")
PK=pd.DataFrame(rows); PK.to_csv(OUT+"CHECK_taille_panel.csv",index=False)
print(f"\n  Conclusion robuste a la taille ? guide devant pour {(PK.delta>0).sum()}/{len(PK)} valeurs de k")

print("\n"+"="*80); print("2. CALIBRATION sur le held-out scelle (60 patients)"); print("="*80)
mg=LR().fit(FULL.loc[tid,GG],y_tr); mb=LR().fit(FULL.loc[tid,GS51],y_tr)
cal=[]
for lab,mm,cols in [("guide",mg,GG),("aveugle",mb,GS51)]:
    p=mm.predict_proba(FULL.loc[hid,cols])[:,1]
    br=brier_score_loss(y_ho,p)
    # Brier du modele nul (prevalence du train)
    br0=brier_score_loss(y_ho,np.full(len(y_ho),y_tr.mean()))
    fr,mp=calibration_curve(y_ho,p,n_bins=5,strategy="quantile")
    cal.append(dict(bras=lab,brier=br,brier_reference=br0,skill=1-br/br0,
                    auc=roc_auc_score(y_ho,p),ap=average_precision_score(y_ho,p),
                    pred_moy=p.mean(),obs=y_ho.mean()))
    print(f"  {lab:8s} Brier {br:.4f} (reference prevalence {br0:.4f}, skill {1-br/br0:+.3f})  "
          f"| prediction moyenne {p.mean():.3f} contre {y_ho.mean():.3f} observe")
    print(f"           courbe : " + "  ".join(f"{a:.2f}->{b:.2f}" for a,b in zip(mp,fr)))
    np.save(OUT+f"CHECK_calib_{lab}.npy",np.vstack([mp,fr]))
pd.DataFrame(cal).to_csv(OUT+"CHECK_calibration.csv",index=False)

print("\n"+"="*80); print("3. ANALYSE D'ERREUR (seuil = prevalence du train)"); print("="*80)
seuil=float(np.quantile(mg.predict_proba(FULL.loc[tid,GG])[:,1],1-y_tr.mean()))
print(f"  seuil defini sur le train : {seuil:.3f}\n")
err=[]
for nom,(E,ye) in COH.items():
    pg=mg.predict_proba(align(E,GG))[:,1]
    pred=(pg>=seuil).astype(int)
    tn,fp,fn,tp=confusion_matrix(ye,pred,labels=[0,1]).ravel()
    prec=tp/(tp+fp) if tp+fp else np.nan; rapp=tp/(tp+fn) if tp+fn else np.nan
    spec=tn/(tn+fp) if tn+fp else np.nan
    err.append(dict(cohorte=nom,n=len(ye),tn=tn,fp=fp,fn=fn,tp=tp,
                    precision=prec,rappel=rapp,specificite=spec,
                    ap=average_precision_score(ye,pg),taux_base=ye.mean()))
    print(f"  {nom:13s} n={len(ye):3d}  VP {tp:3d} FP {fp:3d} FN {fn:3d} VN {tn:3d}  "
          f"| precision {prec:.2f} rappel {rapp:.2f} spec {spec:.2f} | AP {average_precision_score(ye,pg):.3f} "
          f"(base {ye.mean():.3f})")
pd.DataFrame(err).to_csv(OUT+"CHECK_erreurs.csv",index=False)

print("\n"+"="*80); print("4. DOMAIN SHIFT"); print("="*80)
comm=[g for g in GG if all(g in E.columns for E,_ in COH.values())]
print(f"  {len(comm)} genes guides communs a toutes les cohortes\n")
prof=[FULL.loc[tid,comm].mean().values]; labs=["IMvigor210 (train)"]
CANC={"Rose":"vessie","Kim":"gastrique","Liu":"melanome","Gide":"melanome","Riaz":"melanome","IMmotion150":"rein"}
for nom,(E,ye) in COH.items():
    prof.append(E[comm].mean().values); labs.append(f"{nom} ({CANC[nom]})")
P=np.vstack(prof); Pz=(P-P.mean(0))/(P.std(0)+1e-9)
pc=PCA(n_components=2).fit(Pz); C=pc.transform(Pz)
print("  Projection PCA des profils moyens (variance expliquee "
      f"{pc.explained_variance_ratio_[0]:.0%} / {pc.explained_variance_ratio_[1]:.0%}) :")
for l,c in zip(labs,C): print(f"    {l:24s} PC1 {c[0]:+7.2f}  PC2 {c[1]:+7.2f}")
dist=[dict(cohorte=l,distance_au_train=float(np.linalg.norm(Pz[i]-Pz[0]))) for i,l in enumerate(labs)]
print("\n  Distance euclidienne au profil d'entrainement :")
for d in dist[1:]: print(f"    {d['cohorte']:24s} {d['distance_au_train']:.2f}")
pd.DataFrame(dist).to_csv(OUT+"CHECK_domain_shift.csv",index=False)
np.save(OUT+"CHECK_pca.npy",C); pd.Series(labs).to_csv(OUT+"CHECK_pca_labels.csv",index=False)
print("\nEcrit : CHECK_taille_panel, CHECK_calibration, CHECK_erreurs, CHECK_domain_shift")
