# -*- coding: utf-8 -*-
"""
INTERPRETABILITE — chaque analyse repond a une question scientifique.
 Q1 Quels genes/signatures pilotent la prediction ?          -> SHAP global + beeswarm
 Q2 Est-ce coherent avec la biologie connue ?                -> signe SHAP contre direction attendue
 Q3 Les explications sont-elles stables entre cohortes ?      -> SHAP par cohorte, correlation des rangs
 Q4 Blind s'appuie-t-il sur autre chose que Guided ?          -> categories fonctionnelles des top genes
 Q5 Les erreurs de transfert suivent-elles un changement      -> attribution par signature contre dAUC
    d'importance des signatures ?
"""
import os, gc, gzip, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, shap
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
SEED,K,D,OUT=42,51,"./data_v5/","./v6/"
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
tr,_=train_test_split(np.arange(len(y_all)),test_size=60,stratify=y_all,random_state=SEED)
tid=[ids[i] for i in tr]; y_tr=y_all[tr]
U=FULL.loc[tid].std().loc[lambda s:s>1e-8].index.tolist()
GS=list(pd.Index(U)[SelectKBest(f_classif,k=K).fit(FULL.loc[tid,U],y_tr).get_support()])
GG=[g for g in Xgf.columns if g in FULL.columns and FULL[g].std()>1e-8]
NEED=set(GG)|set(GS)
XG,XB=FULL.loc[tid,GG],FULL.loc[tid,GS]
SIG_OF={g:s for s in SN for g in SIGNATURES[s] if g in GG}

MOD={"LogReg":lambda: Pipeline([("s",StandardScaler()),("m",LogisticRegression(C=.01,class_weight="balanced",max_iter=4000,random_state=SEED))]),
     "RandomForest":lambda: Pipeline([("s",StandardScaler()),("m",RandomForestClassifier(n_estimators=300,min_samples_leaf=1,max_features="sqrt",class_weight="balanced",random_state=SEED,n_jobs=1))]),
     "MLP":lambda: Pipeline([("s",StandardScaler()),("m",MLPClassifier(hidden_layer_sizes=(16,),alpha=10.,max_iter=1500,random_state=SEED))])}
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
    E,ye=charger(nom); COH[nom]=(align(E,GG).astype(np.float32),align(E,GS).astype(np.float32),ye)
    del E; gc.collect()
print("cohortes chargées\n")

# ================= Q1/Q2 : SHAP global sur le train, guide et aveugle
print("="*82); print("Q1-Q2. SHAP GLOBAL — quels genes pilotent, et dans quel sens ?"); print("="*82)
def shap_lin(cols, Xtr):
    p=MOD["LogReg"]().fit(Xtr,y_tr); sc=p.named_steps["s"]; mdl=p.named_steps["m"]
    Z=sc.transform(Xtr)
    ex=shap.LinearExplainer(mdl,Z); sv=ex.shap_values(Z)
    return p,sv,Z
pg,svg,Zg=shap_lin(GG,XG); pb,svb,Zb=shap_lin(GS,XB)
def resume(sv,cols):
    imp=np.abs(sv).mean(0)
    # signe : correlation entre valeur du gene et sa contribution SHAP
    return pd.DataFrame(dict(gene=cols,importance=imp)).sort_values("importance",ascending=False)
Rg=resume(svg,GG); Rb=resume(svb,GS)
Rg["signature"]=[SIG_OF.get(g,"—") for g in Rg.gene]
Rg["direction_attendue"]=[("favorise" if SIG_SIGNS.get(SIG_OF.get(g,""),0)>0 else
                           "defavorise" if SIG_SIGNS.get(SIG_OF.get(g,""),0)<0 else "libre") for g in Rg.gene]
co=dict(zip(GG,pg.named_steps["m"].coef_[0]))
Rg["coef_standardise"]=[co[g] for g in Rg.gene]
Rg["signe_conforme"]=[("oui" if (SIG_SIGNS.get(SIG_OF.get(g,""),0)==0 or
                        np.sign(co[g])==SIG_SIGNS.get(SIG_OF.get(g,""),0)) else "NON") for g in Rg.gene]
print("  GUIDE — 12 genes les plus influents :")
print(Rg.head(12)[["gene","signature","importance","coef_standardise","direction_attendue","signe_conforme"]].round(3).to_string(index=False))
n_ok=(Rg.head(20).signe_conforme=="oui").sum()
print(f"\n  Coherence biologique : {n_ok}/20 des genes les plus influents ont le signe attendu")
print(f"  Sur les 51 : {(Rg.signe_conforme=='oui').sum()}/51")
print("\n  AVEUGLE — 12 genes les plus influents :")
print(Rb.head(12).round(3).to_string(index=False))
Rg.to_csv(OUT+"XAI_shap_guide.csv",index=False); Rb.to_csv(OUT+"XAI_shap_aveugle.csv",index=False)
np.save(OUT+"XAI_shapvals_guide.npy",svg); np.save(OUT+"XAI_Z_guide.npy",Zg)
pd.Series(GG).to_csv(OUT+"XAI_genes_guide.csv",index=False)

# ================= Q3 : stabilite des explications entre cohortes
print("\n"+"="*82); print("Q3. LES EXPLICATIONS SONT-ELLES STABLES ENTRE COHORTES ?"); print("="*82)
sc=pg.named_steps["s"]; mdl=pg.named_steps["m"]
exg=shap.LinearExplainer(mdl,sc.transform(XG))
imp_coh={"IMvigor210 (train)":np.abs(svg).mean(0)}
for nom,(Ag,Ab,ye) in COH.items():
    sv=exg.shap_values(sc.transform(Ag)); imp_coh[nom]=np.abs(sv).mean(0)
IM=pd.DataFrame(imp_coh,index=GG)
IM.to_csv(OUT+"XAI_importance_par_cohorte.csv")
ref=IM["IMvigor210 (train)"]
print("  Correlation de rang (Spearman) de l'importance SHAP avec le train :")
rho={}
for c in IM.columns[1:]:
    r=stats.spearmanr(ref,IM[c]).correlation; rho[c]=r
    print(f"    {c:14s} rho = {r:+.3f}")
print("\n  -> une correlation elevee signifie que le modele s'appuie sur les memes genes ailleurs.")

# ================= Q4 : Blind contre Guided, nature des genes
print("\n"+"="*82); print("Q4. BLIND S'APPUIE-T-IL SUR AUTRE CHOSE ?"); print("="*82)
allsig=set(g for v in SIGNATURES.values() for g in v)
CYCLE={"CCNA2","CCNB1","CCNB2","CDK1","CDC20","CENPL","CENPF","CHAF1B","DSN1","MKI67","TOP2A",
       "BUB1","BUB1B","AURKA","AURKB","PLK1","RRM2","TYMS","MCM2","MCM3","MCM4","MCM5","MCM6",
       "MCM7","PCNA","BRCC3","KIF4B","SKA1","RFC5","UHRF1","NCAPG","NUSAP1","TPX2","ASPM"}
for lab,cols,R in [("guide",GG,Rg),("aveugle",GS,Rb)]:
    top=list(R.head(20).gene)
    print(f"  {lab:8s} sur les 20 genes les plus influents : "
          f"{sum(g in allsig for g in top)} immunitaires, {sum(g in CYCLE for g in top)} cycle cellulaire, "
          f"{sum(g.startswith('LOC') or 'orf' in g.lower() for g in top)} non caracterises")
    print(f"           sur les {len(cols)} du panel : {sum(g in allsig for g in cols)} immunitaires, "
          f"{sum(g in CYCLE for g in cols)} cycle cellulaire, "
          f"{sum(g.startswith('LOC') or 'orf' in g.lower() for g in cols)} non caracterises")
print("  Recouvrement des deux panels :", len(set(GG)&set(GS)), "genes")

# ================= Q5 : attribution par signature contre dAUC
print("\n"+"="*82); print("Q5. LES ERREURS DE TRANSFERT SUIVENT-ELLES L'IMPORTANCE DES SIGNATURES ?"); print("="*82)
def par_signature(imp):
    d={}
    for s in SN:
        gs=[i for i,g in enumerate(GG) if SIG_OF.get(g)==s]
        d[s]=float(np.sum(imp[gs])) if gs else 0.
    tot=sum(d.values()); return {k:v/tot for k,v in d.items()}
rows=[]
AUC={"Rose":0.656,"Kim":0.831,"Liu":0.486,"Gide":0.801,"Riaz":0.431,"IMmotion150":0.656}
base=par_signature(IM["IMvigor210 (train)"].values)
print("  Part de l'attribution SHAP par signature (train) : " +
      "  ".join(f"{s} {base[s]:.0%}" for s in SN))
print()
for nom in COH:
    p=par_signature(IM[nom].values)
    drift=sum(abs(p[s]-base[s]) for s in SN)/2      # distance de variation totale
    rows.append(dict(cohorte=nom,auc_guide=AUC[nom],derive_attribution=drift,**{f"part_{s}":p[s] for s in SN}))
    print(f"  {nom:13s} AUC {AUC[nom]:.3f}  derive {drift:.3f}  | " +
          "  ".join(f"{s} {p[s]:.0%}" for s in SN))
Q5=pd.DataFrame(rows); Q5.to_csv(OUT+"XAI_attribution_signatures.csv",index=False)
r=stats.pearsonr(Q5.derive_attribution,Q5.auc_guide)
print(f"\n  Correlation derive d'attribution / AUC du guide : r = {r[0]:+.3f} (p = {r[1]:.3f}, n=6)")
print("  EXPLORATOIRE : 6 points.")

# ================= permutation importance, modeles non lineaires
print("\n"+"="*82); print("PERMUTATION IMPORTANCE — modeles non lineaires"); print("="*82)
perm={}
for nom in ["RandomForest","MLP"]:
    p=MOD[nom]().fit(XG,y_tr)
    pi=permutation_importance(p,XG,y_tr,n_repeats=15,random_state=SEED,scoring="roc_auc",n_jobs=1)
    perm[nom]=pd.Series(pi.importances_mean,index=GG).sort_values(ascending=False)
    print(f"  {nom:13s} top 8 : " + ", ".join(f"{g}" for g in perm[nom].head(8).index))
pd.DataFrame(perm).to_csv(OUT+"XAI_permutation.csv")
rr=stats.spearmanr(Rg.set_index("gene").importance.reindex(GG), perm["RandomForest"].reindex(GG)).correlation
print(f"\n  Accord SHAP(LogReg) / permutation(RandomForest) : rho = {rr:+.3f}")
print("\nEcrit : XAI_shap_guide, XAI_shap_aveugle, XAI_importance_par_cohorte, XAI_attribution_signatures, XAI_permutation")
