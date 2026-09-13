# -*- coding: utf-8 -*-
"""
SUITE DE L'EXPERIENCE DEFINITIVE
  E. Jaccard a k EGAL (top-10 des deux cotes) + 100 univers aleatoires de 51 candidats
  F. Prior : test apparie direct bio - nul et bio - permute, 100 permutations
"""
import os, gc, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score
import gzip
SEED,K,D,OUT=42,51,"./data_v5/","./v6/"
np.random.seed(SEED); torch.manual_seed(SEED)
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
USABLE=FULL.loc[tid].std().loc[lambda s:s>1e-8].index.tolist()
GG=[g for g in Xgf.columns if g in FULL.columns and FULL[g].std()>1e-8]
GS=list(pd.Index(USABLE)[SelectKBest(f_classif,k=K).fit(FULL.loc[tid,USABLE],y_tr).get_support()])
MU=FULL.loc[tid].mean()
XT=FULL.loc[tid]

# ================================ E. JACCARD A k EGAL
print("="*84); print("E. STABILITE DE SELECTION — k EGAL des deux cotes"); print("="*84)
rng=np.random.default_rng(7)
def jaccard(univers, k, B=100):
    """selection par test F dans un univers donne, k genes, B reechantillonnages bootstrap"""
    X=XT[univers].values; n=len(y_tr); sels=[]
    for _ in range(B):
        i=rng.integers(0,n,n)
        if y_tr[i].sum()<3: continue
        F,_=f_classif(X[i],y_tr[i]); sels.append(set(np.argsort(np.nan_to_num(F))[::-1][:k]))
    js=[len(a&b)/len(a|b) for u,a in enumerate(sels) for b in sels[u+1:]]
    return float(np.mean(js)), len(set().union(*sels))

print("  Comparaison a k=10 dans les deux univers (correction du reproche : k etait different)\n")
j_prior,u_prior=jaccard(GG,10)
j_libre,u_libre=jaccard(USABLE,10)
print(f"    prior biologique (51 candidats)  k=10 : Jaccard {j_prior:.3f}  ({u_prior} genes distincts)")
print(f"    transcriptome entier ({len(USABLE)})   k=10 : Jaccard {j_libre:.3f}  ({u_libre} genes distincts)")
print(f"    rapport : x{j_prior/j_libre:.1f}\n")
print("  Mais l'univers reste de taille differente. Controle decisif :")
print("  100 univers ALEATOIRES de 51 candidats, meme k=10, meme algorithme.\n")
ju=[]
for i in range(100):
    uni=list(rng.choice(USABLE,51,replace=False))
    j,_=jaccard(uni,10,B=40); ju.append(j)
    if (i+1)%25==0: print(f"    ... {i+1}/100", flush=True)
ju=np.array(ju)
z=(j_prior-ju.mean())/ju.std(ddof=1)
pe=(np.sum(ju>=j_prior)+1)/101
print(f"\n  100 univers aleatoires de 51 candidats, k=10 : Jaccard moyen {ju.mean():.3f} "
      f"(ecart-type {ju.std(ddof=1):.3f}, min {ju.min():.3f}, max {ju.max():.3f})")
print(f"  Prior biologique : {j_prior:.3f}  ->  z = {z:.2f}  |  p empirique = {pe:.3f} "
      f"({int(np.sum(ju>=j_prior))}/100 univers aleatoires font aussi bien ou mieux)")
if pe>0.05:
    print("  LECTURE : a taille d'univers egale, la stabilite du prior biologique n'est PAS")
    print("            distinguable de celle d'un univers aleatoire de meme taille.")
    print("            Ce qui produit la stabilite est la TAILLE de l'espace de recherche,")
    print("            pas la biologie. Le facteur x9 doit etre reformule.")
else:
    print("  LECTURE : le prior biologique est plus stable que des univers aleatoires de meme taille.")
pd.DataFrame(dict(jaccard_univers_aleatoire=ju)).to_csv(OUT+"FINAL_jaccard_random_univers.csv",index=False)
pd.DataFrame([dict(jaccard_prior_k10=j_prior,jaccard_libre_k10=j_libre,
                   moyenne_aleatoire=ju.mean(),sd_aleatoire=ju.std(ddof=1),
                   z=z,p_empirique=pe,n_univers=100)]).to_csv(OUT+"FINAL_jaccard_k_egal.csv",index=False)

# ================================ F. PRIOR : test apparie direct
print("\n"+"="*84); print("F. PRIOR DE POIDS — test apparie direct, 100 permutations"); print("="*84)
NEED=set(GG)|set(GS)
def align(E,cols):
    A=pd.DataFrame(index=E.index,columns=list(cols),dtype=float)
    for c in cols: A[c]=E[c].values if c in E.columns else float(MU[c])
    return A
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
    E,ye=charger(nom); COH[nom]=(align(E,GG).values.astype(np.float32),ye); del E; gc.collect()
print("cohortes chargées")

MASK=np.zeros((len(GG),len(SN)),dtype=np.float32)
for j,s in enumerate(SN):
    for g in SIGNATURES[s]:
        if g in GG: MASK[GG.index(g),j]=1.
SIGNS=np.array([SIG_SIGNS[s] for s in SN],dtype=np.float32)
W=(MASK@SIGNS).astype(np.float32); W/=(np.abs(W).max()+1e-9)
Xtr=XT[GG].values.astype(float)
def fit_pred(w0,lam=0.1,seed=SEED):
    torch.manual_seed(seed)
    sc=StandardScaler().fit(Xtr); Z=torch.tensor(sc.transform(Xtr),dtype=torch.float32)
    yt=torch.tensor(y_tr.astype(float),dtype=torch.float32)
    pw=torch.tensor([(yt==0).sum()/max(float((yt==1).sum()),1.)])
    lf=nn.BCEWithLogitsLoss(pos_weight=pw); mdl=nn.Linear(Z.shape[1],1)
    w0t=torch.tensor(w0); opt=torch.optim.Adam(mdl.parameters(),lr=.02,weight_decay=0.)
    for _ in range(400):
        opt.zero_grad()
        (lf(mdl(Z).squeeze(1),yt)+lam*((mdl.weight.view(-1)-w0t)**2).sum()).backward(); opt.step()
    out={}
    with torch.no_grad():
        for nom,(A,ye) in COH.items():
            out[nom]=torch.sigmoid(mdl(torch.tensor(sc.transform(A),dtype=torch.float32)).squeeze(1)).numpy()
    return out
def pboot(yv,pa,pb,n=1500,seed=SEED):
    rs=np.random.RandomState(seed); yv=np.asarray(yv)
    obs=roc_auc_score(yv,pa)-roc_auc_score(yv,pb); ds=[]
    for _ in range(n):
        i=rs.randint(0,len(yv),len(yv))
        if len(np.unique(yv[i]))<2: continue
        ds.append(roc_auc_score(yv[i],pa[i])-roc_auc_score(yv[i],pb[i]))
    ds=np.array(ds); lo,hi=np.percentile(ds,[2.5,97.5])
    return obs,lo,hi,min(1.,max(2*min((ds<=0).mean(),(ds>=0).mean()),1/n))
def meta(d,se):
    w=1/se**2; fe=(w*d).sum()/w.sum(); Q=(w*(d-fe)**2).sum(); k=len(d)
    den=w.sum()-(w**2).sum()/w.sum(); t2=max(0.,(Q-(k-1))/den) if den>0 else 0.
    w2=1/(se**2+t2); p=(w2*d).sum()/w2.sum(); s=np.sqrt(1/w2.sum())
    return p,p-1.96*s,p+1.96*s,min(1.,2*stats.norm.sf(abs(p/s)))
P_bio=fit_pred(W); P_nul=fit_pred(np.zeros_like(W))
def compare(Pa,Pb,lab):
    ds,ses=[],[]
    for nom,(A,ye) in COH.items():
        d,lo,hi,_=pboot(ye,Pa[nom],Pb[nom],n=800); ds.append(d); ses.append((hi-lo)/3.92)
    p_,lo,hi,pv=meta(np.array(ds),np.array(ses))
    print(f"  {lab:34s} dAUC = {p_:+.3f} [{lo:+.3f} ; {hi:+.3f}]  p = {pv:.4f}")
    return dict(comparaison=lab,delta=p_,lo=lo,hi=hi,p=pv)
print("\n  Tests apparies directs (lambda = 0,1 choisi par CV sur le train) :")
r1=compare(P_bio,P_nul,"prior biologique - prior nul")
auc_bio=np.mean([roc_auc_score(ye,P_bio[n]) for n,(A,ye) in COH.items()])
print(f"\n  AUC externe moyenne : prior biologique {auc_bio:.3f} | "
      f"prior nul {np.mean([roc_auc_score(ye,P_nul[n]) for n,(A,ye) in COH.items()]):.3f}")
print("\n  100 permutations du prior :")
perm=[]
rp=np.random.default_rng(11)
for i in range(100):
    wp=W.copy(); rp.shuffle(wp)
    Pp=fit_pred(wp)
    perm.append(np.mean([roc_auc_score(ye,Pp[n]) for n,(A,ye) in COH.items()]))
    if (i+1)%25==0: print(f"    ... {i+1}/100", flush=True); gc.collect()
perm=np.array(perm)
zp=(auc_bio-perm.mean())/perm.std(ddof=1); pep=(np.sum(perm>=auc_bio)+1)/101
print(f"\n  AUC externe des 100 priors permutes : moyenne {perm.mean():.3f} "
      f"(ecart-type {perm.std(ddof=1):.3f}, max {perm.max():.3f})")
print(f"  Prior biologique : {auc_bio:.3f}  ->  z = {zp:.2f}  |  p empirique = {pep:.3f}")
pd.DataFrame([r1,dict(comparaison="prior biologique vs 100 permutations",delta=auc_bio-perm.mean(),
                      lo=np.nan,hi=np.nan,p=pep)]).to_csv(OUT+"FINAL_prior_tests.csv",index=False)
pd.DataFrame(dict(auc_permute=perm)).to_csv(OUT+"FINAL_prior_permutations.csv",index=False)
print("\nEcrit : FINAL_jaccard_k_egal, FINAL_jaccard_random_univers, FINAL_prior_tests, FINAL_prior_permutations")
