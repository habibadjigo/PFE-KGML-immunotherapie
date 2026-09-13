import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK,ORCHID,GREY,PLUM,BLUSH,GLACIER="#202735","#D95C86","#8F98A6","#59283D","#F7DDE5","#A9D5DD"
plt.rcParams.update({"figure.facecolor":"#FFFDFD","axes.facecolor":"#FFFDFD","font.family":"DejaVu Sans",
 "font.size":9.5,"axes.edgecolor":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
 "text.color":INK,"figure.dpi":150,"savefig.bbox":"tight","savefig.facecolor":"#FFFDFD"})
V="v6/"
Rg=pd.read_csv(V+"XAI_shap_guide.csv"); Rb=pd.read_csv(V+"XAI_shap_aveugle.csv")
IM=pd.read_csv(V+"XAI_importance_par_cohorte.csv",index_col=0)
Q5=pd.read_csv(V+"XAI_attribution_signatures.csv")

# ---- FIG E : SHAP guide vs aveugle, avec nature des genes
fig,(a1,a2)=plt.subplots(1,2,figsize=(12.4,4.6))
g=Rg.head(14).iloc[::-1]
cols=[ORCHID if c>0 else PLUM for c in g.coef_standardise]
a1.barh(range(len(g)),g.importance,color=cols,height=.68)
a1.set_yticks(range(len(g)))
a1.set_yticklabels([f"{r.gene}  ({r.signature})" for r in g.itertuples()],fontsize=8.6)
for i,r in enumerate(g.itertuples()):
    a1.text(r.importance+.003,i,("+" if r.coef_standardise>0 else "−"),va="center",fontsize=11,
            color=ORCHID if r.coef_standardise>0 else PLUM)
a1.set_xlabel("importance SHAP moyenne |valeur|")
a1.set_title("Guidé — gènes immunitaires, signes attendus\nrose : favorise · prune : défavorise",
             fontsize=10.5,fontweight="bold",loc="left")
a1.spines[["top","right"]].set_visible(False)
b=Rb.head(14).iloc[::-1]
CY={"UHRF1","CHAF1B","CCNA2","CENPL","DSN1","BRCC3","RFC5","SKA1","KIF4B"}
cb=[GLACIER if x in CY else (GREY if (x.startswith("LOC") or "orf" in x.lower()) else "#C9D0D8") for x in b.gene]
a2.barh(range(len(b)),b.importance,color=cb,height=.68)
a2.set_yticks(range(len(b))); a2.set_yticklabels(b.gene,fontsize=8.6)
a2.set_xlabel("importance SHAP moyenne |valeur|")
a2.set_title("Aveugle — aucun gène immunitaire dans le top 20\nbleu : cycle cellulaire · gris : non caractérisé",
             fontsize=10.5,fontweight="bold",loc="left")
a2.spines[["top","right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figE_shap.png"); plt.close()

# ---- FIG F : stabilite des explications + attribution par signature
fig,(a1,a2)=plt.subplots(1,2,figsize=(12.4,4.0),gridspec_kw={"width_ratios":[1,1.15]})
ref=IM.iloc[:,0]
rho=[(c,IM[c].rank().corr(ref.rank(),method="spearman")) for c in IM.columns[1:]]
rho=sorted(rho,key=lambda z:z[1])
a1.barh(range(len(rho)),[r[1] for r in rho],color=ORCHID,height=.6)
a1.set_yticks(range(len(rho))); a1.set_yticklabels([r[0] for r in rho],fontsize=9)
for i,r in enumerate(rho): a1.text(r[1]+.012,i,f"{r[1]:.2f}",va="center",fontsize=9)
a1.set_xlim(0,1.05); a1.set_xlabel("corrélation de rang avec le train (Spearman)")
a1.set_title("Le modèle s'appuie sur les mêmes gènes\nd'une cohorte à l'autre",fontsize=10.5,fontweight="bold",loc="left")
a1.spines[["top","right"]].set_visible(False)
SN=["GEP","TGFb","CD8","Treg"]
cmap={"GEP":ORCHID,"TGFb":PLUM,"CD8":GLACIER,"Treg":BLUSH}
q=Q5.sort_values("auc_guide")
bot=np.zeros(len(q))
for s in SN:
    a2.barh(range(len(q)),q[f"part_{s}"],left=bot,color=cmap[s],height=.62,label=s)
    bot+=q[f"part_{s}"].values
a2.set_yticks(range(len(q)))
a2.set_yticklabels([f"{r.cohorte}  (AUC {r.auc_guide:.2f})" for r in q.itertuples()],fontsize=9)
a2.set_xlabel("part de l'attribution SHAP"); a2.set_xlim(0,1)
a2.set_title("Répartition par signature — la dérive ne prédit pas l'échec",
             fontsize=10.5,fontweight="bold",loc="left")
a2.legend(frameon=False,fontsize=8.5,ncol=4,loc="lower center",bbox_to_anchor=(.5,-.3))
a2.spines[["top","right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figF_stabilite_xai.png"); plt.close()
print("figE, figF OK")
