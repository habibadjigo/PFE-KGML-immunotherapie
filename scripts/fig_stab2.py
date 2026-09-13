import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK,ORCHID,GREY,PLUM,BLUSH="#202735","#D95C86","#8F98A6","#59283D","#F7DDE5"
plt.rcParams.update({"figure.facecolor":"#FFFDFD","axes.facecolor":"#FFFDFD","font.family":"DejaVu Sans",
 "font.size":9.5,"axes.edgecolor":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
 "text.color":INK,"figure.dpi":150,"savefig.bbox":"tight","savefig.facecolor":"#FFFDFD"})
ju=pd.read_csv("v6/FINAL_jaccard_random_univers.csv").jaccard_univers_aleatoire.values
d=pd.read_csv("v6/FINAL_jaccard_k_egal.csv").iloc[0]
pr=pd.read_csv("v6/F_stabilite_prior.csv").head(8)
fig,(a1,a2)=plt.subplots(1,2,figsize=(12.0,4.0),gridspec_kw={"width_ratios":[1.15,1]})
a1.hist(ju,bins=18,color=GREY,alpha=.75,edgecolor="white")
a1.axvline(d.jaccard_prior_k10,color=ORCHID,lw=2.6)
a1.text(d.jaccard_prior_k10+.006,a1.get_ylim()[1]*.88,f"prior biologique\n{d.jaccard_prior_k10:.3f}",
        color=ORCHID,fontsize=9.5,fontweight="bold")
a1.axvline(d.jaccard_libre_k10,color=PLUM,lw=2.2,ls="--")
a1.text(d.jaccard_libre_k10+.006,a1.get_ylim()[1]*.55,f"sélection libre\n{d.jaccard_libre_k10:.3f}",
        color=PLUM,fontsize=9.5)
a1.set_xlabel("indice de Jaccard, k=10 des deux côtés")
a1.set_ylabel("nombre d'univers")
a1.set_title("100 univers aléatoires de 51 gènes\nLe prior ne s'en distingue pas nettement (p = 0,059)",
             fontsize=10.5,fontweight="bold",loc="left")
a1.spines[["top","right"]].set_visible(False)
y=np.arange(len(pr))[::-1]
a2.barh(y,pr.frequence,color=[ORCHID if f>.5 else GREY for f in pr.frequence],height=.62)
for yy,r in zip(y,pr.itertuples()):
    a2.text(r.frequence+.015,yy,f"{r.gene}  {r.frequence:.0%}",va="center",fontsize=9,
            color=ORCHID if r.frequence>.5 else GREY)
a2.axvline(.5,color=PLUM,lw=1,ls="--")
a2.set_xlim(0,1.45); a2.set_yticks([]); a2.set_xlabel("fréquence de sélection dans le prior")
a2.set_title("Ce qui distingue le prior : la nature des gènes\npas la stabilité elle-même",
             fontsize=10.5,fontweight="bold",loc="left")
a2.spines[["top","right","left"]].set_visible(False)
plt.tight_layout(); plt.savefig("fig5_stabilite.png"); plt.close()
import shutil
for n in ["v6_fig4_stabilite.png","fig9_stabilite_equitable.png"]: shutil.copy("fig5_stabilite.png",n)
print("figure stabilité refaite")
