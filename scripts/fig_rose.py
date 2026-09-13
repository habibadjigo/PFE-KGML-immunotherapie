import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK,ORCHID,GREY,PLUM,BLUSH="#202735","#D95C86","#8F98A6","#59283D","#F7DDE5"
plt.rcParams.update({"figure.facecolor":"#FFFDFD","axes.facecolor":"#FFFDFD",
 "font.family":"DejaVu Sans","font.size":10,"axes.edgecolor":INK,"axes.labelcolor":INK,
 "xtick.color":INK,"ytick.color":INK,"text.color":INK,"figure.dpi":150,
 "savefig.bbox":"tight","savefig.facecolor":"#FFFDFD"})
d=pd.read_csv("v6/AUDIT_rose_par_modele.csv")
fig,(a1,a2)=plt.subplots(1,2,figsize=(11.6,4.3),gridspec_kw={"width_ratios":[1.25,1]})
y=np.arange(len(d))[::-1]; off=.2
for i,r in enumerate(d.itertuples()):
    yy=y[i]
    a1.plot([r.rose_lo,r.rose_hi],[yy+off,yy+off],color=ORCHID,lw=2.2)
    a1.plot(r.rose_delta,yy+off,"o",color=ORCHID,ms=7)
    a1.plot([r.autres_lo,r.autres_hi],[yy-off,yy-off],color=GREY,lw=2.2)
    a1.plot(r.autres_delta,yy-off,"o",color=GREY,ms=7)
a1.axvline(0,color=INK,lw=1)
a1.set_yticks(y); a1.set_yticklabels(d.modele,fontsize=10)
a1.set_xlabel("ΔAUC (guidé − aveugle)")
a1.set_title("Le gain n'est pas plus grand sur le même cancer",fontsize=10.5,fontweight="bold",loc="left")
from matplotlib.lines import Line2D
a1.legend(handles=[Line2D([0],[0],color=ORCHID,lw=2.2,marker="o",label="Rose — vessie, même cancer (n=89)"),
                   Line2D([0],[0],color=GREY,lw=2.2,marker="o",label="5 autres cohortes — autres cancers")],
          frameon=False,fontsize=8.6,loc="upper left", bbox_to_anchor=(0.0, -0.18), ncol=2)
a1.spines[["top","right"]].set_visible(False)
x=np.arange(2); w=.34
ag=[d.rose_auc_guided.mean(),d.autres_auc_guided.mean()]
ab=[d.rose_auc_blind.mean(),d.autres_auc_blind.mean()]
a2.bar(x-w/2,ag,w,color=ORCHID,label="guidé"); a2.bar(x+w/2,ab,w,color=GREY,label="aveugle")
for i,(g,b) in enumerate(zip(ag,ab)):
    a2.text(i-w/2,g+.006,f"{g:.3f}",ha="center",fontsize=9.5,color=ORCHID)
    a2.text(i+w/2,b+.006,f"{b:.3f}",ha="center",fontsize=9.5,color=GREY)
a2.axhline(.5,color=PLUM,lw=1,ls=":"); a2.text(1.44,.503,"hasard",fontsize=8.5,color=PLUM,ha="right")
a2.set_xticks(x); a2.set_xticklabels(["Même cancer\n(vessie)","Autres cancers"],fontsize=9.5)
a2.set_ylabel("AUC externe, moyenne des 5 modèles"); a2.set_ylim(.45,.68)
a2.set_title("L'aveugle reste au hasard, même à cancer constant",fontsize=10.5,fontweight="bold",loc="left")
a2.legend(frameon=False,fontsize=9); a2.spines[["top","right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figD.png"); plt.close()
print("figD refaite")
