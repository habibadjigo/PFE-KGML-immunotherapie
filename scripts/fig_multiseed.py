import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK,GUID,BLIND,GREY,RED="#202735","#D95C86","#8F98A6","#B4BCC7","#59283D"
from matplotlib.colors import LinearSegmentedColormap
CMAP = LinearSegmentedColormap.from_list("kgml", ["#8F98A6", "#C9D4DC", "#FFFDFD", "#F7DDE5", "#D95C86"])
CMAP_G = LinearSegmentedColormap.from_list("kg", ["#FFFDFD", "#F7DDE5", "#D95C86"])
CMAP_B = LinearSegmentedColormap.from_list("kb", ["#FFFDFD", "#DCE6EA", "#8F98A6"])

plt.rcParams.update({"figure.facecolor": "#FFFDFD", "axes.facecolor": "#FFFDFD", "font.family":"DejaVu Sans","font.size":9.5,"axes.edgecolor":INK,
 "axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,"text.color":INK,
 "figure.dpi":150,"savefig.bbox":"tight","savefig.facecolor":"#FFFDFD"})
m=pd.read_csv("v6/F_multiseed.csv").sort_values("moyenne")
fig,ax=plt.subplots(figsize=(7.2,3.0))
y=np.arange(len(m))
for i,r in enumerate(m.itertuples()):
    c=GUID if r.moyenne>0 else RED
    ax.plot([r.moyenne-r.ecart_type,r.moyenne+r.ecart_type],[i,i],color=c,lw=2.4)
    ax.plot(r.moyenne,i,"o",color=c,ms=8)
    ax.text(0.045,i,f"{r.moyenne:+.3f} ± {r.ecart_type:.3f}   {int(r.positives)}/5 graines positives",
            fontsize=9,va="center",family="monospace")
ax.axvline(0,color=INK,lw=1)
ax.set_yticks(y); ax.set_yticklabels(m.model,fontsize=10)
ax.set_xlim(-0.16,0.20); ax.set_xlabel("ΔAUC sur le held-out scellé — moyenne et écart-type sur 5 graines")
ax.set_title("Le résultat du held-out est stable d'une graine à l'autre",
             fontsize=10.5,fontweight="bold",loc="left")
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout(); plt.savefig("fig6_multiseed.png"); plt.close()
print("fig6 refaite")
