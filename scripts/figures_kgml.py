# -*- coding: utf-8 -*-
"""Figures : grille KGML, dose-reponse contrainte, Riaz stratifie."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, GUID, BLIND, GREY, RED = "#202735", "#D95C86", "#8F98A6", "#B4BCC7", "#59283D"
from matplotlib.colors import LinearSegmentedColormap
CMAP = LinearSegmentedColormap.from_list("kgml", ["#8F98A6", "#C9D4DC", "#FFFDFD", "#F7DDE5", "#D95C86"])
CMAP_G = LinearSegmentedColormap.from_list("kg", ["#FFFDFD", "#F7DDE5", "#D95C86"])
CMAP_B = LinearSegmentedColormap.from_list("kb", ["#FFFDFD", "#DCE6EA", "#8F98A6"])

plt.rcParams.update({"figure.facecolor": "#FFFDFD", "axes.facecolor": "#FFFDFD", "font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "#FFFDFD"})
V = "v6/"
G = pd.read_csv(V + "kgml_grille.csv")
BH = pd.read_csv(V + "kgml_grille_bh.csv")
CC = pd.read_csv(V + "contrainte_capacite.csv")
RZ = pd.read_csv(V + "riaz_stratifie.csv")

court = {"N0 · aucun": "N0\naucun", "N1 · variables": "N1\nvariables",
         "N2 · perte": "N2\nperte", "N3 · architecture": "N3\narchitecture",
         "N4 · regularisation": "N4\nrégularisation", "N5 · hybride": "N5\nhybride",
         "N6 · initialisation": "N6\ninitialisation"}

# ---------------- FIG A : la grille, interne contre externe ----------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.6, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
x = np.arange(len(G))
a1.plot(x, G.auc_interne, "-o", color=BLIND, lw=2, ms=7, label="AUC interne (cancer d'entraînement)")
a1.plot(x, G.auc_externe_moy, "-o", color=GUID, lw=2.4, ms=8, label="AUC externe (4 autres cancers)")
a1.axhline(.5, color=GREY, lw=.9, ls=":")
for i, (vi, ve) in enumerate(zip(G.auc_interne, G.auc_externe_moy)):
    a1.text(i, vi-.022, f"{vi:.3f}", ha="center", fontsize=8, color=BLIND)
    a1.text(i, ve+.014, f"{ve:.3f}", ha="center", fontsize=8, color=GUID)
a1.set_xticks(x); a1.set_xticklabels([court[n] for n in G.niveau], fontsize=8.4)
a1.set_ylabel("AUC"); a1.set_ylim(.44, .74)
a1.set_title("Six variantes parallèles : AUC sur le cancer d'entraînement\ncontre AUC sur les cancers jamais vus",
             fontsize=10.5, fontweight="bold", loc="left")
a1.legend(frameon=False, fontsize=8.4, loc="lower right", bbox_to_anchor=(1.0, 0.02))
a1.spines[["top", "right"]].set_visible(False)

b = BH.sort_values("transfert")
yy = np.arange(len(b))
for i, r in enumerate(b.itertuples()):
    c = GUID if r.q_BH < .05 else GREY
    a2.plot([r.lo, r.hi], [i, i], color=c, lw=2.4); a2.plot(r.transfert, i, "o", color=c, ms=7.5)
    a2.text(.335, i, f"{r.transfert:+.3f}  q={r.q_BH:.3f}", fontsize=8, va="center", family="monospace")
a2.axvline(0, color=INK, lw=1)
a2.set_yticks(yy); a2.set_yticklabels([n.split(" · ")[1] for n in b.niveau], fontsize=9)
a2.set_xlim(-.09, .62); a2.set_xlabel("ΔAUC de transfert contre le modèle aveugle")
a2.set_title("Gain par point d'injection — classement, pas échelle\nvert : survit à Benjamini-Hochberg",
             fontsize=10.5, fontweight="bold", loc="left")
a2.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("v6_figA_kgml_grille.png"); plt.close()

# ---------------- FIG B : dose-reponse ----------------
lg = CC[CC.famille == "LogReg"].copy()
lg["C"] = lg.parametre.str.replace("C=", "").astype(float)
lg = lg.sort_values("C")
mp = CC[CC.famille == "MLP"].copy()
mp["h"] = mp.parametre.str.replace("h=", "").astype(int)
mp = mp.sort_values("h")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 3.9))
a1.fill_between(lg.C, lg.lo, lg.hi, color=GUID, alpha=.13)
a1.plot(lg.C, lg.delta, "-o", color=GUID, lw=2.2, ms=7)
a1.axhline(0, color=INK, lw=1); a1.set_xscale("log")
for _, r in lg.iterrows():
    if r.C in (0.001, 0.03, 10.0):
        a1.annotate(f"{r.delta:+.3f}\np={r.p:.3f}", (r.C, r.delta), fontsize=7.8,
                    xytext=(0, 12), textcoords="offset points", ha="center", color=INK)
a1.set_xlabel("C — régularisation générique, appliquée aux DEUX bras")
a1.set_ylabel("ΔAUC de transfert")
a1.set_title("Capacité du modèle (C), pas force du prior",
             fontsize=10.5, fontweight="bold", loc="left")
a1.invert_xaxis(); a1.spines[["top", "right"]].set_visible(False)

a2.fill_between(mp.h, mp.lo, mp.hi, color=BLIND, alpha=.13)
a2.plot(mp.h, mp.delta, "-o", color=BLIND, lw=2.2, ms=7)
a2.axhline(0, color=INK, lw=1); a2.set_xscale("log", base=2)
for _, r in mp.iterrows():
    if r.h in (4, 16, mp.h.max()):
        a2.annotate(f"{r.delta:+.3f}", (r.h, r.delta), fontsize=7.8,
                    xytext=(0, 12), textcoords="offset points", ha="center", color=INK)
a2.set_xlabel("neurones cachés (capacité du réseau)")
a2.set_ylabel("ΔAUC de transfert")
a2.set_title("Réseau : relation non monotone",
             fontsize=10.5, fontweight="bold", loc="left")
a2.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("v6_figB_dose_reponse.png"); plt.close()

# ---------------- FIG C : Riaz ----------------
fig, ax = plt.subplots(figsize=(7.4, 3.4))
grp = ["TOUS", "NIV3-NAIVE", "NIV3-PROG"]
lab = {"TOUS": "toute la cohorte", "NIV3-NAIVE": "naïfs d'anti-CTLA-4", "NIV3-PROG": "prétraités anti-CTLA-4"}
w = .36
for k, (mn, col) in enumerate([("LogReg", GUID), ("ElasticNet", BLIND)]):
    sub = RZ[RZ.modele == mn].set_index("groupe").reindex(grp)
    xs = np.arange(3) + (k-.5)*w
    ax.errorbar(xs, sub.delta, yerr=[sub.delta-sub.lo, sub.hi-sub.delta],
                fmt="o", color=col, ms=7, capsize=4, lw=1.8, label=mn)
    for xx, d, n in zip(xs, sub.delta, sub.n):
        ax.text(xx, d-.075, f"n={int(n)}", ha="center", fontsize=7.6, color=col)
ax.axhline(0, color=INK, lw=1)
ax.set_xticks(range(3)); ax.set_xticklabels([lab[g] for g in grp], fontsize=9)
ax.set_ylabel("ΔAUC (guidé − aveugle)")
ax.set_title("Riaz : le prétraitement anti-CTLA-4 n'explique pas l'anomalie",
             fontsize=10.5, fontweight="bold", loc="left")
ax.legend(frameon=False, fontsize=8.6); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("v6_figC_riaz.png"); plt.close()
print("figures A, B, C générées")
