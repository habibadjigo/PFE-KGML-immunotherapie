# -*- coding: utf-8 -*-
"""Figures V6 — donnees corrigees (imvigor210_counts.csv + genes.csv)."""
import os, gc, warnings, numpy as np, pandas as pd, matplotlib
warnings.filterwarnings("ignore"); matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.model_selection import StratifiedKFold, train_test_split, learning_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (roc_curve, roc_auc_score, precision_recall_curve,
                             average_precision_score, confusion_matrix)
from sklearn.base import clone
from xgboost import XGBClassifier

INK, GUID, BLIND, GREY, RED = "#202735", "#D95C86", "#8F98A6", "#B4BCC7", "#59283D"
from matplotlib.colors import LinearSegmentedColormap
CMAP = LinearSegmentedColormap.from_list("kgml", ["#8F98A6", "#C9D4DC", "#FFFDFD", "#F7DDE5", "#D95C86"])
CMAP_G = LinearSegmentedColormap.from_list("kg", ["#FFFDFD", "#F7DDE5", "#D95C86"])
CMAP_B = LinearSegmentedColormap.from_list("kb", ["#FFFDFD", "#DCE6EA", "#8F98A6"])

plt.rcParams.update({"figure.facecolor": "#FFFDFD", "axes.facecolor": "#FFFDFD", "font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "#FFFDFD"})
SEED, K, D, V = 42, 51, "./data_v5/", "./v6/"

inte = pd.read_csv(V + "F_interne.csv"); held = pd.read_csv(V + "F_heldout.csv")
ext = pd.read_csv(V + "V6_externe.csv"); meta6 = pd.read_csv(V + "V6_meta_6modeles.csv")
stab = pd.read_csv(V + "F_stabilite.csv"); ms = pd.read_csv(V + "F_multiseed.csv")
libre = pd.read_csv(V + "F_stabilite_libre.csv"); prior = pd.read_csv(V + "F_stabilite_prior.csv")

# ---------------- FIG 1 : interne + held-out ----------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.6, 3.6))
for ax, df, titre in [(a1, inte.sort_values("delta"), "Validation croisée interne (238 patients)"),
                      (a2, held.sort_values("delta"), "Held-out scellé (60 patients)")]:
    y = np.arange(len(df))
    for i, r in enumerate(df.itertuples()):
        c = GUID if r.lo > 0 else (RED if r.hi < 0 else GREY)
        ax.plot([r.lo, r.hi], [i, i], color=c, lw=2); ax.plot(r.delta, i, "o", color=c, ms=6.5)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(y); ax.set_yticklabels(df.model, fontsize=9)
    ax.set_xlabel("ΔAUC (guidé − aveugle)")
    ax.set_title(titre, fontsize=10.5, fontweight="bold", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Aucun résultat significatif, ni en interne ni sur le held-out",
             fontsize=11.5, fontweight="bold", x=.005, ha="left", y=1.04)
plt.tight_layout(); plt.savefig("v6_fig1_interne_heldout.png"); plt.close()

# ---------------- FIG 2 : couverture ----------------
cov = ext.groupby("cohort")[["n", "cov_g", "cov_s"]].first().reindex(
      ["Kim", "Gide", "Riaz", "Liu", "Rose", "IMmotion150"])
fig, ax = plt.subplots(figsize=(8.4, 3.4))
x = np.arange(len(cov))
ax.bar(x-.2, cov.cov_g, .38, color=GUID, label="panel guidé")
ax.bar(x+.2, cov.cov_s, .38, color=BLIND, label="panel aveugle supervisé")
for i, (g, s) in enumerate(zip(cov.cov_g, cov.cov_s)):
    ax.text(i-.2, g+.8, str(g), ha="center", fontsize=8.6)
    ax.text(i+.2, s+.8, str(s), ha="center", fontsize=8.6, color=BLIND)
ax.axhline(51, color=GREY, lw=.9, ls=":")
ax.set_xticks(x); ax.set_xticklabels(cov.index, fontsize=9)
ax.set_ylabel("gènes disponibles"); ax.set_ylim(0, 60)
ax.set_title("Couverture réelle : les deux panels sont disponibles à parité",
             fontsize=10.5, fontweight="bold", loc="left")
ax.legend(frameon=False, fontsize=8.6); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("v6_fig2_couverture.png"); plt.close()

# ---------------- FIG 3 : transfert forest + grille ----------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14.2, 4.1), gridspec_kw={"width_ratios": [1.1, 1]})
mo = meta6.sort_values("delta")
for i, r in enumerate(mo.itertuples()):
    c = GUID if r.lo > 0 else (RED if r.hi < 0 else GREY)
    a1.plot([r.lo, r.hi], [i, i], color=c, lw=2.2); a1.plot(r.delta, i, "o", color=c, ms=7)
    a1.text(.33, i, f"{r.delta:+.3f} [{r.lo:+.3f},{r.hi:+.3f}]  p={r.p:.3f}  q={r.q_BH:.3f}",
            fontsize=7.8, va="center", family="monospace")
a1.axvline(0, color=INK, lw=1)
a1.set_yticks(range(len(mo))); a1.set_yticklabels(mo.model, fontsize=9.5)
a1.set_xlim(-.28, .95); a1.set_xlabel("ΔAUC poolé (DerSimonian-Laird)")
a1.set_title("Transfert externe — 6 cohortes, 508 patients", fontsize=10.5,
             fontweight="bold", loc="left")
a1.spines[["top", "right"]].set_visible(False)

piv = ext.pivot(index="model", columns="cohort", values="delta")
ordre = [m for m in mo.model[::-1] if m in piv.index]
piv = piv.reindex(index=ordre, columns=["Rose", "Gide", "Kim", "Liu", "IMmotion150", "Riaz"])
im = a2.imshow(piv.values, cmap=CMAP, vmin=-.35, vmax=.35)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        v = piv.values[i, j]
        a2.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8.6,
                color="white" if abs(v) > .21 else INK)
a2.set_xticks(range(piv.shape[1])); a2.set_xticklabels(piv.columns, fontsize=8.6, rotation=25, ha="right")
a2.set_yticks(range(piv.shape[0])); a2.set_yticklabels(piv.index, fontsize=9)
a2.set_title("ΔAUC par cohorte — rouge : guidé devant · bleu : aveugle devant",
             fontsize=10.5, fontweight="bold", loc="left")
plt.colorbar(im, ax=a2, fraction=.03)
plt.tight_layout(); plt.savefig("v6_fig3_transfert.png"); plt.close()

# ---------------- FIG 4 : stabilité ----------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.4, 3.7), gridspec_kw={"width_ratios": [1, 1.3]})
bars = [("Sélection libre\n~26 000 candidats, k=51", 0.046, BLIND),
        ("Dans le prior guidé\n51 candidats, k=10", float(stab[stab.k == 10].jaccard.iloc[0]), GUID)]
a1.bar([0, 1], [b[1] for b in bars], color=[b[2] for b in bars], width=.5)
for i, b in enumerate(bars): a1.text(i, b[1]+.015, f"{b[1]:.3f}", ha="center", fontsize=11, color=INK)
a1.set_xticks([0, 1]); a1.set_xticklabels([b[0] for b in bars], fontsize=8.6)
a1.set_ylabel("indice de Jaccard moyen"); a1.set_ylim(0, .55)
a1.set_title("Stabilité sur 100 rééchantillonnages", fontsize=10.5, fontweight="bold", loc="left")
a1.spines[["top", "right"]].set_visible(False)

gl = libre.head(8); gp = prior.head(8)
yy = np.arange(8)[::-1]
a2.barh(yy+.2, gp.frequence, .36, color=GUID, label="dans le prior guidé")
a2.barh(yy-.2, gl.frequence, .36, color=BLIND, label="sélection libre")
for k in range(8):
    a2.text(gp.frequence.iloc[k]+.012, yy[k]+.2, f"{gp.gene.iloc[k]} {gp.frequence.iloc[k]:.0%}",
            va="center", fontsize=7.6, color=GUID)
    a2.text(gl.frequence.iloc[k]+.012, yy[k]-.2, f"{gl.gene.iloc[k]} {gl.frequence.iloc[k]:.0%}",
            va="center", fontsize=7.6, color=BLIND)
a2.axvline(.5, color=RED, lw=1, ls="--")
a2.set_xlim(0, 1.55); a2.set_yticks([]); a2.set_xlabel("fréquence de sélection")
a2.set_title("Gènes retenus : mécanisme immunitaire contre loci non caractérisés",
             fontsize=10.5, fontweight="bold", loc="left")
a2.legend(frameon=False, fontsize=8.2, loc="lower right")
a2.spines[["top", "right", "left"]].set_visible(False)
plt.tight_layout(); plt.savefig("v6_fig4_stabilite.png"); plt.close()

# ---------------- FIG 5 : puissance (inchangée, recalculée) ----------------
def V_(A, np_, nn):
    Q1 = A/(2-A); Q2 = 2*A*A/(1+A)
    return (A*(1-A)+(np_-1)*(Q1-A*A)+(nn-1)*(Q2-A*A))/(np_*nn)
def power(n, prev, Ag, Ab, r=.6, alpha=.05):
    npos = max(2, int(round(n*prev))); nn = n-npos
    se = np.sqrt(V_(Ag, npos, nn)+V_(Ab, npos, nn)-2*r*np.sqrt(V_(Ag, npos, nn)*V_(Ab, npos, nn)))
    z = (Ag-Ab)/se; zc = norm.ppf(1-alpha/2)
    return norm.cdf(z-zc)+norm.cdf(-z-zc)
prev = 68/298
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.6))
ns = np.arange(30, 1000, 10)
for d, c, ls in [(0.05, GREY, ":"), (0.08, BLIND, "-"), (0.10, INK, "--"), (0.15, GUID, "-")]:
    a1.plot(ns, [power(n, prev, .61+d, .61) for n in ns], color=c, ls=ls, lw=1.9,
            label=f"ΔAUC vrai = +{d:.2f}")
a1.axhline(.8, color=RED, lw=1, ls="--")
for n, lab in [(60, "held-out\n(60)"), (238, "interne\n(238)")]:
    a1.axvline(n, color=GREY, lw=.9); a1.text(n+12, .06, lab, fontsize=8, color=GREY)
a1.set_xlabel("nombre de patients"); a1.set_ylabel("puissance"); a1.set_ylim(0, 1)
a1.set_title("Puissance du test apparié", fontsize=10.5, fontweight="bold", loc="left")
a1.legend(frameon=False, fontsize=8.4, loc="lower right"); a1.spines[["top", "right"]].set_visible(False)
mde = [0.208, 0.110, 0.099]
a2.bar(range(3), mde, color=BLIND, width=.55, label="effet minimal détectable (80 %)")
a2.axhline(0.086, color=GUID, lw=1.6, ls="--")
a2.text(.05, .062, "effet observé en interne : +0,086", color=GUID, fontsize=8.4)
for i, v in enumerate(mde): a2.text(i, v+.006, f"+{v:.3f}", ha="center", fontsize=9)
a2.set_xticks(range(3)); a2.set_xticklabels(["held-out\n(n=60)", "CV interne\n(n=238)",
                                             "cohorte\ncomplète (n=298)"], fontsize=8.6)
a2.set_ylabel("ΔAUC"); a2.set_ylim(0, .25)
a2.set_title("Ce que chaque dispositif pouvait détecter", fontsize=10.5, fontweight="bold", loc="left")
a2.legend(frameon=False, fontsize=8.4, loc="upper center"); a2.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("v6_fig5_puissance.png"); plt.close()

# ---------------- diagnostics : OOF avec les donnees corrigees ----------------
Xg = pd.read_csv(D + "features_guided_panel.csv", index_col=0)
clin = pd.read_csv(D + "imvigor210_clinical.csv").set_index("sample_id")
ya = clin.loc[Xg.index, "responder"]; m = ya.notna()
Xg = Xg[m.values]; Xg = Xg.loc[:, (Xg.std() > 1e-8) & Xg.notna().all()]
y_all = pd.to_numeric(ya[m]).astype(int).to_numpy(); ids = list(Xg.index)
cnt = pd.read_csv(D + "imvigor210_counts.csv", index_col=0)
gen = pd.read_csv(D + "imvigor210_genes.csv")
expr = cnt.apply(pd.to_numeric, errors="coerce").fillna(0)
expr.index = gen["symbol"].astype(str).values; expr = expr.groupby(level=0).mean()
del cnt, gen; gc.collect()
FULL = np.log2((expr/expr.sum(axis=0).replace(0, np.nan))*1e6+1).T.astype(np.float32)
del expr; gc.collect()
FULL = FULL.loc[[i for i in ids if i in FULL.index]]
tr_i, _ = train_test_split(np.arange(len(y_all)), test_size=60, stratify=y_all, random_state=SEED)
train_ids = [ids[i] for i in tr_i]; y = y_all[tr_i]
Xg_tr = Xg.loc[train_ids]
spw = float((y == 0).sum()/max((y == 1).sum(), 1))
MOD = {
 "LogReg": Pipeline([("s", StandardScaler()), ("m", LogisticRegression(C=.03, class_weight="balanced", max_iter=5000, random_state=SEED))]),
 "ElasticNet": Pipeline([("s", StandardScaler()), ("m", LogisticRegression(penalty="elasticnet", solver="saga", C=.1, l1_ratio=.5, class_weight="balanced", max_iter=1500, random_state=SEED))]),
 "RandomForest": Pipeline([("s", StandardScaler()), ("m", RandomForestClassifier(n_estimators=400, min_samples_leaf=3, max_features="sqrt", class_weight="balanced", random_state=SEED, n_jobs=1))]),
 "XGBoost": Pipeline([("s", StandardScaler()), ("m", XGBClassifier(n_estimators=200, max_depth=2, learning_rate=.05, subsample=.8, colsample_bytree=.7, scale_pos_weight=spw, eval_metric="logloss", random_state=SEED, n_jobs=1, verbosity=0))]),
 "MLP": Pipeline([("s", StandardScaler()), ("m", MLPClassifier(hidden_layer_sizes=(16,), alpha=1.0, max_iter=2000, random_state=SEED))]),
}
OOF = {k: {"g": np.zeros(len(y)), "b": np.zeros(len(y))} for k in MOD}
plis = []
for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xg_tr, y):
    it, ie = [train_ids[i] for i in tr], [train_ids[i] for i in te]
    US = FULL.loc[it].std().loc[lambda s: s > 1e-8].index
    s2 = SelectKBest(f_classif, k=K).fit(FULL.loc[it, US], y[tr])
    g = US[s2.get_support()]; plis.append(list(g))
    for mn, p in MOD.items():
        OOF[mn]["g"][te] = clone(p).fit(Xg_tr.iloc[tr], y[tr]).predict_proba(Xg_tr.iloc[te])[:, 1]
        OOF[mn]["b"][te] = clone(p).fit(FULL.loc[it, g], y[tr]).predict_proba(FULL.loc[ie, g])[:, 1]
print("OOF V6 :", {k: round(roc_auc_score(y, OOF[k]["g"]), 3) for k in OOF})

for nomfig, kind in [("v6_fig6_roc.png", "roc"), ("v6_fig7_pr.png", "pr")]:
    fig, axes = plt.subplots(1, 5, figsize=(15.5, 3.3))
    for ax, mn in zip(axes, MOD):
        for arm, col, lab in [("g", GUID, "guidé"), ("b", BLIND, "aveugle")]:
            if kind == "roc":
                fpr, tpr, _ = roc_curve(y, OOF[mn][arm])
                ax.plot(fpr, tpr, color=col, lw=1.9, label=f"{lab} — AUC {roc_auc_score(y, OOF[mn][arm]):.3f}")
            else:
                pr, rc, _ = precision_recall_curve(y, OOF[mn][arm])
                ax.plot(rc, pr, color=col, lw=1.9, label=f"{lab} — AP {average_precision_score(y, OOF[mn][arm]):.3f}")
        if kind == "roc": ax.plot([0, 1], [0, 1], color=GREY, lw=.9, ls=":")
        else: ax.axhline(y.mean(), color=GREY, lw=.9, ls=":"); ax.set_ylim(0, 1)
        ax.set_title(mn, fontsize=10.5, fontweight="bold", loc="left")
        ax.set_xlabel("taux de faux positifs" if kind == "roc" else "rappel")
        ax.legend(frameon=False, fontsize=7.6, loc="lower right" if kind == "roc" else "upper right")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("taux de vrais positifs" if kind == "roc" else "précision")
    fig.suptitle("Courbes ROC — prédictions hors pli, sélection aveugle imbriquée" if kind == "roc"
                 else f"Courbes précision-rappel — pointillé : taux de base ({y.mean():.1%})",
                 fontsize=11.5, fontweight="bold", x=.005, ha="left", y=1.06)
    plt.tight_layout(); plt.savefig(nomfig); plt.close()

fig, axes = plt.subplots(2, 5, figsize=(14.5, 6.0)); crows = []
for j, mn in enumerate(MOD):
    for i, (arm, t, col) in enumerate([("g", "guidé", GUID), ("b", "aveugle", BLIND)]):
        ax = axes[i, j]; cm = confusion_matrix(y, (OOF[mn][arm] >= .5).astype(int))
        cmn = cm/cm.sum(axis=1, keepdims=True)
        ax.imshow(cmn, cmap=CMAP_G if arm == "g" else "Oranges", vmin=0, vmax=1)
        for a in range(2):
            for b in range(2):
                ax.text(b, a, f"{cm[a,b]}\n{cmn[a,b]:.0%}", ha="center", va="center",
                        fontsize=9.5, color="white" if cmn[a, b] > .5 else INK)
        tn, fp, fn, tp = cm.ravel()
        P = tp/(tp+fp) if tp+fp else 0; R = tp/(tp+fn) if tp+fn else 0
        F = 2*P*R/(P+R) if P+R else 0
        crows.append(dict(modele=mn, bras=t, precision=P, rappel=R, f1=F))
        ax.set_title(f"{mn} — {t}\nP={P:.2f}  R={R:.2f}  F1={F:.2f}", fontsize=8.8, fontweight="bold", color=col)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["prédit\nnon-rép.", "prédit\nrép."], fontsize=7.2)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["non-rép.", "répond."], fontsize=7.2)
fig.suptitle("Matrices de confusion (seuil 0,50) — prédictions hors pli",
             fontsize=11.5, fontweight="bold", x=.005, ha="left", y=1.0)
plt.tight_layout(); plt.savefig("v6_fig8_confusion.png"); plt.close()
pd.DataFrame(crows).to_csv(V + "F_precision_rappel.csv", index=False)

noms = list(Xg.columns)
fig, axes = plt.subplots(1, 5, figsize=(16, 4.4))
for ax, mn in zip(axes, MOD):
    pipe = clone(MOD[mn]).fit(Xg_tr, y); mdl = pipe.named_steps["m"]
    if hasattr(mdl, "coef_"): imp, signe = mdl.coef_[0], True
    elif hasattr(mdl, "feature_importances_"): imp, signe = mdl.feature_importances_, False
    else:
        from sklearn.inspection import permutation_importance
        imp = permutation_importance(pipe, Xg_tr, y, n_repeats=10, random_state=SEED,
                                     scoring="roc_auc", n_jobs=1).importances_mean; signe = False
    o = np.argsort(np.abs(imp))[::-1][:12][::-1]
    cols_ = [GUID if imp[i] > 0 else RED for i in o] if signe else [GUID]*len(o)
    ax.barh(range(len(o)), imp[o], color=cols_, height=.68)
    ax.set_yticks(range(len(o))); ax.set_yticklabels([noms[i] for i in o], fontsize=8)
    ax.axvline(0, color=INK, lw=.8)
    sous = "coefficients (vert +, rouge −)" if signe else ("gain" if mn != "MLP" else "permutation")
    ax.set_title(f"{mn}\n{sous}", fontsize=9.5, fontweight="bold", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Interprétabilité — variables les plus influentes, pour chacun des modèles (panel guidé)",
             fontsize=11.5, fontweight="bold", x=.005, ha="left", y=1.04)
plt.tight_layout(); plt.savefig("v6_fig9_importances.png"); plt.close()

# ---------------- FIG 10 : TabPFN ----------------
tp = pd.read_csv("/mnt/user-data/uploads/V5_tabpfn_recap.csv")
fig, ax = plt.subplots(figsize=(6.6, 3.5))
lab = ["Interne\n(238)", "Held-out\n(60)", "Transfert poolé\n(508)"]
for i in range(3):
    lo, hi, d = tp.lo.iloc[i], tp.hi.iloc[i], tp.delta.iloc[i]
    c = GUID if lo > 0 else (RED if hi < 0 else GREY)
    ax.plot([i, i], [lo, hi], color=c, lw=2.4); ax.plot(i, d, "o", color=c, ms=8)
    ax.text(i+.13, d, f"{d:+.3f}", fontsize=9.5, va="center")
ax.axhline(0, color=INK, lw=1)
ax.axhline(0.191, color=RED, lw=1.2, ls="--")
ax.text(2.45, .200, "version antérieure : +0,191", color=RED, fontsize=8.4, ha="right")
ax.set_xticks(range(3)); ax.set_xticklabels(lab, fontsize=8.8)
ax.set_ylabel("ΔAUC"); ax.set_ylim(-.30, .28)
ax.set_title("TabPFN sous le protocole corrigé", fontsize=10.5, fontweight="bold", loc="left")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("v6_fig10_tabpfn.png"); plt.close()
print("figures V6 OK")
