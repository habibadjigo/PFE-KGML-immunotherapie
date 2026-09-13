# -*- coding: utf-8 -*-
"""
calibration_exploratoire.py — ANALYSE EXPLORATOIRE (option B)
============================================================
Calibration & point de fonctionnement du modèle Guided sur les cohortes
externes disponibles (5 cohortes, n=343 ; IMmotion150 non incluse).

Reproduit les chiffres de la slide backup B8 :
  - Brier POOLÉ : brut 0,240 · recalibration source→externe 0,289 · recalib. locale 0,195
  - sensibilité / spécificité par cohorte après recalibration + seuil locaux

Nature : EXPLORATOIRE. La recalibration locale utilise des labels de la
population cible (validation croisée intra-cohorte). Le modèle N'EST PAS
prêt pour un usage clinique — voir README et rapport.

Prérequis : lancer d'abord `python scripts/reproduce_main.py`
            (génère model/external_predictions.pkl et le modèle sauvegardé).

Usage : python scripts/calibration_exploratoire.py
"""
import os, pickle, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SEED = 42
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW  = os.path.join(ROOT, "data", "raw"); MOD = os.path.join(ROOT, "model")

preds = pickle.load(open(os.path.join(MOD, "external_predictions.pkl"), "rb"))
model_guided = pickle.load(open(os.path.join(MOD, "model_guided_logreg.pkl"), "rb"))

# held-out IMvigor210 (source) pour la recalibration "source -> externe"
Xg = pd.read_csv(os.path.join(RAW, "features_guided_panel.csv"), index_col=0)
clin = pd.read_csv(os.path.join(RAW, "imvigor210_clinical.csv")).set_index("sample_id")
ya = clin.loc[Xg.index, "responder"]; mm = ya.notna(); Xg = Xg[mm.values]
y = pd.to_numeric(ya[mm]).astype(int).to_numpy()
_, ho = train_test_split(np.arange(len(y)), test_size=60, stratify=y, random_state=SEED)
yho = y[ho]; pho = model_guided.predict_proba(Xg.iloc[ho])[:, 1]

brier = lambda y, s: float(np.mean((s - y) ** 2))
def ss(y, s, t):
    p = (s >= t).astype(int)
    tp = ((p==1)&(y==1)).sum(); tn=((p==0)&(y==0)).sum(); fp=((p==1)&(y==0)).sum(); fn=((p==0)&(y==1)).sum()
    return (tp/(tp+fn) if tp+fn else 0.), (tn/(tn+fp) if tn+fp else 0.)

# ---- (1) recalibration SOURCE -> EXTERNE (isotonic ajustée sur le held-out) ----
iso_src = IsotonicRegression(out_of_bounds="clip").fit(pho, yho)
ally, raw, src = [], [], []
for nm, d in preds.items():
    ally += list(d["y"]); raw += list(d["p_guided"]); src += list(iso_src.predict(d["p_guided"]))
ally, raw, src = np.array(ally), np.array(raw), np.array(src)

# ---- (2) recalibration LOCALE par cohorte (isotonic + seuil, CV intra-cohorte) ----
print("=" * 74)
print("Recalibration LOCALE par cohorte (labels de la population cible, 5-fold)")
print("=" * 74)
print(f"{'cohorte':8s} {'n':>4} {'AUC':>5} | {'Brier brut':>10} {'Brier local':>11} | {'sens*':>6} {'spéc*':>6}")
loc_all = []; loc_y = []
for nm, d in preds.items():
    y_, p_ = d["y"], d["p_guided"]
    cal = np.zeros_like(p_); thr = []
    for tri, tei in StratifiedKFold(5, shuffle=True, random_state=0).split(p_, y_):
        if len(np.unique(y_[tri])) < 2:
            cal[tei] = p_[tei]; continue
        iso = IsotonicRegression(out_of_bounds="clip").fit(p_[tri], y_[tri])
        cal[tei] = iso.predict(p_[tei])
        ts = np.linspace(0.1, 0.9, 81)
        thr.append(max(ts, key=lambda t: sum(ss(y_[tri], iso.predict(p_[tri]), t)) - 1))
    t = float(np.median(thr)); s = ss(y_, cal, t)
    loc_all += list(cal); loc_y += list(y_)
    print(f"{nm:8s} {len(y_):4d} {roc_auc_score(y_,p_):5.2f} | {brier(y_,p_):10.3f} {brier(y_,cal):11.3f} | {s[0]:6.2f} {s[1]:6.2f}")
loc_all = np.array(loc_all); loc_y = np.array(loc_y)

print("\n" + "-" * 74)
print("Comparaison POOLÉE du score de Brier (n=%d, 5 cohortes) :" % len(ally))
print(f"  brut (aucune recalibration)      : {brier(ally, raw):.3f}")
print(f"  recalibration source -> externe  : {brier(ally, src):.3f}   (empire : ne se transfère pas)")
print(f"  recalibration locale par cohorte : {brier(loc_y, loc_all):.3f}   <- valeur retenue")
print(f"  référence (prévalence)           : {brier(ally, np.full_like(raw, ally.mean())):.3f}")
print(f"  AUC poolé (inchangé par recalibration) : {roc_auc_score(ally, raw):.3f}")
print("\nConclusion : la calibration ne se transfère pas d'un cancer à l'autre ;")
print("elle se récupère avec des labels locaux, là où le modèle discrimine.")
