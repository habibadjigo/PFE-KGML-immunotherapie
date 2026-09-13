# -*- coding: utf-8 -*-
"""
Vérification par recherche en grille élargie (annexe A du mémoire).

Objectif : écarter l'hypothèse d'un sous-réglage des modèles à arbres.
GridSearchCV sur le train seul (238 patients, 5 plis stratifiés, seed 42),
séparément pour chaque bras (guidé / aveugle).

Résultats gelés (reproduits par ce script) :
  RF  guidé  : leaf=4, 500 arbres, sqrt(p)   -> AUC CV 0.668
  RF  aveugle: leaf=4, 200 arbres, sqrt(p)   -> AUC CV 0.564
  XGB guidé  : depth=4, 200 arbres, lr=0.1   -> AUC CV 0.627
  XGB aveugle: depth=3, 200 arbres, lr=0.05  -> AUC CV 0.553

Conclusion : même optimisés, les arbres restent sous les modèles linéaires
régularisés (~0.69-0.70 en interne) et l'ordre guidé > aveugle est préservé.
"""
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier

SEED = 42
D = "data/raw/"

Xg = pd.read_csv(D + "features_guided_panel.csv", index_col=0)
Xb = pd.read_csv(D + "features_blind_top51.csv", index_col=0)
cl = pd.read_csv(D + "imvigor210_clinical.csv").set_index("sample_id")
y = cl["binaryResponse"].map({"CR/PR": 1, "SD/PD": 0})
idx = y.dropna().index.intersection(Xg.index)
Xg, Xb, y = Xg.loc[idx], Xb.loc[idx], y.loc[idx].astype(int)
print(f"evaluable: {len(y)}  responders: {y.sum()}")

# même split scellé que le protocole principal
tr, te = train_test_split(idx, test_size=60, stratify=y, random_state=SEED)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

for arm, X in [("guided", Xg), ("blind", Xb)]:
    Xtr, ytr = X.loc[tr], y.loc[tr]
    rf = GridSearchCV(
        RandomForestClassifier(random_state=SEED, n_jobs=2),
        {"n_estimators": [200, 500], "min_samples_leaf": [1, 2, 4],
         "max_features": ["sqrt", 0.2]},
        cv=cv, scoring="roc_auc", n_jobs=2).fit(Xtr, ytr)
    print("RF ", arm, rf.best_params_, "CV AUC =", round(rf.best_score_, 3))

try:
    from xgboost import XGBClassifier
    for arm, X in [("guided", Xg), ("blind", Xb)]:
        Xtr, ytr = X.loc[tr], y.loc[tr]
        xgb = GridSearchCV(
            XGBClassifier(random_state=SEED, eval_metric="logloss",
                          scale_pos_weight=float((ytr == 0).sum() / (ytr == 1).sum()),
                          n_jobs=2),
            {"max_depth": [2, 3, 4], "n_estimators": [100, 200, 400],
             "learning_rate": [0.05, 0.1]},
            cv=cv, scoring="roc_auc", n_jobs=2).fit(Xtr, ytr)
        print("XGB", arm, xgb.best_params_, "CV AUC =", round(xgb.best_score_, 3))
except ImportError:
    print("xgboost non installé — pip install xgboost")
