# KGML — Prédire la réponse à l'immunothérapie par Knowledge-Guided Machine Learning

**Un panel de 51 gènes choisi sur la biologie généralise mieux, en transfert externe, qu'un panel choisi par les seules données — démontré par une expérience contrôlée Blind vs Guided sur 6 cohortes indépendantes.**

Habiba Djigo · AIVANCITY, Programme Grande École · Encadrante : Anuradha Kar · 2026

![Aperçu du simulateur](docs/apercu_simulateur.png)

---

## Aperçu

La question du projet est simple : est-ce qu'injecter de la connaissance biologique dans un modèle de prédiction de réponse à l'immunothérapie apporte quelque chose, une fois les effets confondants contrôlés ? Pour y répondre, deux modèles strictement identiques sont comparés — même algorithme, même réglage, même protocole — et ne différent que sur **un seul point** : le choix des 51 gènes. Le premier (Guided) les choisit à partir de cinq signatures immunitaires connues ; le second (Blind) les choisit par sélection statistique supervisée. Les deux sont entraînés sur une cohorte (IMvigor210), figés, puis appliqués à six cohortes externes jamais vues (508 patients, 4 cancers).

## Ce qui distingue ce projet

1. **Une comparaison contrôlée, pas une démonstration.** Blind et Guided ne différent que par le choix des variables ; tout le reste est identique. L'écart mesuré est donc attribuable à ce seul choix.
2. **Validation externe réelle.** Le modèle est gelé avant de voir la moindre cohorte externe. La performance rapportée est celle du transfert, pas de la validation croisée interne.
3. **Résultats négatifs assumés.** Le panel guidé n'est pas gagnant partout : sur deux cohortes (Liu, Riaz) il reste au niveau du hasard, et le score n'est pas calibré pour un usage clinique. Ces limites sont montrées, pas cachées.
4. **Interprétabilité exacte.** Pour chaque patient, la contribution de chaque gène au score est la décomposition exacte du modèle linéaire, pas une approximation.
5. **Un simulateur pour voir l'usage.** Une interface autonome met en scène le modèle sur de vrais patients externes : score, profil biologique, gènes moteurs, puis comparaison à la réponse réellement observée.

## Résultat principal (gelé)

> **Transfert externe, 6 cohortes indépendantes, n = 508.**
> Panel guidé (51 gènes de 5 signatures immunitaires) contre panel aveugle supervisé,
> régression logistique C = 0,01.
>
> **ΔAUC = +0,161 [+0,056 ; +0,266] · p = 0,0027 · I² = 59 % · 5/6 cohortes positives.**
> AUC externe moyenne : **Guided 0,643 contre Blind 0,481.**
> Contrôle : sur 100 panels aléatoires de 51 gènes, aucun n'atteint la performance
> relative du panel biologique (percentile 100, p empirique = 0,0099).

<p align="center"><img src="figures/fig_headline.png" alt="AUC externe moyenne : Guided 0,643 contre Blind 0,481, ecart +0,161" width="440"></p>

Message scientifique : la connaissance biologique n'améliore pas la discrimination *dans* le domaine d'entraînement, mais améliore la **transférabilité externe**, de façon **dépendante du modèle** : elle profite aux modèles **linéaires régularisés** et au modèle de fondation **TabPFN** (6/6 cohortes), pas aux **ensembles d'arbres**. L'avantage vient du **choix des variables**, pas d'une modification de la fonction de perte.

Le contrôle central : sur 100 panels de 51 gènes tirés au hasard, aucun n'atteint le panel biologique.

<p align="center"><img src="figures/fig_random.png" alt="Distribution des 100 panels aleatoires ; le panel biologique (+0,162) est au-dela de tous" width="620"></p>

L'avantage n'est pas uniforme d'une cohorte à l'autre, et les échecs (Liu, Riaz) sont montrés, pas cachés.

<p align="center"><img src="figures/fig_percohort.png" alt="AUC par cohorte, panel guide contre panel aveugle" width="640"></p>

## Le simulateur

`interface/Simulateur_KGML.html` s'ouvre par un simple double-clic, sans serveur ni installation. On choisit un patient d'une cohorte externe, on lance l'analyse, et le modèle guidé gelé affiche un score, le profil des cinq axes immunitaires, les gènes qui ont orienté le score, puis — sur demande — la réponse réellement observée. Le script `interface/construire_simulateur.py` régénère la page à partir du modèle gelé : tout est pré-calculé en Python, la page ne fait qu'afficher. C'est un prototype de recherche, non destiné à un usage clinique.

## Architecture du dépôt

```
Projet_KGML/
├── README.md
├── requirements.txt
├── notebook/
│   ├── KGML_Blind_vs_Guided.ipynb     ← notebook de bout en bout (EDA, entraînement, transfert, XAI)
│   ├── TabPFN_6cohortes_Colab.ipynb   ← vérification TabPFN (GPU, sur Colab)
│   └── v6/                            ← CSV gelés lus par les notebooks
├── scripts/
│   ├── reproduce_main.py              ← reproduit les AUC par cohorte + sauvegarde le modèle
│   ├── calibration_exploratoire.py    ← analyse exploratoire calibration / sensibilité
│   ├── final_experiment.py            ← protocole gelé du +0,161
│   ├── xai.py                         ← analyses SHAP
│   └── ...                            ← scripts gelés du projet
├── model/
│   ├── model_guided_logreg.pkl        ← Pipeline sklearn (StandardScaler + LogReg C=0,01)
│   ├── model_blind_logreg.pkl
│   ├── genes_guided_51.txt            ← 51 gènes guidés
│   ├── genes_blind_51.txt             ← 51 gènes aveugles
│   └── external_predictions.pkl       ← prédictions par patient (5 cohortes)
├── results/                           ← CSV de résultats GELÉS (source de vérité)
│   ├── MASTER_RESULTS_FINAL.csv
│   ├── FINAL_bio_vs_random.csv        ← résultat principal +0,161 + contrôle 100 panels
│   ├── AUDIT_auc_par_cohorte.csv      ← AUC guided/blind par cohorte
│   └── ...
├── interpretability/                  ← analyses SHAP / interprétabilité
├── figures/                           ← figures finales
├── interface/
│   ├── Simulateur_KGML.html           ← simulateur patient autonome (prêt à ouvrir)
│   ├── construire_simulateur.py       ← reconstruit l'interface à partir du modèle gelé
│   ├── Simulateur_KGML_template.html  ← gabarit (structure + style)
│   └── KGML_API/                      ← version serveur optionnelle (FastAPI + Docker)
├── R/                                 ← préparation des données d'entraînement (IMvigor210)
├── data/
│   ├── raw/                           ← données brutes (non publiées sur GitHub, voir ci-dessous)
│   └── README_donnees.md              ← sources et récupération des jeux de données
└── docs/
    ├── LISEZMOI.md
    └── apercu_simulateur.png
```

## Prise en main

Depuis la racine `Projet_KGML/`.

**Environnement**
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Le cœur (résultat principal, calibration, notebook, simulateur) ne demande que numpy, pandas, scipy, scikit-learn et matplotlib. `torch`, `xgboost` et `shap` ne servent qu'aux comparaisons de modèles et aux analyses d'interprétabilité.

**Reproduire les AUC par cohorte et sauvegarder le modèle**
```bash
python scripts/reproduce_main.py
```
Entraîne Guided et Blind sur IMvigor210, applique aux cohortes externes disponibles, compare les AUC aux valeurs gelées, et écrit le modèle et les listes de gènes dans `model/`.

**Ouvrir le simulateur**
```bash
xdg-open interface/Simulateur_KGML.html      # ou double-clic dans un navigateur
```

**Reconstruire le simulateur à partir du modèle**
```bash
python interface/construire_simulateur.py
```

**Exécuter le notebook**
```bash
jupyter lab notebook/KGML_Blind_vs_Guided.ipynb
```

## Ce qui est reproductible, gelé, ou non fourni

| Élément | État |
|---|---|
| Résultat principal +0,161 (6 cohortes) | gelé dans `results/` (recalcul complet : 2 fichiers d'expression manquants) |
| AUC par cohorte, 5/6 cohortes | reproductible ici (`reproduce_main.py`, validé contre les valeurs gelées) |
| 6ᵉ cohorte IMmotion150 | expression non fournie → non reproductible (voir `data/README_donnees.md`) |
| Modèle + scaler + 51 gènes | régénérés par `reproduce_main.py` |
| Contrôle 100 panels, méta-analyse, correction BH | gelés dans `results/` |
| SHAP / interprétabilité | CSV dans `interpretability/`, régénérables via `scripts/xai.py` |
| Calibration / sensibilité | reproductible (`calibration_exploratoire.py`), exploratoire |
| Simulateur patient | autonome, s'ouvre dans un navigateur |

Aucune donnée ni aucun résultat n'a été recréé artificiellement. Les valeurs manquantes sont documentées avec leur source, pas comblées. Graine fixée (`random_state = 42`) : les scripts sont déterministes.

## Données

Le dossier `data/raw/` contient des jeux de données publiés par d'autres équipes de recherche (Liu, Kim, Gide, Riaz, Rose, IMvigor210). Ils ne sont **pas** redistribués sur ce dépôt. `data/README_donnees.md` liste chaque jeu et sa source publique pour reconstituer `data/raw/` après un clone.

## Avertissement

Prototype de recherche. Le score produit n'est pas une probabilité clinique calibrée, et rien dans ce dépôt n'est destiné au diagnostic, à la prescription ou à une décision clinique.

## Licence

Code sous licence MIT (voir `LICENSE`). Les données restent la propriété des études d'origine, sous leurs licences respectives, et ne sont pas couvertes par cette licence.
