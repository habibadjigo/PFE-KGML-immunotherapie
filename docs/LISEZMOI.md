# Où faut-il injecter la connaissance biologique ?

**Machine learning aveugle contre machine learning guidé — prédiction de la réponse à l'immunothérapie**
Habiba Djigo · AIVANCITY · août 2026

---

## Le résultat en trois phrases

La connaissance biologique sert à un seul endroit du modèle : le choix des variables d'entrée. Sur les
cancers jamais vus, un panel de 51 gènes issus de signatures immunitaires apporte **+0,166 d'AUC** contre
une sélection statistique, et ce gain dépasse de quatre écarts-types ce qu'apportent des panels tirés au
hasard. Injectée ailleurs — dans l'architecture, dans une variable dérivée, dans l'initialisation — la même
connaissance n'apporte rien de spécifique.

Le corollaire est plus surprenant : la sélection statistique sur le transcriptome entier atteint **0,468**
d'AUC hors du domaine d'entraînement, c'est-à-dire **moins bien que le hasard**. Elle retient des gènes de
cycle cellulaire et apprend un raccourci propre au cancer de la vessie.

---

## Ce qui a été testé, et ce qui a résisté

Chaque résultat positif a été soumis au même contrôle : remplacer la biologie par du hasard et regarder si
le résultat change.

| Ce qui est remplacé par du hasard | Vrai | Aléatoire | Verdict |
|---|---|---|---|
| Panel de 51 gènes | **+0,166** | +0,066 ± 0,025 | **tient** — 4 écarts-types |
| Masque gène→signature | +0,044 | −0,074 à +0,095 | **ne tient pas** — c'est la parcimonie |
| Prior de poids (λ réglé sur le train) | 0,664 | 0,549 permuté · 0,631 nul | **tient** — le sens, pas l'amplitude |

---

## Les chiffres

### Sur le cancer d'entraînement — aucun avantage démontrable

| Modèle | Guidé | Aveugle | ΔAUC | p |
|---|---|---|---|---|
| Random Forest | 0,699 | 0,608 | +0,091 | 0,054 |
| ElasticNet | 0,701 | 0,614 | +0,086 | 0,064 |
| Rég. logistique | 0,690 | 0,610 | +0,080 | 0,090 |
| TabPFN | 0,664 | 0,591 | +0,073 | 0,161 |
| MLP | 0,650 | 0,594 | +0,057 | 0,271 |
| SignatureNet | 0,647 | 0,595 | +0,052 | 0,283 |
| XGBoost | 0,644 | 0,609 | +0,035 | 0,491 |

Positif partout, significatif nulle part. Obtenus trois fois, sur deux fichiers de données différents.

### Sur les autres cancers — 6 cohortes, 508 patients

| Modèle | ΔAUC | IC 95 % | I² | q (BH) | Cohortes + |
|---|---|---|---|---|---|
| ElasticNet | +0,149 | [+0,035 ; +0,264] | 66 % | **0,037** | 5/6 |
| Rég. logistique | +0,138 | [+0,022 ; +0,255] | 68 % | **0,047** | 5/6 |
| SignatureNet | +0,124 | [+0,047 ; +0,201] | 12 % | **0,012** | **6/6** |
| TabPFN | +0,084 | [−0,032 ; +0,200] | 67 % | 0,216 | 5/6 |
| Random Forest | +0,072 | [−0,014 ; +0,159] | 17 % | 0,177 | 4/6 |
| XGBoost | +0,017 | — | 69 % | 0,817 | 3/6 |
| MLP | −0,023 | — | 51 % | 0,784 | 3/6 |

Par cohorte : Kim +0,162 · Rose +0,145 · Gide +0,134 · Liu +0,102 · IMmotion150 +0,060 · **Riaz −0,177**.

### Ablation — le modèle le plus simple gagne

| Variante, mêmes 51 gènes guidés | AUC externe |
|---|---|
| Variables guidées + régression logistique | **0,632** |
| Réseau dense comparable | 0,580 |
| Masque seul | 0,540 |
| Masque + contraintes de signe | 0,526 |
| Aveugle supervisé | 0,468 |

### Stabilité de la sélection

| Espace de recherche | Jaccard | Gènes distincts |
|---|---|---|
| Transcriptome entier | 0,046 | 1 674 |
| Prior biologique (51 candidats) | 0,407 | 48 |

Dans le prior : TGFB1 97 %, IFNG 92 %, CXCL9 89 %, STAT1 82 %, TGFBR2 78 %, LAG3 68 %.

---

## Résultats négatifs, conservés

- **Le prior n'aide pas davantage quand les données sont rares.** L'écart croît avec n : +0,028 à 50
  patients, +0,164 à 238 (corrélation +0,869, p = 0,025).
- **Les biomarqueurs de routine égalent le modèle.** TMB + PD-L1 : AUC 0,728 contre 0,701 pour le panel
  guidé. Le transcriptome n'ajoute rien au-dessus.
- **Riaz contredit l'hypothèse** sur cinq modèles sur sept. Le prétraitement anti-CTLA-4 n'explique pas :
  l'aveugle reste devant chez les naïfs comme chez les prétraités.
- **Liu n'a pas de signal biologique** : toutes les corrélations signature/réponse y sont entre +0,04 et
  +0,10, et le signe de TGF-β s'inverse.
- **Le modèle hybride et l'initialisation guidée** ne font pas mieux que les variables seules.

---

## Trois défauts corrigés en cours de projet

1. **Fuite de sélection** — SelectKBest ajusté avant la validation croisée. Biais mesuré : +0,179 d'AUC.
2. **Fichier de données désaligné** — les symboles de gènes ne correspondaient pas aux valeurs. Preuve sur
   un patient : CXCL9 vaut 2,21 dans le panel de référence, 141 dans l'export R, 0 dans le fichier suspect.
3. **Absence de comparateur clinique** — corrigée, et le résultat est défavorable.

Quatre chiffres spectaculaires sont tombés en conséquence : +0,305, +0,103, une AUC interne de 0,789 et un
gain TabPFN de +0,191.

---

## Contenu

| Fichier | Description |
|---|---|
| `Rapport_KGML.docx` / `.pdf` | rapport complet, 13 pages. Dans Word : clic droit sur le sommaire → Mettre à jour les champs |
| `Soutenance_KGML.pptx` | 25 slides |
| `Notebook_KGML.ipynb` | notebook exécuté |
| `Interface_KGML.html` | autonome, à ouvrir dans un navigateur |
| `figures/` | figures PNG 150 dpi |
| `resultats/` | tous les CSV, dont `MASTER_RESULTS.csv` (76 lignes : hypothèse, statut, bras, AUC, IC, p, q, graine) |
| `scripts/` | régénèrent tout depuis les données brutes |

## Pour tout régénérer

Placer les 16 fichiers de données dans `./data_v5/`, puis :

```
python3 scripts/protocole_V6.py        # interne, held-out
python3 scripts/transfert_V6.py        # transfert externe
python3 scripts/stabilite_V6.py        # stabilité de sélection
python3 scripts/signaturenet_transfert.py
python3 scripts/kgml_grille.py         # les six points d'injection
python3 scripts/audit_1.py             # audit structurel
python3 scripts/audit_2.py             # contrôles négatifs
python3 scripts/audit_3.py             # courbes d'apprentissage, invariance, ablation
python3 scripts/lambda_train.py        # réglage du prior sur le train
python3 scripts/figures_V6.py
python3 scripts/figures_kgml.py
```

## Ce qui reste

Le mémoire. Le matériau est là ; il reste à l'écrire, avec un chapitre de positionnement appuyé sur
Cun & Fröhlich (2012), Venet (2011), Haury (2011), PathTIGR (2026) et PathHDNN (2025) — des travaux qui
retrouvent le même résultat dans d'autres contextes : le prior biologique n'améliore pas la discrimination,
il transforme la stabilité et la généralisation.
