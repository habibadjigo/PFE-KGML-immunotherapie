# Données du projet — ce qui est inclus, ce qui est optionnel

> Sur GitHub, le dossier `data/raw/` n'est pas publié (données de cohortes publiées
> par d'autres équipes, voir sources plus bas). Dans le paquet du projet (archive .zip),
> les fichiers nécessaires sont présents et le projet tourne tel quel. Pour reconstituer
> `data/raw/` après un clone GitHub, télécharger les jeux depuis les sources indiquées ci-dessous.

**Le projet tourne tel quel.** `scripts/reproduce_main.py`, `scripts/calibration_exploratoire.py`
et le notebook s'exécutent avec les fichiers présents dans `data/raw/`. Aucun téléchargement
n'est nécessaire pour reproduire les résultats.

Deux fichiers d'expression volumineux ne sont **pas** dans le paquet. Ils ne sont **pas
nécessaires** à la reproduction ; ils ne servent qu'à un recalcul « depuis zéro ». Voici
exactement de quoi il s'agit.

---

## 1. Données incluses et utilisables

### Cohorte d'entraînement — IMvigor210 (vessie, anti-PD-L1)
| Fichier | Contenu |
|---|---|
| `imvigor210_clinical.csv` | clinique + labels (`sample_id`, `responder`) — utilisé par les scripts |
| `imvigor210_genes.csv` | annotation des 31 286 gènes (symbol, entrez_id, length) |
| `features_guided_panel.csv` | **expression des 51 gènes guidés** × 348 patients |
| `features_blind_top51.csv` | **expression des 51 gènes aveugles** × 348 patients |

> Les deux matrices de features **sont** l'expression IMvigor210 restreinte aux gènes réellement
> utilisés par les modèles. C'est suffisant pour entraîner Guided et Blind et reproduire les
> AUC gelées (`reproduce_main.py`).

### 5 cohortes externes (expression + labels)
| Cohorte | Expression | Labels |
|---|---|---|
| Rose (vessie) | `GSE176307_salmon_tpm_gene_matrix.tsv.gz` | `ITRP_clinical.csv` |
| Kim (gastrique) | `Kim_counts.txt` | `Kim_clinic.txt` |
| Liu (mélanome) | `Liu_counts.txt` | `Liu_clinic.txt` |
| Gide (mélanome) | `gide_expression_logtpm_centered.csv` | `gide_clinical.csv` |
| Riaz (mélanome) | `riaz_counts.csv` | `riaz_clinical.csv` |

### 6ᵉ cohorte externe — IMmotion150 (rein)
| Fichier | Contenu |
|---|---|
| `rcc_iatlas_immotion150_2018_clinical_data.tsv` | clinique **seulement** (expression non incluse) |

---

## 2. Fichiers optionnels NON inclus (non nécessaires à la reproduction)

### a) `imvigor210_counts.csv` — matrice complète des ~31 000 gènes
- **À quoi ça sert :** uniquement à re-dérouler la sélection aveugle (`SelectKBest`) *depuis
  le transcriptome entier*, dans le script d'origine `scripts/final_experiment.py`.
- **Pourquoi ce n'est pas nécessaire :** les 51 gènes de chaque bras sont déjà fournis
  (`features_*.csv`). Les modèles et les AUC se reproduisent sans la matrice complète.
- **Comment la régénérer (exact) :** `R/README.md` — package R officiel
  `IMvigor210CoreBiologies v1.0.0`, `load(cds.RData)`, `write.csv(cds@assayData$counts, …)`.

### b) Expression IMmotion150 (`data_mrna_seq_tpm.txt`)
- **À quoi ça sert :** recalculer la 6ᵉ cohorte *depuis le brut*.
- **Pourquoi ce n'est pas bloquant :** le résultat officiel **+0,161 sur 6 cohortes / n=508**
  est figé dans `results/FINAL_bio_vs_random.csv` (produit quand la matrice était disponible).
  `reproduce_main.py` revalide 5 cohortes sur 6 ; IMmotion150 est la seule non re-jouable ici.
- **Où la récupérer :** cBioPortal / CRI iAtlas — étude *mRCC IMmotion150* (McDermott et al.,
  2018), filtrée sur `ICI Drug = Atezolizumab`.

---

## Résumé en une ligne
Rien ne manque pour reproduire le projet. Les deux fichiers absents sont des matrices
d'expression *complètes* — l'une régénérable par script R, l'autre à télécharger — utiles
seulement pour un recalcul intégral, pas pour les résultats gelés ni pour `reproduce_main.py`.
