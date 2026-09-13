# R/ — Préparation des données d'entraînement (provenance IMvigor210)

Ce dossier documente **comment la matrice transcriptomique d'entraînement a été extraite**
du package R officiel. Il permet de régénérer `imvigor210_counts.csv` (non inclus, ~31 000
gènes × 348 patients) de façon exacte et reproductible.

## Fichiers
- `01_extraction_data.R` — script d'extraction (téléchargement + untar du package).
- `extraction_session.Rhistory` — session R complète et commentée (les commandes réellement
  exécutées, jusqu'au `write.csv` des trois tables).
- `PFE_immunotherapie.Rproj`, `.gitignore` — scaffolding du projet R d'origine.

## Étapes (résumé de `extraction_session.Rhistory`)
```r
# 1. Package officiel Genentech (Mariathasan et al., Nature 2018)
url <- "http://research-pub.gene.com/IMvigor210CoreBiologies/packageVersions/IMvigor210CoreBiologies_1.0.0.tar.gz"
options(timeout = 600)
download.file(url, "IMvigor210CoreBiologies_1.0.0.tar.gz", mode = "wb")
install.packages("IMvigor210CoreBiologies_1.0.0.tar.gz", repos = NULL, type = "source")

# 2. Charger l'objet cds (gènes et patients alignés par construction)
untar("IMvigor210CoreBiologies_1.0.0.tar.gz", exdir = "imvigor_pkg")
load("imvigor_pkg/IMvigor210CoreBiologies/data/cds.RData")

cnt  <- cds@assayData$counts      # comptages : gènes (lignes) x patients (colonnes)
pdat <- cds@phenoData@data        # clinique
fdat <- cds@featureData@data      # annotation gènes (symbol, entrez_id, length)
rownames(cnt) <- make.unique(as.character(fdat$symbol))

# 3. Export -> à placer dans ../data/raw/
write.csv(cnt,  "imvigor210_counts.csv")     # <- LE fichier manquant à régénérer
write.csv(pdat, "imvigor210_clinical.csv")
write.csv(fdat, "imvigor210_genes.csv")
```

## Note
`imvigor210_genes.csv` (annotation) et une version traitée de `imvigor210_clinical.csv`
(colonnes `sample_id`, `responder`) sont **déjà** dans `../data/raw/` et suffisent à
`scripts/reproduce_main.py`. Seule la matrice `imvigor210_counts.csv` doit être régénérée
par ce script si l'on veut relancer `scripts/final_experiment.py` de bout en bout.
Dépendances R : Bioconductor (`Biobase`), et le package `IMvigor210CoreBiologies`.
