# KGML API — résultats gelés en service

Petit service **FastAPI + Docker** qui expose les résultats **gelés** du projet
KGML (Knowledge-Guided Machine Learning pour la prédiction de la réponse à
l'immunothérapie) et sert un tableau de bord interactif qui les consomme.

> **Lecture seule, aucun recalcul.** Chaque endpoint *lit* un CSV figé du projet
> et le renvoie en JSON. Le pipeline scientifique n'est jamais réexécuté : les
> chiffres sont exactement ceux du mémoire.

## Lancer

### En local (Python 3.11+)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make serve            # ou : uvicorn app.main:app --port 8000
```

Puis ouvrir <http://localhost:8000> (dashboard) et <http://localhost:8000/docs>
(documentation interactive de l'API, générée automatiquement).

### Avec Docker

```bash
make up               # docker compose up --build
# ou
docker build -t kgml-api .
docker run -p 8000:8000 kgml-api
```

## Endpoints

| Méthode | Route | Renvoie | Source gelée |
|--------|-------|---------|--------------|
| GET | `/` | le tableau de bord (HTML) | — |
| GET | `/health` | état + liste des CSV chargés | — |
| GET | `/api/summary` | tout en un appel (pour le dashboard) | tous |
| GET | `/api/main` | résultat principal (ΔAUC, IC, p, I²) | `FINAL_bio_vs_random.csv` |
| GET | `/api/cohorts` | AUC guidé/aveugle par cohorte | `AUDIT_auc_par_cohorte.csv` |
| GET | `/api/models` | ΔAUC par modèle (+ TabPFN) | `AUDIT_meta_regle_bh.csv` |
| GET | `/api/models-baseline` | AUC moyenne Blind→Guided par modèle | `AUDIT_transfert_regle.csv` |
| GET | `/api/random-control` | 100 panels aléatoires + panel biologique | `FINAL_random100.csv` |
| GET | `/api/local-vs-external` | local vs externe (RF vs linéaire) | `F_interne.csv` |
| GET | `/api/genes` | les 51 gènes, 5 axes | définition du guide |

## Résultat central

En transfert externe (6 cohortes indépendantes, 508 patients, 4 cancers), le
panel **guidé** par la biologie gagne **+0,161 d'AUC** sur le panel **aveugle**
(IC 95 % [+0,056 ; +0,266], p = 0,0027, 5/6 cohortes). Un contrôle par 100
panels aléatoires (p empirique = 0,0099) montre que le gain vient du **contenu
biologique**, pas de la seule réduction de dimension.

## Arborescence

```
KGML_API/
├── app/
│   ├── main.py          # API FastAPI (lecture seule des CSV gelés)
│   ├── data/            # CSV gelés du projet
│   └── static/
│       └── index.html   # tableau de bord (consomme /api/summary)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── Makefile
└── README.md
```

## Note scientifique

Ce service est un **outil de présentation et de reproductibilité**, pas un
dispositif clinique. Les chiffres sont figés ; il n'entraîne ni ne prédit rien
en direct. Il rend simplement les résultats du mémoire consultables et
vérifiables via une API propre.
