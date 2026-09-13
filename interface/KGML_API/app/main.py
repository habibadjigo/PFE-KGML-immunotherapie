# -*- coding: utf-8 -*-
"""
API KGML — sert les résultats GELÉS du projet en lecture seule.
Chaque endpoint LIT un CSV figé et le renvoie en JSON. Aucun recalcul du
pipeline : on agrège/relaye uniquement des valeurs déjà produites et gelées.
"""
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import csv, statistics

DATA = Path(__file__).parent / "data"
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="KGML API", version="1.0",
              description="Résultats gelés du PFE KGML — lecture seule, aucun recalcul.")


def read_csv(name):
    with open(DATA / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


# ---- source de vérité : le panel guidé (méthode, constante documentée) ----
SIGNATURES = {
    "GEP":  dict(dir="up",   role="favorise",   status="reproduite", src="Ayers 2017",
                 mech="tumeur inflammée, infiltrée en LT",
                 genes=["CCL5","CD27","CD274","CD276","CD8A","CMKLR1","CXCL9","CXCR6","HLA-DQA1",
                        "HLA-DRB1","HLA-E","IDO1","LAG3","NKG7","PDCD1LG2","PSMB10","STAT1","TIGIT"]),
    "CD8":  dict(dir="up",   role="favorise",   status="curee",      src="Mariathasan 2018",
                 mech="lymphocytes T CD8 effecteurs",
                 genes=["CD8A","CD8B","GZMA","GZMB","GZMK","IFNG","EOMES","TBX21"]),
    "CYT":  dict(dir="up",   role="favorise",   status="reproduite", src="Rooney 2015",
                 mech="activite cytolytique",
                 genes=["GZMA","PRF1"]),
    "TGF-b":dict(dir="down", role="defavorise", status="curee",      src="Mariathasan 2018",
                 mech="exclusion immunitaire (stroma fibreux)",
                 genes=["TGFB1","TGFBR2","ACTA2","ACTG2","ADAM12","COMP","FBN1","FN1","GREM1","SPARC",
                        "TAGLN","THBS2","VCAN","COL4A1","COL5A1","COL5A2","COL6A2","COL6A3","COL8A1"]),
    "Treg": dict(dir="free", role="libre",      status="curee",      src="Sakaguchi 2008",
                 mech="lymphocytes T regulateurs",
                 genes=["FOXP3","IL2RA","CTLA4","IKZF2","TNFRSF18","TNFRSF4"]),
}
# TabPFN (modele de fondation, protocole final) — valeur gelee (VERIF_tabpfn_6cohortes / MASTER)
TABPFN_META = dict(model="TabPFN", delta=0.166, lo=0.033, hi=0.299, p=0.0143, label="p=0,014", star=True)


@app.get("/health")
def health():
    return {"status": "ok", "mode": "frozen-readonly", "csv_files": sorted(p.name for p in DATA.glob("*.csv"))}


@app.get("/api/main")
def main_result():
    r = read_csv("FINAL_bio_vs_random.csv")[0]
    return {"delta": f(r["delta"]), "lo": f(r["lo"]), "hi": f(r["hi"]), "p": f(r["p"]),
            "I2": f(r["I2"]), "pos": int(f(r["pos"])), "auc_guided": f(r["auc_a"]),
            "auc_blind": f(r["auc_b"]), "n_patients": 508, "n_cohorts": 6,
            "source": "FINAL_bio_vs_random.csv"}


@app.get("/api/cohorts")
def cohorts():
    out = []
    for r in read_csv("AUDIT_auc_par_cohorte.csv"):
        out.append({"cohort": r["cohorte"], "cancer": r["cancer"], "n": int(f(r["n"])),
                    "auc_guided": round(f(r["auc_guide"]), 3), "auc_blind": round(f(r["auc_aveugle"]), 3)})
    out.sort(key=lambda x: x["auc_guided"], reverse=True)
    return {"cohorts": out, "source": "AUDIT_auc_par_cohorte.csv"}


@app.get("/api/models")
def models():
    out = []
    for r in read_csv("AUDIT_meta_regle_bh.csv"):
        q = f(r["q_BH"])
        out.append({"model": r["modele"], "delta": round(f(r["delta"]), 3),
                    "lo": round(f(r["lo"]), 3), "hi": round(f(r["hi"]), 3),
                    "q_BH": round(q, 3) if q is not None else None,
                    "sig": q is not None and q < 0.05, "star": False})
    out.append({**TABPFN_META, "sig": True})
    out.sort(key=lambda x: x["delta"], reverse=True)
    return {"models": out, "note": "BH sur 5 modeles regles ; TabPFN evalue separement",
            "source": "AUDIT_meta_regle_bh.csv + VERIF_tabpfn_6cohortes.csv"}


@app.get("/api/random-control")
def random_control():
    vals = [round(f(r["delta_random"]), 4) for r in read_csv("FINAL_random100.csv")]
    bio = f(read_csv("FINAL_bio_vs_random.csv")[0]["ecart_moyen_bio"])
    pemp = f(read_csv("FINAL_bio_vs_random.csv")[0]["p_empirique"])
    n_ge = sum(1 for v in vals if v >= bio)
    return {"values": vals, "n": len(vals), "mean": round(statistics.mean(vals), 4),
            "min": round(min(vals), 4), "max": round(max(vals), 4),
            "biological": round(bio, 4), "n_random_ge_bio": n_ge, "p_empirical": round(pemp, 4),
            "source": "FINAL_random100.csv + FINAL_bio_vs_random.csv"}


@app.get("/api/models-baseline")
def models_baseline():
    """AUC moyenne Blind vs Guided par modele (agregation des cohortes gelees)."""
    g, b = {}, {}
    for r in read_csv("AUDIT_transfert_regle.csv"):
        m = r["model"]
        if f(r.get("auc_guided")) is not None:
            g.setdefault(m, []).append(f(r["auc_guided"]))
            b.setdefault(m, []).append(f(r["auc_blind"]))
    order = ["LogReg", "ElasticNet", "MLP", "RandomForest", "XGBoost"]
    out = [{"model": m, "auc_blind": round(statistics.mean(b[m]), 3),
            "auc_guided": round(statistics.mean(g[m]), 3),
            "is_tree": m in ("RandomForest", "XGBoost")} for m in order if m in g]
    return {"models": out, "source": "AUDIT_transfert_regle.csv (moyenne par modele)"}


@app.get("/api/local-vs-external")
def local_vs_external():
    internal = {r["model"]: f(r["auc_guided"]) for r in read_csv("F_interne.csv")}
    ext = models_baseline()["models"]
    ext_g = {m["model"]: m["auc_guided"] for m in ext}
    rows = [
        {"model": "Random Forest", "local": round(internal["RandomForest"], 3),
         "external": ext_g["RandomForest"], "collapses": True},
        {"model": "Modele lineaire", "local": round(internal["LogReg"], 3),
         "external": ext_g["LogReg"], "collapses": False},
    ]
    return {"rows": rows, "source": "F_interne.csv + AUDIT_transfert_regle.csv"}


@app.get("/api/genes")
def genes():
    axes = []
    for name, s in SIGNATURES.items():
        axes.append({"axis": name, "n_genes": len(s["genes"]), "direction": s["dir"],
                     "role": s["role"], "status": s["status"], "source": s["src"],
                     "mechanism": s["mech"], "genes": s["genes"]})
    total = sum(a["n_genes"] for a in axes)
    return {"axes": axes, "occurrences": total, "shared": ["CD8A", "GZMA"],
            "unique_genes": 51, "source": "protocole_V6.py::SIGNATURES (definition du guide)"}


@app.get("/api/summary")
def summary():
    """Tout en un appel — pour le dashboard."""
    return {"main": main_result(), "cohorts": cohorts()["cohorts"], "models": models()["models"],
            "random": random_control(), "baseline": models_baseline()["models"],
            "local": local_vs_external()["rows"], "genes": genes()}


# ---- frontend statique ----
app.mount("/", StaticFiles(directory=str(STATIC), html=True), name="static")
