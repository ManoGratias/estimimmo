"""Jalon 1 — Rapport de volumétrie : lignes et taille sur disque, CSV contre Parquet.

Lance : python -m estimimmo.volumetrie   (depuis la racine du projet)
"""
import gzip
import logging

import pandas as pd
import pyarrow.parquet as pq

from estimimmo.config import charger_config

log = logging.getLogger(__name__)


def taille_decompressee(chemin_gz):
    """Taille en octets du CSV une fois décompressé (lu en flux, sans tout charger)."""
    total = 0
    with gzip.open(chemin_gz, "rb") as f:
        while morceau := f.read(1 << 20):
            total += len(morceau)
    return total


def mesurer_partition(config, annee, departement):
    """Renvoie un dictionnaire : lignes et tailles (Mo) pour une partition."""
    csv_gz = config["chemins"]["brut"] / str(annee) / f"{departement}.csv.gz"
    dossier = config["chemins"]["interim"] / f"annee={annee}" / f"code_departement={departement}"
    fichiers_parquet = list(dossier.glob("*.parquet"))

    return {
        "annee": annee,
        "departement": departement,
        # Le nombre de lignes est lu dans les métadonnées Parquet : aucune donnée chargée.
        "lignes": sum(pq.ParquetFile(f).metadata.num_rows for f in fichiers_parquet),
        "csv_gz_mo": csv_gz.stat().st_size / 1e6,
        "csv_mo": taille_decompressee(csv_gz) / 1e6,
        "parquet_mo": sum(f.stat().st_size for f in fichiers_parquet) / 1e6,
    }


def tableau_volumetrie(config):
    """Un DataFrame : une ligne par partition, plus une ligne de total."""
    lignes = [
        mesurer_partition(config, annee, departement)
        for annee in config["donnees"]["annees"]
        for departement in config["donnees"]["departements"]
    ]
    df = pd.DataFrame(lignes)
    df["annee"] = df["annee"].astype(str)   # texte, pour pouvoir y écrire « Total »
    total =df[["lignes", "csv_gz_mo", "csv_mo", "parquet_mo"]].sum()
    df.loc[len(df)] = {"annee": "Total", "departement": "", **total.to_dict()}
    # Combien de fois Parquet est plus petit que le CSV décompressé
    df["ratio_csv_parquet"] = df["csv_mo"] / df["parquet_mo"]
    return df


def en_markdown(df):
    """Transforme le tableau en tableau Markdown (sans bibliothèque supplémentaire)."""
    entetes = ["Année", "Dép.", "Lignes", "CSV.gz (Mo)", "CSV (Mo)", "Parquet (Mo)", "CSV / Parquet"]
    lignes = [
        "| " + " | ".join(entetes) + " |",
        "|" + "---|" * len(entetes),
    ]
    for _, r in df.iterrows():
        lignes.append(
            f"| {r.annee} | {r.departement} | {int(r.lignes):,} | {r.csv_gz_mo:.1f} | "
            f"{r.csv_mo:.1f} | {r.parquet_mo:.1f} | × {r.ratio_csv_parquet:.1f} |".replace(",", " ")
        )
    return "\n".join(lignes)


def ecrire_rapport(config):
    """Calcule la volumétrie, l'affiche et l'enregistre dans reports/volumetrie.md."""
    df = tableau_volumetrie(config)
    texte = "# Volumétrie des données DVF\n\n" + en_markdown(df) + "\n"
    dossier = config["chemins"]["rapports"]
    dossier.mkdir(parents=True, exist_ok=True)
    chemin = dossier / "volumetrie.md"
    chemin.write_text(texte, encoding="utf-8")
    print(texte)
    log.info("Rapport de volumétrie écrit dans %s", chemin)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(name)s : %(message)s")
    ecrire_rapport(charger_config())
