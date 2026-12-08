"""Jalon 1 — Conversion des CSV DVF en Parquet partitionné par année et département.

Lance : python -m estimimmo.stockage   (depuis la racine du projet)
"""
import logging

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from estimimmo.config import charger_config

log = logging.getLogger(__name__)

# Types explicites des 40 colonnes DVF : rien n'est laissé à la devinette de pandas.
# Règle : un CODE reste du texte (« 01001 » ne doit pas devenir 1001, « 2A » n'est pas un nombre),
# une MESURE devient un nombre. « Int64 » (majuscule) = entier qui accepte les valeurs manquantes.
TEXTE = "str"
TYPES = {
    "id_mutation": TEXTE,
    "numero_disposition": TEXTE,
    "nature_mutation": TEXTE,
    "valeur_fonciere": "float64",
    "adresse_numero": TEXTE,
    "adresse_suffixe": TEXTE,
    "adresse_nom_voie": TEXTE,
    "adresse_code_voie": TEXTE,
    "code_postal": TEXTE,
    "code_commune": TEXTE,
    "nom_commune": TEXTE,
    "code_departement": TEXTE,
    "ancien_code_commune": TEXTE,
    "ancien_nom_commune": TEXTE,
    "id_parcelle": TEXTE,
    "ancien_id_parcelle": TEXTE,
    "numero_volume": TEXTE,
    "lot1_numero": TEXTE,
    "lot1_surface_carrez": "float64",
    "lot2_numero": TEXTE,
    "lot2_surface_carrez": "float64",
    "lot3_numero": TEXTE,
    "lot3_surface_carrez": "float64",
    "lot4_numero": TEXTE,
    "lot4_surface_carrez": "float64",
    "lot5_numero": TEXTE,
    "lot5_surface_carrez": "float64",
    "nombre_lots": "Int64",
    "code_type_local": TEXTE,
    "type_local": TEXTE,
    "surface_reelle_bati": "float64",
    "nombre_pieces_principales": "Int64",
    "code_nature_culture": TEXTE,
    "nature_culture": TEXTE,
    "code_nature_culture_speciale": TEXTE,
    "nature_culture_speciale": TEXTE,
    "surface_terrain": "float64",
    "longitude": "float64",
    "latitude": "float64",
}
DATES = ["date_mutation"]

# Les deux colonnes de partition, avec leur type : elles deviennent des dossiers
# (annee=2025/code_departement=73/) et doivent être relues avec ces mêmes types.
PARTITIONS = pa.schema([("annee", pa.int16()), ("code_departement", pa.string())])


def lire_csv_dvf(chemin):
    """Lit un fichier DVF (.csv.gz) avec les types explicites."""
    return pd.read_csv(chemin, dtype=TYPES, parse_dates=DATES)


def convertir_tout(config):
    """Convertit chaque CSV brut (année, département) en une partition Parquet."""
    dossier_brut = config["chemins"]["brut"]
    dossier_parquet = config["chemins"]["interim"]

    for annee in config["donnees"]["annees"]:
        for departement in config["donnees"]["departements"]:
            source = dossier_brut / str(annee) / f"{departement}.csv.gz"
            df = lire_csv_dvf(source)
            df["annee"] = annee
            # delete_matching : si la partition existe déjà, elle est remplacée
            # (relancer le script ne crée jamais de doublons).
            df.to_parquet(
                dossier_parquet,
                partition_cols=["annee", "code_departement"],
                index=False,
                existing_data_behavior="delete_matching",
            )
            log.info("%s/%s : %d lignes converties en Parquet", annee, departement, len(df))


def lire_parquet(config, filtres=None):
    """Relit le Parquet partitionné, en gardant le type des colonnes de partition.

    Sans `partitioning`, pyarrow devinerait que code_departement=07 est l'entier 7.
    `filtres` : par ex. [("code_departement", "==", "73")] ne lit que ce dossier.
    """
    partitionnement = ds.partitioning(PARTITIONS, flavor="hive")
    return pd.read_parquet(config["chemins"]["interim"], partitioning=partitionnement, filters=filtres)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(name)s : %(message)s")
    convertir_tout(charger_config())
