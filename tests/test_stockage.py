"""Validation des données ingérées : les types explicites sont bien appliqués à la lecture du CSV DVF."""
import gzip

import pandas as pd

from estimimmo.stockage import TYPES, lire_csv_dvf


def test_lecture_dvf_types_explicites(tmp_path):
    """Un code reste du texte (zéro initial, Corse), une mesure devient un nombre, la date une date."""
    colonnes = list(TYPES) + ["date_mutation"]
    ligne = {c: "" for c in colonnes}
    ligne.update(id_mutation="2025-1", date_mutation="2025-03-14", nature_mutation="Vente",
                 valeur_fonciere="150000.5", code_commune="01001", code_departement="2A",
                 surface_reelle_bati="45", nombre_pieces_principales="2", longitude="5.72", latitude="45.19")
    chemin = tmp_path / "dvf.csv.gz"
    with gzip.open(chemin, "wt", encoding="utf-8") as f:
        pd.DataFrame([ligne]).to_csv(f, index=False)

    df = lire_csv_dvf(chemin)
    assert df.loc[0, "code_commune"] == "01001"         # le zéro initial n'est pas perdu
    assert df.loc[0, "code_departement"] == "2A"        # la Corse ne fait pas planter la lecture
    assert df.loc[0, "valeur_fonciere"] == 150_000.5
    assert pd.api.types.is_datetime64_any_dtype(df["date_mutation"])
    assert str(df["nombre_pieces_principales"].dtype) == "Int64"
    assert pd.isna(df.loc[0, "surface_terrain"])        # champ vide -> manquant, pas 0
