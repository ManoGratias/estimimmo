"""Tests des 5 règles de nettoyage, sur de petits tableaux construits à la main.

Lance : python -m pytest   (depuis la racine du projet)
"""
import numpy as np
import pandas as pd
import pytest

from estimimmo.nettoyage import (
    r1_garder_ventes,
    r2_regrouper_par_mutation,
    r3_champs_presents,
    r4_surface_minimale,
    r5_prix_m2_plausible,
    seuils_prix_m2,
)


def ligne(**valeurs):
    """Une ligne DVF « par défaut » : une maison de 100 m² vendue 200 000 €.

    On ne précise dans chaque test que ce qui change par rapport à ce défaut.
    """
    defaut = {
        "id_mutation": "M1", "date_mutation": pd.Timestamp("2024-03-01"), "annee": 2024,
        "nature_mutation": "Vente", "valeur_fonciere": 200_000.0,
        "code_departement": "38", "code_commune": "38185", "nom_commune": "Grenoble",
        "id_parcelle": "P1", "type_local": "Maison", "surface_reelle_bati": 100.0,
        "nombre_pieces_principales": 4, "nature_culture": "sols", "surface_terrain": 500.0,
        "longitude": 5.72, "latitude": 45.19,
    }
    return {**defaut, **valeurs}


def tableau(*lignes):
    return pd.DataFrame(list(lignes))


# ------------------------------------------------------------------- R1

def test_r1_garde_seulement_les_ventes_simples():
    df = tableau(
        ligne(id_mutation="A", nature_mutation="Vente"),
        ligne(id_mutation="B", nature_mutation="Vente en l'état futur d'achèvement"),
        ligne(id_mutation="C", nature_mutation="Echange"),
    )
    assert list(r1_garder_ventes(df)["id_mutation"]) == ["A"]


# ------------------------------------------------------------------- R2

def test_r2_logement_recopie_compte_une_seule_fois():
    # Même maison recopiée parce que le terrain a deux natures de culture
    df = tableau(
        ligne(nature_culture="sols", surface_terrain=900.0),
        ligne(nature_culture="jardins", surface_terrain=1100.0),
    )
    ventes = r2_regrouper_par_mutation(df)
    assert len(ventes) == 1                         # une seule vente…
    assert ventes.loc[0, "valeur_fonciere"] == 200_000  # …avec un prix NON additionné


def test_r2_vente_de_plusieurs_logements_retiree():
    df = tableau(
        ligne(id_parcelle="P1", surface_reelle_bati=100.0),
        ligne(id_parcelle="P2", surface_reelle_bati=60.0),   # un 2e logement distinct
    )
    assert r2_regrouper_par_mutation(df).empty


def test_r2_vente_avec_local_commercial_retiree():
    df = tableau(
        ligne(type_local="Maison"),
        ligne(type_local="Local industriel. commercial ou assimilé", surface_reelle_bati=40.0),
    )
    assert r2_regrouper_par_mutation(df).empty


def test_r2_terrain_somme_des_parcelles_distinctes_et_dependance():
    df = tableau(
        ligne(type_local="Maison", id_parcelle="P1", surface_terrain=300.0),
        ligne(type_local="Dépendance", id_parcelle="P1", surface_terrain=300.0,   # P1 recopiée
              surface_reelle_bati=np.nan, nombre_pieces_principales=0),
        ligne(type_local=None, id_parcelle="P2", surface_terrain=200.0,           # 2e parcelle
              surface_reelle_bati=np.nan, nombre_pieces_principales=None),
    )
    vente = r2_regrouper_par_mutation(df).iloc[0]
    assert vente["surface_terrain"] == 500      # 300 + 200, et non 300 + 300 + 200
    assert vente["avec_dependance"]


# ------------------------------------------------------------------- R3

def test_r3_vente_sans_coordonnees_retiree():
    ventes = tableau(ligne(id_mutation="A"), ligne(id_mutation="B", longitude=np.nan))
    assert list(r3_champs_presents(ventes)["id_mutation"]) == ["A"]


# ------------------------------------------------------------------- R4

@pytest.mark.parametrize("surface, gardee", [(8.0, False), (9.0, True), (10.0, True)])
def test_r4_limite_exacte_de_surface(surface, gardee):
    ventes = tableau(ligne(surface_reelle_bati=surface))
    assert (len(r4_surface_minimale(ventes, 9)) == 1) == gardee


# ------------------------------------------------------------------- R5

def test_r5_seuils_sans_fuite_temporelle():
    """Une vente APRÈS debut_test ne doit pas influencer les seuils."""
    passe = [ligne(id_mutation=f"P{i}", valeur_fonciere=v, date_mutation=pd.Timestamp("2024-06-01"))
             for i, v in enumerate([100_000.0, 200_000.0, 300_000.0])]          # 1000 à 3000 €/m²
    futur = ligne(id_mutation="F", valeur_fonciere=5_000_000.0,                # 50 000 €/m²
                  date_mutation=pd.Timestamp("2025-09-01"))
    ventes = tableau(*passe, futur)

    seuils = seuils_prix_m2(ventes, "2025-07-01", q_bas=0.0, q_haut=1.0)
    assert seuils.loc[("38", "Maison"), "haut"] == 3_000    # le max du PASSÉ, pas 50 000

    # Et la vente du futur, hors seuils, est bien écartée par R5
    assert "F" not in set(r5_prix_m2_plausible(ventes, seuils)["id_mutation"])
