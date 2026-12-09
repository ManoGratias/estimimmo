"""Tests du découpage, de la référence naïve et des métriques."""
import pandas as pd
import pytest

from estimimmo.modele import ReferenceNaive, decouper_temporel, metriques


def test_metriques_sur_un_cas_calcule_a_la_main():
    m = metriques([100_000, 200_000, 400_000], [110_000, 150_000, 400_000])
    assert m["erreur_mediane_eur"] == 10_000          # erreurs : 10 000, 50 000, 0
    assert m["mape_pct"] == pytest.approx(100 * (0.10 + 0.25 + 0) / 3)
    assert m["a_10pct"] == pytest.approx(200 / 3)      # 2 estimations sur 3 à ±10 %
    assert m["a_20pct"] == pytest.approx(200 / 3)


def test_decoupage_temporel_sans_chevauchement():
    donnees = pd.DataFrame({"date_mutation": pd.to_datetime(
        ["2025-06-29", "2025-06-30", "2025-07-01", "2025-12-31"])})
    entrainement, test = decouper_temporel(donnees, "2025-07-01")
    assert entrainement["date_mutation"].max() < pd.Timestamp("2025-07-01")
    assert test["date_mutation"].min() == pd.Timestamp("2025-07-01")
    assert len(entrainement) + len(test) == len(donnees)


def test_reference_naive_commune_puis_repli_departement():
    X = pd.DataFrame({"code_commune": ["38185", "38185", "38001"],
                      "code_departement": ["38", "38", "38"],
                      "surface_reelle_bati": [100.0, 100.0, 50.0]})
    y = [200_000, 300_000, 50_000]                     # 2 000 et 3 000 €/m² à 38185 ; 1 000 à 38001
    modele = ReferenceNaive().fit(X, y)
    nouveaux = pd.DataFrame({"code_commune": ["38185", "38999"], "code_departement": ["38", "38"],
                             "surface_reelle_bati": [10.0, 10.0]})
    # 38185 : médiane 2 500 €/m² ; 38999 inconnue -> médiane du département (2 000 €/m²)
    assert list(modele.predict(nouveaux)) == [25_000, 20_000]
