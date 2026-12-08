"""Tests des caractéristiques : la preuve que le voisinage n'utilise pas le futur."""
import numpy as np
import pandas as pd

from estimimmo.caracteristiques import prix_m2_voisinage


def vente(id_mutation, date, prix_m2, commune="38185"):
    """Une vente de 100 m² ; on règle le prix au m² directement."""
    return {
        "id_mutation": id_mutation, "date_mutation": pd.Timestamp(date),
        "code_commune": commune, "code_departement": commune[:2],
        "valeur_fonciere": prix_m2 * 100.0, "surface_reelle_bati": 100.0,
    }


def test_voisinage_sans_fuite_temporelle():
    """Le voisinage d'une vente ne dépend ni d'elle-même, ni du même jour, ni du futur."""
    ventes = pd.DataFrame([
        vente("passe1", "2024-01-10", 2_000),
        vente("passe2", "2024-02-10", 3_000),
        vente("cible", "2024-03-10", 4_000),
        vente("meme_jour", "2024-03-10", 90_000),   # même jour que la cible : doit être ignorée
        vente("futur", "2024-04-10", 90_000),       # après la cible : doit être ignorée
    ])
    voisinage = prix_m2_voisinage(ventes, "365D", min_ventes=1)
    cible = voisinage[ventes["id_mutation"] == "cible"].iloc[0]
    assert cible == 2_500                           # médiane de 2 000 et 3 000 seulement

    # Preuve directe : retirer les ventes du jour même et du futur ne change rien
    sans_futur = ventes[ventes["id_mutation"].isin(["passe1", "passe2", "cible"])]
    assert prix_m2_voisinage(sans_futur, "365D", min_ventes=1).iloc[-1] == cible


def test_voisinage_repli_sur_le_departement():
    """Moins de `min_ventes` ventes passées dans la commune : on prend le département."""
    ventes = pd.DataFrame([
        vente("autre_commune", "2024-01-10", 5_000, commune="38001"),
        vente("cible", "2024-03-10", 4_000, commune="38185"),   # aucune vente passée à 38185
    ])
    voisinage = prix_m2_voisinage(ventes, "365D", min_ventes=1)
    assert voisinage.iloc[1] == 5_000               # la seule vente passée du département 38
    assert np.isnan(voisinage.iloc[0])              # la toute première vente n'a pas de passé
