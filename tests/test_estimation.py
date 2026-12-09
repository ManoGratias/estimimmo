"""Tests de la validation des entrées, du voisinage à l'estimation et de la commande estimer."""
import pandas as pd
import pytest

from estimimmo.__main__ import main
from estimimmo.caracteristiques import prix_m2_voisinage
from estimimmo.estimation import distance_km, valider_bien, voisinage_a_date
from estimimmo.modele import ReferenceNaive, sauvegarder

BIEN = {"type_local": "Appartement", "surface_reelle_bati": 45.0, "nombre_pieces_principales": 2,
        "surface_terrain": 0.0, "longitude": 5.72, "latitude": 45.19}


# ------------------------------------------------------------------- validation des données saisies

@pytest.mark.parametrize("champ, valeur", [
    ("type_local", "Château"),
    ("surface_reelle_bati", 3.0),
    ("nombre_pieces_principales", 0),
    ("latitude", 5.72),            # latitude et longitude inversées : hors de France
])
def test_valider_bien_refuse_une_entree_invalide(champ, valeur):
    with pytest.raises(ValueError):
        valider_bien({**BIEN, champ: valeur}, surface_min=9, surface_max=1000, pieces_max=30)


def test_valider_bien_accepte_un_bien_correct():
    valider_bien(BIEN, surface_min=9, surface_max=1000, pieces_max=30)   # ne doit rien lever


def test_distance_grenoble_chambery():
    assert distance_km(5.7245, 45.1885, 5.9178, 45.5646) == pytest.approx(45, abs=3)


# ------------------------------------------------------------------- même voisinage à l'entraînement et à l'estimation

def test_voisinage_identique_a_l_entrainement_et_a_l_estimation():
    """Le prix de voisinage calculé pour estimer doit suivre exactement la règle de l'entraînement."""
    dates = pd.to_datetime(["2024-01-05", "2024-02-10", "2024-02-10", "2024-03-01", "2024-05-20"])
    ventes = pd.DataFrame({"date_mutation": dates, "code_commune": "38185", "code_departement": "38",
                           "valeur_fonciere": [200_000.0, 250_000.0, 300_000.0, 180_000.0, 400_000.0],
                           "surface_reelle_bati": 100.0})
    a_l_entrainement = prix_m2_voisinage(ventes, "365D", min_ventes=1)
    for i, date in enumerate(dates[1:], start=1):
        a_l_estimation = voisinage_a_date(ventes, "38185", "38", date, "365D", min_ventes=1)
        assert a_l_estimation == a_l_entrainement.iloc[i]


# ------------------------------------------------------------------- la commande estimer, de bout en bout

@pytest.fixture
def projet_miniature(tmp_path):
    """Un projet complet en miniature : config, 30 ventes, un modèle sauvegardé."""
    config_toml = (tmp_path / "config.toml")
    config_toml.write_text("""
[chemins]
brut = "data/raw"
interim = "data/interim"
traite = "data/processed"
modeles = "models"
rapports = "reports"
journaux = "logs"
[nettoyage]
surface_min = 9
[caracteristiques]
fenetre_voisinage = "365D"
min_ventes_commune = 5
[modele]
nom_fichier = "modele_prix"
[estimation]
couverture = 0.8
comparables = 5
ecart_surface = 0.3
mois_comparables = 24
url_geocodage = "https://exemple.invalid/"
essais_geocodage = 1
timeout_geocodage = 1
surface_max = 1000
pieces_max = 30
""", encoding="utf-8")
    ventes = pd.DataFrame({
        "date_mutation": pd.date_range("2025-01-01", periods=30, freq="7D"),
        "code_commune": "38185", "code_departement": "38", "nom_commune": "Grenoble",
        "type_local": "Appartement", "surface_reelle_bati": [40.0 + i for i in range(30)],
        "nombre_pieces_principales": 2, "valeur_fonciere": [120_000.0 + 3_000 * i for i in range(30)],
        "longitude": 5.72, "latitude": 45.19, "surface_terrain": 0.0,
    })
    (tmp_path / "data/processed").mkdir(parents=True)
    ventes.to_parquet(tmp_path / "data/processed/ventes.parquet")
    from estimimmo.config import charger_config
    config = charger_config(config_toml)
    modele = ReferenceNaive().fit(ventes, ventes["valeur_fonciere"])
    sauvegarder(modele, {"fourchette": {"couverture_visee": 0.8, "rapport_bas": 0.8, "rapport_haut": 1.2}}, config)
    return config_toml


def test_commande_estimer_renvoie_prix_fourchette_comparables(projet_miniature, capsys):
    code = main(["--config", str(projet_miniature), "estimer", "--type", "Appartement",
                 "--surface", "50", "--pieces", "2", "--lon", "5.72", "--lat", "45.19"])
    sortie = capsys.readouterr().out
    assert code == 0
    assert "Prix estimé" in sortie and "Fourchette" in sortie
    assert sortie.count("Grenoble") == 5          # les 5 ventes comparables


def test_commande_estimer_entree_invalide_code_de_sortie_1(projet_miniature):
    code = main(["--config", str(projet_miniature), "estimer", "--type", "Appartement",
                 "--surface", "2", "--pieces", "1", "--lon", "5.72", "--lat", "45.19"])
    assert code == 1


def test_bien_hors_des_departements_du_modele_refuse(projet_miniature):
    """Toulouse (31) avec un modèle entraîné sur l'Isère (38) : refus clair, pas d'estimation absurde."""
    import pandas as pd

    from estimimmo.config import charger_config
    from estimimmo.estimation import estimer
    from estimimmo.modele import charger_modele

    config = charger_config(projet_miniature)
    modele, meta = charger_modele(config)
    ventes = pd.read_parquet(config["chemins"]["traite"] / "ventes.parquet")
    bien = {**BIEN, "longitude": 1.44, "latitude": 43.60, "code_commune": "31555"}
    with pytest.raises(ValueError, match="hors des départements"):
        estimer(bien, ventes, modele, meta, config)


def test_configuration_absente_code_de_sortie_1(tmp_path):
    assert main(["--config", str(tmp_path / "absent.toml"), "telecharger"]) == 1
