"""Tests de l'ingestion : réessai et détection d'un fichier abîmé."""
import gzip

import pytest

from estimimmo.ingestion import fichier_valide
from estimimmo.reessai import reessayer


def test_reessayer_reussit_apres_deux_echecs():
    appels = []

    @reessayer(essais=4, attente=0, exceptions=(ConnectionError,))
    def api():
        appels.append(1)
        if len(appels) < 3:
            raise ConnectionError("serveur indisponible")
        return "ok"

    assert api() == "ok"
    assert len(appels) == 3


def test_reessayer_abandonne_apres_le_dernier_essai():
    appels = []

    @reessayer(essais=4, attente=0, exceptions=(ConnectionError,))
    def api():
        appels.append(1)
        raise ConnectionError("toujours en panne")

    with pytest.raises(ConnectionError):
        api()
    assert len(appels) == 4


def test_fichier_valide_detecte_un_gzip_tronque(tmp_path):
    complet = tmp_path / "complet.csv.gz"
    with gzip.open(complet, "wb") as f:
        f.write(b"id_mutation,valeur_fonciere\n" + b"2025-1,100000\n" * 5000)
    tronque = tmp_path / "tronque.csv.gz"
    tronque.write_bytes(complet.read_bytes()[: complet.stat().st_size // 2])

    assert fichier_valide(complet)
    assert not fichier_valide(tronque)
    assert not fichier_valide(tmp_path / "absent.csv.gz")
