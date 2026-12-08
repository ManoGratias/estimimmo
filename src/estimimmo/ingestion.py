"""Jalon 1 — Téléchargement des fichiers DVF.

Lance : python -m estimimmo.ingestion   (depuis la racine du projet)
"""
import gzip
import logging
import time
from datetime import datetime

import requests

from estimimmo.config import charger_config
from estimimmo.reessai import reessayer

log = logging.getLogger(__name__)

# Erreurs réseau qui justifient un nouvel essai
ERREURS_RESEAU = (requests.ConnectionError, requests.Timeout, requests.HTTPError)


def configurer_journal(dossier):
    """Messages horodatés vers la console ET vers un fichier propre à cette exécution."""
    dossier.mkdir(parents=True, exist_ok=True)
    fichier = dossier / f"ingestion_{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s : %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(fichier, encoding="utf-8")],
    )


def fichier_valide(chemin):
    """Vrai si le fichier existe, n'est pas vide et se décompresse jusqu'au bout."""
    if not chemin.exists() or chemin.stat().st_size == 0:
        return False
    try:
        with gzip.open(chemin, "rb") as f:
            while f.read(1 << 20):   # lit par morceaux de 1 Mo jusqu'à la fin
                pass
        return True
    except (OSError, EOFError):      # fichier tronqué ou corrompu
        return False


def telecharger_fichier(url, destination, timeout):
    """Télécharge `url` vers `destination` par morceaux, sans tout garder en mémoire.

    On écrit d'abord dans un fichier « .part », renommé seulement à la fin :
    un téléchargement interrompu ne laisse jamais un faux fichier complet.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporaire = destination.with_name(destination.name + ".part")
    with requests.get(url, stream=True, timeout=timeout) as reponse:
        reponse.raise_for_status()   # erreur HTTP (404, 500…) -> exception
        with open(temporaire, "wb") as f:
            for morceau in reponse.iter_content(chunk_size=1 << 20):
                f.write(morceau)
    temporaire.replace(destination)


def telecharger_tout(config):
    """Télécharge chaque couple (année, département) de config.toml. Renvoie les chemins."""
    donnees, reglages = config["donnees"], config["telechargement"]
    dossier_brut = config["chemins"]["brut"]

    # Le décorateur est appliqué ici, car ses réglages viennent de config.toml :
    # c'est l'équivalent de @reessayer(essais=..., attente=...) au-dessus de la fonction.
    telecharger = reessayer(
        essais=reglages["essais"], attente=reglages["attente"], exceptions=ERREURS_RESEAU
    )(telecharger_fichier)

    chemins = []
    for annee in donnees["annees"]:
        for departement in donnees["departements"]:
            destination = dossier_brut / str(annee) / f"{departement}.csv.gz"
            chemins.append(destination)

            if fichier_valide(destination):
                log.info("%s/%s : déjà présent et valide, ignoré", annee, departement)
                continue

            url = donnees["url_modele"].format(annee=annee, departement=departement)
            debut = time.perf_counter()
            telecharger(url, destination, reglages["timeout"])
            duree = time.perf_counter() - debut
            taille = destination.stat().st_size / 1e6
            log.info("%s/%s : %.1f Mo téléchargés en %.1f s", annee, departement, taille, duree)

    log.info("%d fichiers prêts dans %s", len(chemins), dossier_brut)
    return chemins


if __name__ == "__main__":
    config = charger_config()
    configurer_journal(config["chemins"]["journaux"])
    telecharger_tout(config)
