"""Lecture de config.toml : le seul endroit où sont réglés chemins et paramètres."""
import tomllib
from pathlib import Path


def charger_config(chemin="config.toml"):
    """Lit config.toml et renvoie un dictionnaire.

    Les chemins de la section [chemins] sont transformés en objets Path,
    relatifs au dossier qui contient config.toml (la racine du projet).
    """
    chemin = Path(chemin)
    with open(chemin, "rb") as f:          # tomllib exige un fichier ouvert en binaire
        config = tomllib.load(f)
    racine = chemin.resolve().parent
    config["chemins"] = {nom: racine / valeur for nom, valeur in config["chemins"].items()}
    return config
