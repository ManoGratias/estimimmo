"""Journal de chaque exécution : console + un fichier horodaté dans logs/."""
import logging
from datetime import datetime


def configurer_journal(dossier, commande):
    """Messages horodatés vers la console ET vers logs/estimimmo_<commande>_<date>.log."""
    dossier.mkdir(parents=True, exist_ok=True)
    fichier = dossier / f"estimimmo_{commande}_{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s : %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(fichier, encoding="utf-8")],
        force=True,   # remplace une configuration précédente (utile dans les tests)
    )
    return fichier
