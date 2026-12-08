"""Décorateur de réessai avec attente exponentielle (repris de l'exercice 1)."""
import functools
import logging
import time

log = logging.getLogger(__name__)


def reessayer(essais=4, attente=1.0, exceptions=(ConnectionError,)):
    """Rappelle la fonction après chaque erreur de `exceptions`, en doublant l'attente.

    Différences avec l'exercice 1 :
    - on choisit quelles erreurs déclenchent un réessai (`exceptions`) ;
    - on journalise avec logging au lieu de print.
    """
    def decorateur(fonction):
        @functools.wraps(fonction)
        def enveloppe(*args, **kwargs):
            delai = attente
            for i in range(1, essais + 1):
                try:
                    return fonction(*args, **kwargs)
                except exceptions as erreur:
                    if i == essais:
                        raise  # plus d'essai : l'erreur remonte
                    log.warning("Échec %d/%d (%s), nouvel essai dans %.1f s", i, essais, erreur, delai)
                    time.sleep(delai)
                    delai *= 2
        return enveloppe
    return decorateur
