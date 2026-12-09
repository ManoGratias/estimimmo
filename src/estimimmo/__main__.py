"""Interface en ligne de commande d'EstimImmo.

    python -m estimimmo telecharger | preparer | entrainer | evaluer | estimer | anomalies | carte | rapport
    python -m estimimmo pipeline      (refait tout, dans l'ordre)
    python -m estimimmo --help        (aide générée par argparse)

Chaque exécution écrit un journal dans logs/ ; le code de sortie vaut 0 si tout va bien, 1 sinon.
"""
import argparse
import logging
import sys
from pathlib import Path

from estimimmo.config import charger_config
from estimimmo.journal import configurer_journal

log = logging.getLogger("estimimmo")


# ---------------------------------------------------------------- une fonction par sous-commande

def cmd_telecharger(config, args):
    from estimimmo.ingestion import telecharger_tout
    telecharger_tout(config)


def cmd_preparer(config, args):
    """Parquet partitionné, rapport de volumétrie, nettoyage tracé."""
    from estimimmo.nettoyage import executer
    from estimimmo.stockage import convertir_tout
    from estimimmo.volumetrie import ecrire_rapport
    convertir_tout(config)
    ecrire_rapport(config)
    executer(config)


def cmd_entrainer(config, args):
    from estimimmo.modele import entrainer
    tableau = entrainer(config)
    colonnes = ["erreur_mediane_eur_moy", "erreur_mediane_eur_ecart", "mape_pct_moy", "a_10pct_moy", "a_20pct_moy"]
    print("\nValidation croisée temporelle (moyenne sur les plis)")
    print(tableau[colonnes].round(1).to_string())


def cmd_evaluer(config, args):
    from estimimmo.modele import evaluer
    print("\nÉvaluation finale sur le semestre de test")
    print(evaluer(config).round(1).to_string())


def cmd_estimer(config, args):
    import pandas as pd

    from estimimmo.estimation import afficher, estimer, geocoder
    from estimimmo.modele import charger_modele

    bien = {
        "type_local": args.type,
        "surface_reelle_bati": args.surface,
        "nombre_pieces_principales": args.pieces,
        "surface_terrain": args.terrain,
    }
    if args.adresse:
        reglages = config["estimation"]
        lon, lat, code_commune, libelle = geocoder(args.adresse, reglages["url_geocodage"],
                                                   reglages["essais_geocodage"], reglages["timeout_geocodage"])
        log.info("Adresse trouvée : %s (commune %s)", libelle, code_commune)
        bien.update(longitude=lon, latitude=lat, code_commune=code_commune)
    else:
        bien.update(longitude=args.lon, latitude=args.lat)

    modele, meta = charger_modele(config)
    ventes = pd.read_parquet(config["chemins"]["traite"] / "ventes.parquet")
    resultat = estimer(bien, ventes, modele, meta, config, date=args.date)
    print(afficher(resultat, bien))


def cmd_anomalies(config, args):
    from estimimmo.anomalies import executer
    executer(config)


def cmd_carte(config, args):
    from estimimmo.carte import executer
    executer(config)


def cmd_rapport(config, args):
    from estimimmo.rapport import executer
    executer(config)


ETAPES_PIPELINE = [cmd_telecharger, cmd_preparer, cmd_entrainer, cmd_evaluer, cmd_anomalies, cmd_carte, cmd_rapport]


def cmd_pipeline(config, args):
    """Refait tout dans l'ordre. Avec les graines fixées, les scores sont identiques à chaque fois."""
    for etape in ETAPES_PIPELINE:
        log.info("===== %s =====", etape.__name__.removeprefix("cmd_"))
        etape(config, args)


# ---------------------------------------------------------------- arguments

def analyser_arguments(argv=None):
    parser = argparse.ArgumentParser(prog="estimimmo", description="Estimateur de prix immobilier (données DVF).")
    parser.add_argument("--config", type=Path, default=Path("config.toml"), help="fichier de configuration")
    sous = parser.add_subparsers(dest="commande", required=True)

    sous.add_parser("telecharger", help="télécharge les fichiers DVF (reprise, réessais)")
    sous.add_parser("preparer", help="Parquet partitionné, volumétrie, nettoyage tracé")
    sous.add_parser("entrainer", help="compare les modèles en validation croisée, sauvegarde le retenu")
    sous.add_parser("evaluer", help="évaluation finale sur le semestre de test")
    sous.add_parser("anomalies", help="module : détection des ventes suspectes")
    sous.add_parser("carte", help="module : carte interactive des prix et des erreurs")
    sous.add_parser("rapport", help="rapport Markdown avec graphiques")
    sous.add_parser("pipeline", help="refait tout depuis le téléchargement")

    est = sous.add_parser("estimer", help="estime le prix d'un bien")
    est.add_argument("--type", required=True, choices=["Appartement", "Maison"])
    est.add_argument("--surface", required=True, type=float, help="surface habitable en m²")
    est.add_argument("--pieces", required=True, type=int, help="nombre de pièces principales")
    est.add_argument("--terrain", type=float, default=0.0, help="surface du terrain en m² (défaut 0)")
    lieu = est.add_mutually_exclusive_group(required=True)
    lieu.add_argument("--adresse", help='ex. "12 rue de la République, Grenoble"')
    lieu.add_argument("--lon", type=float, help="longitude (avec --lat)")
    est.add_argument("--lat", type=float, help="latitude (avec --lon)")
    est.add_argument("--date", help="date de l'estimation AAAA-MM-JJ (défaut : après la dernière vente connue)")

    args = parser.parse_args(argv)
    if args.commande == "estimer" and args.lon is not None and args.lat is None:
        parser.error("--lon demande aussi --lat")
    return args


COMMANDES = {
    "telecharger": cmd_telecharger, "preparer": cmd_preparer, "entrainer": cmd_entrainer,
    "evaluer": cmd_evaluer, "estimer": cmd_estimer, "anomalies": cmd_anomalies,
    "carte": cmd_carte, "rapport": cmd_rapport, "pipeline": cmd_pipeline,
}


def main(argv=None) -> int:
    """Point d'entrée. Renvoie le code de sortie (0 = succès, 1 = échec)."""
    args = analyser_arguments(argv)
    try:
        config = charger_config(args.config)
    except FileNotFoundError:
        print(f"ERREUR fichier de configuration introuvable : {args.config}", file=sys.stderr)
        return 1
    configurer_journal(config["chemins"]["journaux"], args.commande)
    try:
        COMMANDES[args.commande](config, args)
    except (ValueError, FileNotFoundError) as erreur:   # erreur attendue : message clair, sans trace
        log.error("%s", erreur)
        return 1
    except Exception:                                   # erreur imprévue : message + trace complète
        log.exception("Échec de la commande « %s »", args.commande)
        return 1
    log.info("Commande « %s » terminée", args.commande)
    return 0


if __name__ == "__main__":
    sys.exit(main())
