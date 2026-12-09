"""Jalon 4 — Estimer un bien : prix, fourchette et 5 ventes comparables.

Utilisé par : python -m estimimmo estimer --type Appartement --surface 45 --pieces 2 --adresse "..."
"""
import logging

import numpy as np
import pandas as pd
import requests

from estimimmo.caracteristiques import CARACTERISTIQUES
from estimimmo.nettoyage import LOGEMENTS
from estimimmo.reessai import reessayer

log = logging.getLogger(__name__)

# Rectangle qui contient la France métropolitaine (garde-fou contre des coordonnées inversées)
LON_MIN, LON_MAX, LAT_MIN, LAT_MAX = -5.5, 10.0, 41.0, 51.5


# ---------------------------------------------------------------- validation des entrées

def valider_bien(bien, surface_min, surface_max, pieces_max):
    """Vérifie les caractéristiques saisies ; lève ValueError avec un message clair."""
    if bien["type_local"] not in LOGEMENTS:
        raise ValueError(f"type de bien inconnu : {bien['type_local']!r} (attendu : {', '.join(LOGEMENTS)})")
    if not surface_min <= bien["surface_reelle_bati"] <= surface_max:
        raise ValueError(f"surface invraisemblable : {bien['surface_reelle_bati']} m² "
                         f"(attendu entre {surface_min} et {surface_max})")
    if not 1 <= bien["nombre_pieces_principales"] <= pieces_max:
        raise ValueError(f"nombre de pièces invraisemblable : {bien['nombre_pieces_principales']}")
    if bien.get("surface_terrain", 0) < 0:
        raise ValueError("la surface de terrain ne peut pas être négative")
    if not (LON_MIN <= bien["longitude"] <= LON_MAX and LAT_MIN <= bien["latitude"] <= LAT_MAX):
        raise ValueError(f"coordonnées hors de France métropolitaine : "
                         f"longitude {bien['longitude']}, latitude {bien['latitude']}")


# ---------------------------------------------------------------- adresse -> coordonnées

def geocoder(adresse, url, essais, timeout):
    """Adresse -> (longitude, latitude, code commune, libellé) avec l'API Adresse (data.gouv).

    Réessaie en cas d'erreur réseau (même décorateur que le téléchargement).
    """
    @reessayer(essais=essais, attente=1.0, exceptions=(requests.ConnectionError, requests.Timeout))
    def appeler():
        reponse = requests.get(url, params={"q": adresse, "limit": 1}, timeout=timeout)
        reponse.raise_for_status()
        return reponse.json()

    resultats = appeler().get("features", [])
    if not resultats:
        raise ValueError(f"adresse introuvable : {adresse!r}")
    lon, lat = resultats[0]["geometry"]["coordinates"]
    proprietes = resultats[0]["properties"]
    return lon, lat, proprietes["citycode"], proprietes["label"]


# ---------------------------------------------------------------- calculs géographiques et voisinage

def distance_km(lon1, lat1, lon2, lat2):
    """Distance à vol d'oiseau (formule de haversine), vectorisée avec NumPy."""
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def commune_la_plus_proche(ventes, lon, lat):
    """Quand on n'a que des coordonnées : la commune de la vente connue la plus proche."""
    proche = ventes.iloc[int(np.argmin(distance_km(lon, lat, ventes["longitude"], ventes["latitude"])))]
    return proche["code_commune"], proche["code_departement"]


def voisinage_a_date(ventes, code_commune, code_departement, date, fenetre, min_ventes):
    """Prix médian au m² des ventes de la commune dans la `fenetre` AVANT `date` (jour exclu).

    Même règle que prix_m2_voisinage (caracteristiques.py), pour un bien qui n'est pas encore vendu.
    """
    debut = date - pd.Timedelta(fenetre)
    passe = ventes[(ventes["date_mutation"] >= debut) & (ventes["date_mutation"] < date)]
    prix_m2 = passe["valeur_fonciere"] / passe["surface_reelle_bati"]
    commune = prix_m2[passe["code_commune"] == code_commune]
    if len(commune) >= min_ventes:
        return float(commune.median())
    return float(prix_m2[passe["code_departement"] == code_departement].median())


# ---------------------------------------------------------------- estimation

def comparables(ventes, bien, date, reglages):
    """Les ventes les plus proches : même type, surface à ±x %, des N derniers mois."""
    surface = bien["surface_reelle_bati"]
    candidates = ventes[
        (ventes["type_local"] == bien["type_local"])
        & ventes["surface_reelle_bati"].between(surface * (1 - reglages["ecart_surface"]),
                                                surface * (1 + reglages["ecart_surface"]))
        & (ventes["date_mutation"] < date)
        & (ventes["date_mutation"] >= date - pd.DateOffset(months=reglages["mois_comparables"]))
    ].copy()
    candidates["distance_km"] = distance_km(bien["longitude"], bien["latitude"],
                                            candidates["longitude"], candidates["latitude"])
    candidates["prix_m2"] = candidates["valeur_fonciere"] / candidates["surface_reelle_bati"]
    # Pas d'adresse : seulement la commune et la distance (on ne publie pas les ventes adresse par adresse)
    colonnes = ["date_mutation", "nom_commune", "type_local", "surface_reelle_bati",
                "nombre_pieces_principales", "valeur_fonciere", "prix_m2", "distance_km"]
    return candidates.nsmallest(reglages["comparables"], "distance_km")[colonnes].reset_index(drop=True)


def estimer(bien, ventes, modele, meta, config, date=None):
    """Estime un bien. `bien` : type_local, surface_reelle_bati, nombre_pieces_principales,
    surface_terrain, longitude, latitude (et code_commune / code_departement si connus).

    Renvoie un dictionnaire : prix, fourchette basse et haute, comparables.
    """
    valider_bien(bien, config["nettoyage"]["surface_min"], config["estimation"]["surface_max"],
                 config["estimation"]["pieces_max"])
    date = pd.Timestamp(date) if date else ventes["date_mutation"].max() + pd.Timedelta("1D")

    if not bien.get("code_commune"):
        bien["code_commune"], bien["code_departement"] = commune_la_plus_proche(
            ventes, bien["longitude"], bien["latitude"])
    bien.setdefault("code_departement", bien["code_commune"][:2])
    couverts = sorted(ventes["code_departement"].unique())
    if bien["code_departement"] not in couverts:
        # Ex. : une adresse mal comprise par le géocodage (« Place de Montélimar, Toulouse »)
        raise ValueError(f"le bien est dans le département {bien['code_departement']}, hors des départements "
                         f"du modèle ({', '.join(couverts)}) : vérifiez l'adresse ou les coordonnées")

    reglages = config["caracteristiques"]
    ligne = {
        **bien,
        "annee": date.year,
        "mois": date.month,
        "prix_m2_voisinage": voisinage_a_date(ventes, bien["code_commune"], bien["code_departement"],
                                              date, reglages["fenetre_voisinage"], reglages["min_ventes_commune"]),
    }
    X = pd.DataFrame([ligne])[CARACTERISTIQUES].astype({"nombre_pieces_principales": "float64"})
    prix = float(modele.predict(X)[0])
    f = meta["fourchette"]
    return {
        "prix": prix,
        "bas": prix * f["rapport_bas"],
        "haut": prix * f["rapport_haut"],
        "couverture": f["couverture_visee"],
        "voisinage": ligne["prix_m2_voisinage"],
        "date": date,
        "comparables": comparables(ventes, bien, date, config["estimation"]),
    }


def arrondir(prix):
    """Arrondi au millier, affiché avec des espaces : 187 000 €."""
    return f"{round(prix, -3):,.0f} €".replace(",", " ")


def afficher(resultat, bien):
    """Texte lisible pour la ligne de commande."""
    c = resultat["comparables"]
    lignes = [
        f"{bien['type_local']} de {bien['surface_reelle_bati']:g} m², {bien['nombre_pieces_principales']} pièce(s)"
        f" — estimation au {resultat['date']:%d/%m/%Y}",
        f"Prix estimé : {arrondir(resultat['prix'])}",
        f"Fourchette  : {arrondir(resultat['bas'])} à {arrondir(resultat['haut'])} "
        f"({resultat['couverture']:.0%} des ventes réelles tombent dans une telle fourchette)",
        f"Prix médian au m² du voisinage (12 derniers mois) : {resultat['voisinage']:,.0f} €/m²".replace(",", " "),
        "",
        f"{len(c)} ventes comparables les plus proches :",
    ]
    for _, v in c.iterrows():
        lignes.append(
            f"  {v.date_mutation:%m/%Y}  {v.nom_commune:<22.22} {v.type_local:<11} {v.surface_reelle_bati:>5.0f} m² "
            f"{int(v.nombre_pieces_principales):>2} p.  {arrondir(v.valeur_fonciere):>11}  "
            f"{v.prix_m2:>6,.0f} €/m²  à {v.distance_km:.1f} km".replace(",", " ")
        )
    return "\n".join(lignes)
