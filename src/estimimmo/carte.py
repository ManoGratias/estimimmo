"""Module (niveau 1) — Carte interactive des prix au m² et des erreurs du modèle, par commune.

Lancé par : python -m estimimmo carte   (après evaluer)
Produit   : reports/carte_prix.html (à ouvrir dans un navigateur) et reports/carte.md

Données agrégées par commune (au moins N ventes) : aucune vente individuelle n'est affichée.
"""
import logging

import branca.colormap as cm
import folium
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Rampe séquentielle à une seule teinte (bleu clair -> bleu foncé) : plus foncé = plus cher / plus d'erreur
RAMPE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def par_commune(ventes, min_ventes):
    """Prix médian au m², nombre de ventes et position moyenne de chaque commune."""
    v = ventes.assign(prix_m2=ventes["valeur_fonciere"] / ventes["surface_reelle_bati"])
    g = v.groupby(["code_commune", "nom_commune"]).agg(
        ventes=("prix_m2", "size"), prix_m2=("prix_m2", "median"),
        longitude=("longitude", "mean"), latitude=("latitude", "mean"))
    return g[g["ventes"] >= min_ventes].reset_index()


def erreurs_par_commune(estimations, min_ventes):
    """MAPE du modèle sur le test, par commune."""
    e = estimations.assign(erreur=(estimations["estimation"] - estimations["valeur_fonciere"]).abs()
                           / estimations["valeur_fonciere"] * 100)
    g = e.groupby(["code_commune", "nom_commune"]).agg(
        ventes=("erreur", "size"), mape=("erreur", "mean"),
        longitude=("longitude", "mean"), latitude=("latitude", "mean"))
    return g[g["ventes"] >= min_ventes].reset_index()


def echelle(valeurs, legende):
    """Échelle en 7 classes de même effectif (quantiles) : chaque couleur couvre autant de communes."""
    bornes = list(np.quantile(valeurs, np.linspace(0, 1, len(RAMPE) + 1)))
    return cm.StepColormap(RAMPE, index=bornes, vmin=bornes[0], vmax=bornes[-1], caption=legende)


def couche(donnees, colonne, couleurs, nom, infobulle, visible):
    """Un petit point par commune, de taille fixe (la couleur porte l'information, pas la taille)."""
    groupe = folium.FeatureGroup(name=nom, show=visible)
    for _, c in donnees.iterrows():
        folium.CircleMarker(
            location=(c["latitude"], c["longitude"]),
            radius=6,
            color="#ffffff", weight=1,                      # liseré blanc : sépare les points voisins
            fill=True, fill_color=couleurs(c[colonne]), fill_opacity=0.9,
            tooltip=infobulle(c),
        ).add_to(groupe)
    return groupe


def euros(x):
    return f"{x:,.0f}".replace(",", " ")


def legende_html(titre, echelle_couleurs, format_valeur):
    """Légende verticale lisible : une ligne par classe (carré de couleur + bornes)."""
    bornes = echelle_couleurs.index
    lignes = "".join(
        f'<div><span style="display:inline-block;width:14px;height:14px;background:{couleur};'
        f'margin-right:6px;vertical-align:middle"></span>{format_valeur(bornes[i])} – {format_valeur(bornes[i + 1])}</div>'
        for i, couleur in enumerate(RAMPE))
    return f'<div style="font-weight:600;margin:6px 0 4px">{titre}</div>{lignes}'


def ajouter_legendes(carte, blocs):
    """Un seul encadré en bas à gauche, qui regroupe les légendes des deux couches."""
    contenu = "".join(blocs)
    carte.get_root().html.add_child(folium.Element(
        '<div style="position:fixed;bottom:24px;left:12px;z-index:9999;background:white;padding:8px 12px;'
        'border-radius:6px;box-shadow:0 1px 4px rgba(0,0,0,.3);font:13px sans-serif;color:#191919">'
        f'{contenu}</div>'))


def executer(config):
    rapports, traite = config["chemins"]["rapports"], config["chemins"]["traite"]
    minimum = config["carte"]["min_ventes_commune"]
    prix = par_commune(pd.read_parquet(traite / "ventes.parquet"), minimum)
    erreurs = erreurs_par_commune(pd.read_parquet(traite / "estimations_test.parquet"), minimum)

    carte = folium.Map(location=[prix["latitude"].mean(), prix["longitude"].mean()],
                       zoom_start=8, tiles="OpenStreetMap")   # fond libre, sans clé d'accès
    echelle_prix = echelle(prix["prix_m2"], "Prix médian au m² (€), ventes 2023-2025")
    echelle_erreur = echelle(erreurs["mape"], "Erreur du modèle sur le test (MAPE, %)")

    couche(prix, "prix_m2", echelle_prix, "Prix au m² par commune",
           lambda c: f"{c['nom_commune']} : {euros(c['prix_m2'])} €/m² ({c['ventes']} ventes)", True).add_to(carte)
    couche(erreurs, "mape", echelle_erreur, "Erreurs du modèle par commune (test)",
           lambda c: f"{c['nom_commune']} : erreur moyenne {c['mape']:.1f} % ({c['ventes']} ventes de test)",
           False).add_to(carte)
    ajouter_legendes(carte, [
        legende_html("Prix médian au m² (€)", echelle_prix, euros),
        legende_html("Erreur du modèle sur le test (%)", echelle_erreur, lambda x: f"{x:.0f}"),
    ])
    folium.LayerControl(collapsed=False).add_to(carte)

    chemin = rapports / "carte_prix.html"
    carte.save(chemin)
    log.info("Carte écrite : %s (%d communes, %d avec assez de ventes de test)", chemin, len(prix), len(erreurs))

    # Résumé Markdown pour le rapport
    cheres = prix.nlargest(5, "prix_m2")
    difficiles = erreurs.nlargest(5, "mape")
    lignes = [
        "# Carte des prix",
        "",
        f"Carte interactive : [`carte_prix.html`](carte_prix.html) — {len(prix)} communes avec au moins "
        f"{minimum} ventes ; deux couches (prix au m², erreurs du modèle sur le test), légendes en classes "
        "de même effectif.",
        "",
        "| Communes les plus chères | €/m² | Ventes |", "|---|---|---|",
        *[f"| {c.nom_commune} | {euros(c.prix_m2)} | {c.ventes} |" for c in cheres.itertuples()],
        "",
        f"| Communes les moins bien estimées (test, ≥ {minimum} ventes) | MAPE | Ventes |", "|---|---|---|",
        *[f"| {c.nom_commune} | {c.mape:.1f} % | {c.ventes} |" for c in difficiles.itertuples()],
    ]
    (rapports / "carte.md").write_text("\n".join(lignes) + "\n", encoding="utf-8")
    return chemin
