"""Module (niveau 2) — Détection des ventes suspectes.

Lancé par : python -m estimimmo anomalies   (après entrainer)

1. Repérer : IsolationForest sur des indicateurs qui décrivent une vente « normale ».
2. Analyser à la main : un échantillon des ventes les plus suspectes, avec un motif probable.
3. Mesurer l'effet : réentraîner le modèle retenu SANS les ventes suspectes, comparer sur le test.

Tout est appris sur l'entraînement seul ; le test n'est jamais modifié (on compare sur les mêmes ventes).
"""
import logging

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import IsolationForest

from estimimmo.caracteristiques import CARACTERISTIQUES, CIBLE
from estimimmo.modele import charger_donnees, charger_modele, metriques

log = logging.getLogger(__name__)

INDICATEURS = ["log_prix_m2", "log_surface", "ecart_voisinage", "m2_par_piece", "log_terrain", "est_maison"]


def indicateurs(ventes):
    """Ce qui rend une vente plausible : prix au m², surface, écart au prix du secteur, etc."""
    prix_m2 = ventes[CIBLE] / ventes["surface_reelle_bati"]
    return pd.DataFrame({
        "log_prix_m2": np.log(prix_m2),
        "log_surface": np.log(ventes["surface_reelle_bati"]),
        # log(prix au m² / prix médian du voisinage) : 0 = au prix du secteur
        "ecart_voisinage": np.log(prix_m2 / ventes["prix_m2_voisinage"]),
        "m2_par_piece": ventes["surface_reelle_bati"] / ventes["nombre_pieces_principales"].clip(lower=1),
        "log_terrain": np.log1p(ventes["surface_terrain"].fillna(0)),
        "est_maison": (ventes["type_local"] == "Maison").astype(float),
    }, index=ventes.index).fillna(0)   # 16 ventes sans voisinage (début 2023) : écart supposé nul


def detecter(ventes, contamination, graine):
    """Ajoute deux colonnes : score (plus bas = plus suspect) et suspecte (booléen)."""
    X = indicateurs(ventes)
    foret = IsolationForest(contamination=contamination, random_state=graine).fit(X)
    return ventes.assign(score=foret.score_samples(X), suspecte=foret.predict(X) == -1)


def motif_probable(v, s):
    """Une piste d'explication automatique, à vérifier à la main. `s` : seuils de config.toml."""
    motifs = []
    if v["ecart_secteur"] < s["ecart_bas"]:
        motifs.append("prix très bas pour le secteur")
    if v["ecart_secteur"] > s["ecart_haut"]:
        motifs.append("prix très haut pour le secteur")
    if v["m2_par_piece"] < s["m2_par_piece_min"]:
        motifs.append("beaucoup de pièces pour la surface")
    if v["m2_par_piece"] > s["m2_par_piece_max"]:
        motifs.append("très grandes pièces")
    if v["surface_terrain"] > s["terrain_max"]:
        motifs.append("très grand terrain (bien agricole ?)")
    if v["surface_reelle_bati"] > s["surface_max"]:
        motifs.append("très grande surface")
    return ", ".join(motifs) or "combinaison inhabituelle"


def effet_du_retrait(modele_reference, entrainement, test):
    """Le modèle retenu, réentraîné avec puis sans les ventes suspectes, mesuré sur le même test."""
    resultats = {}
    for nom, donnees in [("Avec toutes les ventes", entrainement),
                         ("Sans les ventes suspectes", entrainement[~entrainement["suspecte"]])]:
        modele = clone(modele_reference).fit(donnees[CARACTERISTIQUES], donnees[CIBLE])
        resultats[nom] = {"ventes_entrainement": len(donnees),
                          **metriques(test[CIBLE], modele.predict(test[CARACTERISTIQUES]))}
    return pd.DataFrame(resultats).T


def executer(config):
    graine, reglages = config["modele"]["graine"], config["anomalies"]
    entrainement, test = charger_donnees(config)
    entrainement = detecter(entrainement, reglages["contamination"], graine)
    nb = int(entrainement["suspecte"].sum())
    log.info("%d ventes suspectes sur %d (%.1f %%)", nb, len(entrainement), 100 * nb / len(entrainement))

    suspectes = entrainement[entrainement["suspecte"]].copy()
    suspectes["prix_m2"] = suspectes[CIBLE] / suspectes["surface_reelle_bati"]
    suspectes["m2_par_piece"] = suspectes["surface_reelle_bati"] / suspectes["nombre_pieces_principales"].clip(lower=1)
    # prix au m² de la vente / prix médian du secteur (1 = au prix du secteur)
    suspectes["ecart_secteur"] = suspectes["prix_m2"] / suspectes["prix_m2_voisinage"]
    suspectes["motif_probable"] = suspectes.apply(motif_probable, axis=1, s=reglages["seuils_motifs"])
    suspectes.to_parquet(config["chemins"]["traite"] / "ventes_suspectes.parquet", index=False)

    modele_reference, _ = charger_modele(config)   # le modèle retenu par « entrainer »
    effet = effet_du_retrait(modele_reference, entrainement, test)
    log.info("Effet du retrait sur le test : %.0f € -> %.0f €",
             effet.iloc[0]["erreur_mediane_eur"], effet.iloc[1]["erreur_mediane_eur"])

    ecrire_rapport(config, entrainement, suspectes, effet, reglages["echantillon"])
    return effet


def ecrire_rapport(config, entrainement, suspectes, effet, taille):
    """reports/anomalies.md : chiffres, échantillon, motifs, effet du retrait."""
    def euros(x):
        return f"{x:,.0f}".replace(",", " ")

    echantillon = suspectes.nsmallest(taille, "score")
    lignes = [
        "# Détection d'anomalies",
        "",
        f"IsolationForest (contamination {config['anomalies']['contamination']:.0%}) sur les indicateurs "
        f"{', '.join(f'`{i}`' for i in INDICATEURS)}, appris sur l'entraînement seul : "
        f"**{len(suspectes)} ventes suspectes** sur {euros(len(entrainement))}.",
        "",
        "Répartition des motifs probables :",
        "",
        "| Motif probable | Ventes |",
        "|---|---|",
    ]
    for motif, n in suspectes["motif_probable"].str.split(", ").explode().value_counts().items():
        lignes.append(f"| {motif} | {n} |")
    lignes += [
        "",
        f"Les {taille} ventes les plus suspectes (pas d'adresse : commune seulement) :",
        "",
        "| Date | Commune | Type | Surface | Pièces | Terrain | Prix | €/m² | Secteur €/m² | Écart | Motif probable |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, v in echantillon.iterrows():
        lignes.append(
            f"| {v.date_mutation:%Y-%m-%d} | {v.nom_commune} | {v.type_local} | {v.surface_reelle_bati:.0f} m² | "
            f"{int(v.nombre_pieces_principales)} | {euros(v.surface_terrain)} m² | {euros(v.valeur_fonciere)} € | "
            f"{euros(v.prix_m2)} | {euros(v.prix_m2_voisinage)} | × {v.ecart_secteur:.2f} | {v.motif_probable} |"
        )
    lignes += [
        "",
        "Effet du retrait des ventes suspectes (même modèle, même test) :",
        "",
        "| Entraînement | Ventes | Erreur médiane | MAPE | à ±10 % | à ±20 % |",
        "|---|---|---|---|---|---|",
    ]
    for nom, r in effet.iterrows():
        lignes.append(f"| {nom} | {euros(r.ventes_entrainement)} | {euros(r.erreur_mediane_eur)} € | "
                      f"{r.mape_pct:.1f} % | {r.a_10pct:.1f} % | {r.a_20pct:.1f} % |")
    lignes += ["", "L'analyse à la main de l'échantillon est dans le README (section Modules)."]

    chemin = config["chemins"]["rapports"] / "anomalies.md"
    chemin.write_text("\n".join(lignes) + "\n", encoding="utf-8")
    log.info("Rapport d'anomalies écrit : %s", chemin)
