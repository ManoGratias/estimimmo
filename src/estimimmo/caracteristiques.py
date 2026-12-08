"""Jalon 3 — Caractéristiques, calculées SANS FUITE : uniquement avec des ventes antérieures."""
import numpy as np
import pandas as pd


def mediane_passee(ventes, cle, fenetre):
    """Pour chaque vente : médiane et nombre des prix au m² du même groupe `cle`
    dans la `fenetre` (ex. "365D") qui PRÉCÈDE sa date.

    closed="left" : la fenêtre s'arrête juste avant la date de la vente,
    donc ni la vente elle-même ni les autres ventes du même jour ne sont utilisées.
    Renvoie deux tableaux NumPy alignés sur les lignes de `ventes`.
    """
    df = pd.DataFrame({
        "cle": ventes[cle].to_numpy(),
        "date": ventes["date_mutation"].to_numpy(),
        "prix_m2": (ventes["valeur_fonciere"] / ventes["surface_reelle_bati"]).to_numpy(),
        "position": np.arange(len(ventes)),     # pour remettre les résultats dans l'ordre d'origine
    }).sort_values(["cle", "date"], kind="stable")

    fenetres = df.set_index("date").groupby("cle", sort=True)["prix_m2"].rolling(fenetre, closed="left")
    mediane = np.empty(len(ventes))
    nombre = np.empty(len(ventes))
    # Le résultat de rolling suit le même ordre que df (trié par cle puis date)
    mediane[df["position"].to_numpy()] = fenetres.median().to_numpy()
    nombre[df["position"].to_numpy()] = fenetres.count().to_numpy()
    return mediane, nombre


def prix_m2_voisinage(ventes, fenetre, min_ventes):
    """Prix médian au m² du voisinage, calculé uniquement avec des ventes antérieures.

    Commune si elle a au moins `min_ventes` ventes dans la fenêtre précédente,
    sinon département. Renvoie une Series alignée sur `ventes`.
    """
    med_commune, n_commune = mediane_passee(ventes, "code_commune", fenetre)
    med_dep, _ = mediane_passee(ventes, "code_departement", fenetre)
    valeur = np.where(n_commune >= min_ventes, med_commune, med_dep)
    return pd.Series(valeur, index=ventes.index, name="prix_m2_voisinage")
