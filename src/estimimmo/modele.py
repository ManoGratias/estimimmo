"""Jalon 3 — Découpage temporel, référence naïve, métriques et validation croisée temporelle.

Lance : python -m estimimmo.modele   (depuis la racine du projet)
"""
import logging

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import TimeSeriesSplit

from estimimmo.caracteristiques import CARACTERISTIQUES, CIBLE, construire_caracteristiques
from estimimmo.config import charger_config

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- découpage temporel

def decouper_temporel(donnees, debut_test):
    """Entraînement = avant `debut_test` ; test = à partir de `debut_test` (le dernier semestre).

    Le test est mis de côté : il ne sert QU'À l'évaluation finale, jamais aux choix.
    """
    est_test = donnees["date_mutation"] >= pd.Timestamp(debut_test)
    return donnees[~est_test].reset_index(drop=True), donnees[est_test].reset_index(drop=True)


# ---------------------------------------------------------------- référence naïve

class ReferenceNaive(BaseEstimator, RegressorMixin):
    """Prix estimé = prix médian au m² de la commune (appris sur l'entraînement) × surface.

    Commune inconnue à l'entraînement -> médiane du département, sinon médiane globale.
    Écrite comme un modèle scikit-learn (fit / predict) pour être comparée à égalité.
    """

    def fit(self, X, y):
        prix_m2 = np.asarray(y) / X["surface_reelle_bati"].to_numpy()
        self.par_commune_ = pd.Series(prix_m2).groupby(X["code_commune"].to_numpy()).median()
        self.par_departement_ = pd.Series(prix_m2).groupby(X["code_departement"].to_numpy()).median()
        self.global_ = float(np.median(prix_m2))
        return self

    def predict(self, X):
        prix_m2 = (
            X["code_commune"].map(self.par_commune_)
            .fillna(X["code_departement"].map(self.par_departement_))
            .fillna(self.global_)
        )
        return (prix_m2 * X["surface_reelle_bati"]).to_numpy()


# ---------------------------------------------------------------- métriques du sujet

def metriques(y_vrai, y_estime):
    """Erreur absolue médiane (€), MAPE (%), part des estimations à ±10 % et ±20 %."""
    y_vrai, y_estime = np.asarray(y_vrai, dtype=float), np.asarray(y_estime, dtype=float)
    ecart_relatif = np.abs(y_estime - y_vrai) / y_vrai
    return {
        "erreur_mediane_eur": float(np.median(np.abs(y_estime - y_vrai))),
        "mape_pct": float(100 * ecart_relatif.mean()),
        "a_10pct": float(100 * (ecart_relatif <= 0.10).mean()),
        "a_20pct": float(100 * (ecart_relatif <= 0.20).mean()),
    }


def valider_temporel(modele, entrainement, n_plis=5):
    """Validation croisée TEMPORELLE : chaque pli apprend sur le passé, teste sur la suite.

    TimeSeriesSplit suppose les lignes triées par date (fait par construire_caracteristiques).
    Renvoie un DataFrame : une ligne de métriques par pli.
    """
    X, y = entrainement[CARACTERISTIQUES], entrainement[CIBLE]
    resultats = []
    for pli, (i_app, i_val) in enumerate(TimeSeriesSplit(n_splits=n_plis).split(X), start=1):
        modele.fit(X.iloc[i_app], y.iloc[i_app])
        scores = metriques(y.iloc[i_val], modele.predict(X.iloc[i_val]))
        dates = entrainement["date_mutation"].iloc[i_val]
        resultats.append({"pli": pli, "validation": f"{dates.min():%Y-%m} → {dates.max():%Y-%m}", **scores})
    return pd.DataFrame(resultats)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(name)s : %(message)s")
    config = charger_config()
    ventes = pd.read_parquet(config["chemins"]["traite"] / "ventes.parquet")
    donnees = construire_caracteristiques(ventes, config)
    entrainement, test = decouper_temporel(donnees, config["modele"]["debut_test"])
    log.info("Entraînement : %d ventes (%s → %s) | test mis de côté : %d ventes (%s → %s)",
             len(entrainement), f"{entrainement.date_mutation.min():%Y-%m-%d}",
             f"{entrainement.date_mutation.max():%Y-%m-%d}", len(test),
             f"{test.date_mutation.min():%Y-%m-%d}", f"{test.date_mutation.max():%Y-%m-%d}")

    scores = valider_temporel(ReferenceNaive(), entrainement)
    print("\nRéférence naïve — validation croisée temporelle (5 plis)")
    print(scores.round(1).to_string(index=False))
    moy = scores.drop(columns=["pli", "validation"])
    print(f"\nMoyenne ± écart-type : erreur médiane {moy.erreur_mediane_eur.mean():,.0f} ± "
          f"{moy.erreur_mediane_eur.std():,.0f} € | MAPE {moy.mape_pct.mean():.1f} % | "
          f"±10 % : {moy.a_10pct.mean():.1f} % | ±20 % : {moy.a_20pct.mean():.1f} %".replace(",", " "))
