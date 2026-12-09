"""Jalon 3 — Découpage temporel, référence naïve, métriques et validation croisée temporelle.

Lance : python -m estimimmo.modele   (depuis la racine du projet)
"""
import json
import logging
import platform
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from estimimmo.caracteristiques import (
    CARACTERISTIQUES, CATEGORIELLES, CIBLE, NUMERIQUES, construire_caracteristiques,
)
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


# ---------------------------------------------------------------- les deux vrais modèles

def avec_log(modele):
    """Le modèle apprend log(prix) ; ses prédictions sont remises en euros par exp."""
    return TransformedTargetRegressor(regressor=modele, func=np.log, inverse_func=np.exp)


def modele_lineaire(log=True):
    """Ridge dans un Pipeline : toute la préparation est apprise sur l'entraînement seul."""
    preparation = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIQUES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORIELLES),
    ])  # les autres colonnes (dont code_commune) sont ignorées
    modele = make_pipeline(preparation, Ridge(alpha=1.0))
    return avec_log(modele) if log else modele


def modele_boosting(graine, log=True):
    """Gradient boosting dans un Pipeline. Il gère seul les manquants et les échelles."""
    preparation = ColumnTransformer([
        ("num", "passthrough", NUMERIQUES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIELLES),
    ])
    modele = make_pipeline(preparation, HistGradientBoostingRegressor(random_state=graine))
    return avec_log(modele) if log else modele


def modele_retenu(graine):
    """Le modèle choisi en validation croisée : gradient boosting sur log(prix).

    Choix fait le 09/12/2026 : meilleure erreur médiane (34 340 €) et meilleur MAPE (28.9 %).
    """
    return modele_boosting(graine, log=True)


def evaluer_final(modele, entrainement, test):
    """Évaluation finale : entraîne sur TOUT l'entraînement, mesure UNE fois sur le test.

    Renvoie (métriques globales, métriques par département, métriques par type de bien).
    """
    modele.fit(entrainement[CARACTERISTIQUES], entrainement[CIBLE])
    estime = pd.Series(modele.predict(test[CARACTERISTIQUES]), index=test.index)
    globales = metriques(test[CIBLE], estime)

    def par_groupe(colonne):
        return pd.DataFrame({
            valeur: {"ventes": len(g), **metriques(g[CIBLE], estime[g.index])}
            for valeur, g in test.groupby(colonne)
        }).T

    return globales, par_groupe("code_departement"), par_groupe("type_local")


# ---------------------------------------------------------------- sauvegarde

def metadonnees(entrainement, test, graine, scores_cv, scores_test):
    """Tout ce qu'il faut savoir pour réutiliser (ou contester) le modèle plus tard."""
    return {
        "cree_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "modele": "HistGradientBoostingRegressor sur log(prix), dans un Pipeline",
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        "graine": graine,
        "periode_entrainement": {"debut": f"{entrainement.date_mutation.min():%Y-%m-%d}",
                                 "fin": f"{entrainement.date_mutation.max():%Y-%m-%d}",
                                 "ventes": len(entrainement)},
        "periode_test": {"debut": f"{test.date_mutation.min():%Y-%m-%d}",
                         "fin": f"{test.date_mutation.max():%Y-%m-%d}", "ventes": len(test)},
        "caracteristiques": {"numeriques": NUMERIQUES, "categorielles": CATEGORIELLES},
        "scores_validation_croisee": scores_cv,
        "scores_test": scores_test,
    }


def sauvegarder(modele, meta, config):
    """Écrit le modèle (.joblib) et ses métadonnées (.json) dans le dossier des modèles."""
    dossier = config["chemins"]["modeles"]
    dossier.mkdir(parents=True, exist_ok=True)
    chemin = dossier / f"{config['modele']['nom_fichier']}.joblib"
    joblib.dump(modele, chemin)
    with open(chemin.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=float)
    return chemin


def charger_modele(config):
    """Recharge le modèle et ses métadonnées (fichiers créés par nous : de confiance)."""
    chemin = config["chemins"]["modeles"] / f"{config['modele']['nom_fichier']}.joblib"
    with open(chemin.with_suffix(".json"), encoding="utf-8") as f:
        return joblib.load(chemin), json.load(f)


def resumer(scores):
    """Moyenne et écart-type des métriques sur les plis."""
    valeurs = scores.drop(columns=["pli", "validation"])
    return pd.concat([valeurs.mean().add_suffix("_moy"), valeurs.std().add_suffix("_ecart")])


def comparer(modeles, entrainement, n_plis=5):
    """Évalue chaque modèle sur les MÊMES plis temporels. Une ligne par modèle."""
    lignes = {}
    for nom, modele in modeles.items():
        lignes[nom] = resumer(valider_temporel(modele, entrainement, n_plis))
        log.info("%s : erreur médiane %.0f €", nom, lignes[nom]["erreur_mediane_eur_moy"])
    return pd.DataFrame(lignes).T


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

    graine = config["modele"]["graine"]
    modeles = {
        "Référence naïve": ReferenceNaive(),
        "Linéaire (prix)": modele_lineaire(log=False),
        "Linéaire (log prix)": modele_lineaire(log=True),
        "Boosting (prix)": modele_boosting(graine, log=False),
        "Boosting (log prix)": modele_boosting(graine, log=True),
    }
    tableau = comparer(modeles, entrainement)
    colonnes = ["erreur_mediane_eur_moy", "erreur_mediane_eur_ecart", "mape_pct_moy", "a_10pct_moy", "a_20pct_moy"]
    print("\nComparaison — validation croisée temporelle (5 plis, moyenne sur les plis)")
    print(tableau[colonnes].round(1).to_string())

    # Évaluation finale : le choix est fait, le test sert maintenant pour la première fois.
    print("\nÉvaluation finale sur le test (juil.-déc. 2025) — modèle entraîné sur tout l'entraînement")
    finales = {
        "Référence naïve": ReferenceNaive(),
        "Linéaire (log prix)": modele_lineaire(log=True),
        "Boosting (log prix) [RETENU]": modele_retenu(graine),
    }
    for nom, modele in finales.items():
        globales, par_dep, par_type = evaluer_final(modele, entrainement, test)
        print(f"  {nom:<30} erreur médiane {globales['erreur_mediane_eur']:>8,.0f} € | "
              f"MAPE {globales['mape_pct']:4.1f} % | ±10 % : {globales['a_10pct']:4.1f} % | "
              f"±20 % : {globales['a_20pct']:4.1f} %".replace(",", " "))
    print("\nModèle retenu — erreurs par département")
    print(par_dep.round(1).to_string())
    print("\nModèle retenu — erreurs par type de bien")
    print(par_type.round(1).to_string())

    # Après la boucle, `modele` est le modèle retenu, entraîné sur tout l'entraînement.
    meta = metadonnees(
        entrainement, test, graine,
        scores_cv=tableau.loc["Boosting (log prix)"].to_dict(),
        scores_test={"global": globales, "par_departement": par_dep.to_dict("index"),
                     "par_type": par_type.to_dict("index")},
    )
    chemin = sauvegarder(modele, meta, config)
    print(f"\nModèle sauvegardé : {chemin} (+ métadonnées .json)")
