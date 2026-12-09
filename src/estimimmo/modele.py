"""Jalon 3 et 4 — Modèles, validation croisée temporelle, évaluation finale, sauvegarde.

Deux étapes, appelées par la CLI :
- entrainer : compare les approches en validation croisée SUR L'ENTRAÎNEMENT,
              entraîne le modèle retenu et le sauvegarde ;
- evaluer   : mesure UNE fois le modèle sauvegardé sur le semestre de test.
"""
import json
import logging
import platform
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, RegressorMixin, clone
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

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- données et découpage

def charger_donnees(config):
    """Ventes nettoyées + caractéristiques, découpées en (entraînement, test)."""
    ventes = pd.read_parquet(config["chemins"]["traite"] / "ventes.parquet")
    donnees = construire_caracteristiques(ventes, config)
    return decouper_temporel(donnees, config["modele"]["debut_test"])


def decouper_temporel(donnees, debut_test):
    """Entraînement = avant `debut_test` ; test = à partir de `debut_test` (le dernier semestre).

    Le test est mis de côté : il ne sert QU'À l'évaluation finale, jamais aux choix.
    """
    est_test = donnees["date_mutation"] >= pd.Timestamp(debut_test)
    return donnees[~est_test].reset_index(drop=True), donnees[est_test].reset_index(drop=True)


# ---------------------------------------------------------------- les trois approches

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


def avec_log(modele):
    """Le modèle apprend log(prix) ; ses prédictions sont remises en euros par exp."""
    return TransformedTargetRegressor(regressor=modele, func=np.log, inverse_func=np.exp)


def modele_naif():
    """La référence naïve, elle aussi dans un Pipeline (comme les deux autres approches)."""
    return make_pipeline(ReferenceNaive())


def modele_lineaire(alpha, log=True):
    """Ridge dans un Pipeline : toute la préparation est apprise sur l'entraînement seul."""
    preparation = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIQUES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORIELLES),
    ])  # les autres colonnes (dont code_commune) sont ignorées
    modele = make_pipeline(preparation, Ridge(alpha=alpha))
    return avec_log(modele) if log else modele


def modele_boosting(graine, log=True):
    """Gradient boosting dans un Pipeline. Il gère seul les manquants et les échelles."""
    preparation = ColumnTransformer([
        ("num", "passthrough", NUMERIQUES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIELLES),
    ])
    modele = make_pipeline(preparation, HistGradientBoostingRegressor(random_state=graine))
    return avec_log(modele) if log else modele


def candidats(config):
    """Les approches comparées en validation croisée (avec et sans log), réglages de config.toml."""
    graine, alpha = config["modele"]["graine"], config["modele"]["ridge_alpha"]
    return {
        "Référence naïve": modele_naif(),
        "Linéaire (prix)": modele_lineaire(alpha, log=False),
        "Linéaire (log prix)": modele_lineaire(alpha, log=True),
        "Boosting (prix)": modele_boosting(graine, log=False),
        "Boosting (log prix)": modele_boosting(graine, log=True),
    }


def choisir(tableau, critere):
    """Le modèle retenu = le meilleur (le plus bas) selon `critere`, en validation croisée.

    Le choix est tiré des chiffres, pas écrit à la main : si les données changent, il suit.
    """
    return tableau[critere].idxmin()


# ---------------------------------------------------------------- métriques et validation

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


def plis_temporels(donnees, n_plis):
    """Les plis de TimeSeriesSplit (les lignes doivent être triées par date)."""
    return list(TimeSeriesSplit(n_splits=n_plis).split(donnees))


def valider_temporel(modele, entrainement, n_plis=5):
    """Validation croisée TEMPORELLE : chaque pli apprend sur le passé, teste sur la suite.

    Renvoie un DataFrame : une ligne de métriques par pli.
    """
    X, y = entrainement[CARACTERISTIQUES], entrainement[CIBLE]
    resultats = []
    for pli, (i_app, i_val) in enumerate(plis_temporels(X, n_plis), start=1):
        modele.fit(X.iloc[i_app], y.iloc[i_app])
        scores = metriques(y.iloc[i_val], modele.predict(X.iloc[i_val]))
        dates = entrainement["date_mutation"].iloc[i_val]
        resultats.append({"pli": pli, "validation": f"{dates.min():%Y-%m} → {dates.max():%Y-%m}", **scores})
    return pd.DataFrame(resultats)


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


def calibrer_fourchette(modele, entrainement, n_plis, couverture):
    """Fourchette = quantiles du rapport prix réel / prix estimé, sur le DERNIER pli de validation.

    Exemple : si 80 % des vrais prix sont entre 0.78 et 1.30 fois l'estimation,
    la fourchette d'un bien estimé 200 000 € est [156 000 ; 260 000].
    Calibrée sans le test, pour que le test puisse ensuite mesurer la vraie couverture.
    """
    X, y = entrainement[CARACTERISTIQUES], entrainement[CIBLE]
    i_app, i_val = plis_temporels(X, n_plis)[-1]
    modele.fit(X.iloc[i_app], y.iloc[i_app])
    rapport = y.iloc[i_val].to_numpy() / modele.predict(X.iloc[i_val])
    alpha = (1 - couverture) / 2
    return {"couverture_visee": couverture,
            "rapport_bas": float(np.quantile(rapport, alpha)),
            "rapport_haut": float(np.quantile(rapport, 1 - alpha))}


# ---------------------------------------------------------------- évaluation finale

def evaluer_sur_test(modele, test):
    """Mesure un modèle DÉJÀ entraîné sur le test.

    Renvoie (estimations, métriques globales, par département, par type de bien).
    """
    estime = pd.Series(modele.predict(test[CARACTERISTIQUES]), index=test.index)

    def par_groupe(colonne):
        return pd.DataFrame({
            valeur: {"ventes": len(g), **metriques(g[CIBLE], estime[g.index])}
            for valeur, g in test.groupby(colonne)
        }).T

    return estime, metriques(test[CIBLE], estime), par_groupe("code_departement"), par_groupe("type_local")


# ---------------------------------------------------------------- sauvegarde

def chemin_modele(config):
    return config["chemins"]["modeles"] / f"{config['modele']['nom_fichier']}.joblib"


def sauvegarder(modele, meta, config):
    """Écrit le modèle (.joblib) et ses métadonnées (.json) dans le dossier des modèles."""
    chemin = chemin_modele(config)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modele, chemin)
    ecrire_metadonnees(meta, config)
    return chemin


def ecrire_metadonnees(meta, config):
    with open(chemin_modele(config).with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=float)


def charger_modele(config):
    """Recharge le modèle et ses métadonnées (fichiers créés par nous : de confiance)."""
    chemin = chemin_modele(config)
    if not chemin.exists():
        raise FileNotFoundError(f"modèle introuvable : {chemin} (lancez d'abord « entrainer »)")
    with open(chemin.with_suffix(".json"), encoding="utf-8") as f:
        return joblib.load(chemin), json.load(f)


# ---------------------------------------------------------------- les deux étapes de la CLI

def entrainer(config):
    """Compare les approches en validation croisée, entraîne et sauvegarde le modèle retenu."""
    graine, n_plis = config["modele"]["graine"], config["modele"]["n_plis"]
    entrainement, _ = charger_donnees(config)   # le test n'est même pas regardé ici
    log.info("Entraînement : %d ventes (%s → %s)", len(entrainement),
             f"{entrainement.date_mutation.min():%Y-%m-%d}", f"{entrainement.date_mutation.max():%Y-%m-%d}")

    modeles = candidats(config)
    tableau = comparer(modeles, entrainement, n_plis)
    rapports = config["chemins"]["rapports"]
    rapports.mkdir(parents=True, exist_ok=True)
    tableau.to_csv(rapports / "comparaison_cv.csv", index_label="modele")

    critere = config["modele"]["critere_choix"]
    nom = choisir(tableau, critere)
    log.info("Modèle retenu (meilleur « %s » en validation croisée) : %s", critere, nom)
    fourchette = calibrer_fourchette(clone(modeles[nom]), entrainement, n_plis,
                                     config["estimation"]["couverture"])
    modele = clone(modeles[nom]).fit(entrainement[CARACTERISTIQUES], entrainement[CIBLE])

    meta = {
        "cree_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "modele": nom,
        "critere_choix": critere,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        "graine": graine,
        "periode_entrainement": {"debut": f"{entrainement.date_mutation.min():%Y-%m-%d}",
                                 "fin": f"{entrainement.date_mutation.max():%Y-%m-%d}",
                                 "ventes": len(entrainement)},
        "caracteristiques": {"numeriques": NUMERIQUES, "categorielles": CATEGORIELLES},
        "scores_validation_croisee": tableau.loc[nom].to_dict(),
        "fourchette": fourchette,
    }
    chemin = sauvegarder(modele, meta, config)
    log.info("Modèle sauvegardé : %s", chemin)
    return tableau


def evaluer(config):
    """Évaluation finale, UNE fois, sur le semestre de test. Complète les métadonnées."""
    modele, meta = charger_modele(config)
    entrainement, test = charger_donnees(config)

    estime, globales, par_dep, par_type = evaluer_sur_test(modele, test)

    # Pour comparer honnêtement, les autres approches sont entraînées pareil et mesurées sur le test.
    # Le choix est déjà fait (en validation croisée) : ces chiffres ne servent qu'à le documenter.
    lignes = {}
    for nom, autre in candidats(config).items():
        if nom == meta["modele"]:
            lignes[f"{nom} — retenu"] = globales
            continue
        autre.fit(entrainement[CARACTERISTIQUES], entrainement[CIBLE])
        lignes[nom] = metriques(test[CIBLE], autre.predict(test[CARACTERISTIQUES]))
    comparaison = pd.DataFrame(lignes).T

    # Couverture réelle de la fourchette sur le test
    f = meta["fourchette"]
    rapport = test[CIBLE].to_numpy() / estime.to_numpy()
    f["couverture_test"] = float(((rapport >= f["rapport_bas"]) & (rapport <= f["rapport_haut"])).mean())

    meta["periode_test"] = {"debut": f"{test.date_mutation.min():%Y-%m-%d}",
                            "fin": f"{test.date_mutation.max():%Y-%m-%d}", "ventes": len(test)}
    meta["scores_test"] = {"global": globales, "par_departement": par_dep.to_dict("index"),
                           "par_type": par_type.to_dict("index")}
    meta["fourchette"] = f
    ecrire_metadonnees(meta, config)

    rapports = config["chemins"]["rapports"]
    rapports.mkdir(parents=True, exist_ok=True)
    comparaison.to_csv(rapports / "comparaison_test.csv", index_label="modele")
    par_dep.to_csv(rapports / "erreurs_departement.csv", index_label="code_departement")
    par_type.to_csv(rapports / "erreurs_type.csv", index_label="type_local")
    # Les estimations du test servent au rapport (graphiques) : gardées dans data/, hors Git
    sortie = test[["id_mutation", "date_mutation", "code_departement", "code_commune", "nom_commune",
                   "type_local", "surface_reelle_bati", "longitude", "latitude", CIBLE]].copy()
    sortie["estimation"] = estime.to_numpy()
    sortie.to_parquet(config["chemins"]["traite"] / "estimations_test.parquet", index=False)

    log.info("Test : erreur médiane %.0f €, MAPE %.1f %%, fourchette %.0f %% visés -> %.1f %% couverts",
             globales["erreur_mediane_eur"], globales["mape_pct"],
             100 * f["couverture_visee"], 100 * f["couverture_test"])
    return comparaison
