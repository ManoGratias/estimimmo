"""Jalon 2 — Nettoyage tracé : 5 règles, chacune une fonction, et un rapport.

Lancé par : python -m estimimmo preparer

Unité de comptage : la VENTE (id_mutation). Une vente DVF occupe souvent plusieurs
lignes ; après la règle 2, une ligne = une vente.
"""
import logging

import pandas as pd

from estimimmo.stockage import lire_parquet

log = logging.getLogger(__name__)

LOGEMENTS = ["Appartement", "Maison"]

# Deux lignes avec la même clé décrivent le MÊME logement : DVF le recopie
# quand le terrain a plusieurs natures de culture (« sols », « jardins »…).
CLE_LOGEMENT = ["id_mutation", "id_parcelle", "type_local", "surface_reelle_bati", "nombre_pieces_principales"]

# Même piège pour le terrain : une parcelle est recopiée sur chaque ligne de local.
CLE_PARCELLE = ["id_mutation", "id_parcelle", "nature_culture", "surface_terrain"]

COLONNES_VENTE = [
    "id_mutation", "date_mutation", "annee", "code_departement", "code_commune", "nom_commune",
    "valeur_fonciere", "type_local", "surface_reelle_bati", "nombre_pieces_principales",
    "longitude", "latitude",
]


# ---------------------------------------------------------------- les 5 règles

def r1_garder_ventes(df):
    """R1 — Ne garder que les ventes simples (ni VEFA, ni échange, ni adjudication…)."""
    return df[df["nature_mutation"] == "Vente"]


def r2_regrouper_par_mutation(df):
    """R2 — Une ligne par vente, en ne gardant que les ventes d'UN seul logement.

    Une vente est gardée si elle contient exactement 1 logement distinct
    (appartement ou maison), aucun local commercial ; les dépendances sont acceptées.
    Le terrain est la somme des parcelles distinctes.
    """
    est_logement = df["type_local"].isin(LOGEMENTS)
    logements = df[est_logement].drop_duplicates(CLE_LOGEMENT)

    nb_logements = logements.groupby("id_mutation").size()
    # Vrai/faux par ligne, puis « au moins une ligne vraie » par vente (sans boucle)
    a_un_local = df["type_local"].str.startswith("Local", na=False).groupby(df["id_mutation"]).any()
    a_une_dependance = df["type_local"].eq("Dépendance").groupby(df["id_mutation"]).any()
    terrain = df.drop_duplicates(CLE_PARCELLE).groupby("id_mutation")["surface_terrain"].sum()

    un_seul = nb_logements[nb_logements == 1].index
    gardees = un_seul[~a_un_local.loc[un_seul].to_numpy()]

    ventes = logements[logements["id_mutation"].isin(gardees)][COLONNES_VENTE].copy()
    ventes["surface_terrain"] = ventes["id_mutation"].map(terrain)
    ventes["avec_dependance"] = ventes["id_mutation"].map(a_une_dependance)
    return ventes.reset_index(drop=True)


def r3_champs_presents(ventes):
    """R3 — Prix, surface et coordonnées doivent être renseignés."""
    return ventes.dropna(subset=["valeur_fonciere", "surface_reelle_bati", "longitude", "latitude"])


def r4_surface_minimale(ventes, surface_min):
    """R4 — Surface habitable d'au moins `surface_min` m² (9 m² = minimum légal)."""
    return ventes[ventes["surface_reelle_bati"] >= surface_min]


def seuils_prix_m2(ventes, debut_test, q_bas, q_haut):
    """Quantiles de prix au m² par (département, type), calculés AVANT debut_test.

    On n'utilise pas le semestre de test : sinon les seuils « verraient » le futur.
    """
    passe = ventes[ventes["date_mutation"] < pd.Timestamp(debut_test)]
    prix_m2 = passe["valeur_fonciere"] / passe["surface_reelle_bati"]
    groupes = prix_m2.groupby([passe["code_departement"], passe["type_local"]])
    return pd.DataFrame({"bas": groupes.quantile(q_bas), "haut": groupes.quantile(q_haut)})


def r5_prix_m2_plausible(ventes, seuils):
    """R5 — Prix au m² entre les seuils bas et haut de son département et de son type."""
    prix_m2 = ventes["valeur_fonciere"] / ventes["surface_reelle_bati"]
    cle = pd.MultiIndex.from_frame(ventes[["code_departement", "type_local"]])
    bas = seuils["bas"].reindex(cle).to_numpy()
    haut = seuils["haut"].reindex(cle).to_numpy()
    return ventes[(prix_m2 >= bas) & (prix_m2 <= haut)]


# ---------------------------------------------------------------- enchaînement + rapport

def nettoyer(df, config):
    """Applique les 5 règles dans l'ordre. Renvoie (ventes propres, rapport)."""
    reglages = config["nettoyage"]
    etapes = [
        ("R1 Ventes simples uniquement", r1_garder_ventes),
        ("R2 Un seul logement par vente", r2_regrouper_par_mutation),
        ("R3 Prix, surface, coordonnées présents", r3_champs_presents),
        (f"R4 Surface ≥ {reglages['surface_min']} m²",
         lambda v: r4_surface_minimale(v, reglages["surface_min"])),
    ]

    depart = df["id_mutation"].nunique()
    # On trace les LIGNES (ce que demande le sujet) et les VENTES (l'unité qui a du sens :
    # avant R2 une vente occupe plusieurs lignes, après R2 une ligne = une vente).
    rapport = [{"regle": "Données brutes", "lignes": len(df), "lignes_retirees": 0,
                "ventes": depart, "retirees": 0}]

    def tracer(nom, avant, apres):
        n_avant, n_apres = avant["id_mutation"].nunique(), apres["id_mutation"].nunique()
        rapport.append({"regle": nom, "lignes": len(apres), "lignes_retirees": len(avant) - len(apres),
                        "ventes": n_apres, "retirees": n_avant - n_apres})
        log.info("%s : %d ventes retirées, %d restantes", nom, n_avant - n_apres, n_apres)

    for nom, regle in etapes:
        resultat = regle(df)
        tracer(nom, df, resultat)
        df = resultat

    # R5 a besoin de seuils calculés sur la période d'entraînement
    seuils = seuils_prix_m2(df, config["modele"]["debut_test"], reglages["quantile_bas"], reglages["quantile_haut"])
    resultat = r5_prix_m2_plausible(df, seuils)
    tracer(f"R5 Prix au m² entre q{reglages['quantile_bas']:.0%} et q{reglages['quantile_haut']:.0%}", df, resultat)

    rapport = pd.DataFrame(rapport)
    rapport["pct_restant"] = 100 * rapport["ventes"] / depart
    rapport["pct_lignes_restant"] = 100 * rapport["lignes"] / rapport["lignes"].iloc[0]
    return resultat.reset_index(drop=True), rapport, seuils


def nombre(n):
    """12345 -> « 12 345 » (séparateur de milliers à la française)."""
    return f"{n:,.0f}".replace(",", " ")


def en_markdown(rapport, seuils):
    """Rapport de nettoyage en Markdown : une ligne par règle, puis les seuils de R5."""
    lignes = [
        "# Rapport de nettoyage",
        "",
        "Lignes du fichier et ventes (`id_mutation`) : avant R2, une vente occupe plusieurs lignes ; "
        "après R2, une ligne = une vente. Pourcentages par rapport aux données brutes.",
        "",
        "| Règle | Lignes retirées | Lignes restantes | % lignes | Ventes retirées | Ventes restantes | % ventes |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in rapport.iterrows():
        lignes.append(f"| {r.regle} | {nombre(r.lignes_retirees)} | {nombre(r.lignes)} | "
                      f"{r.pct_lignes_restant:.1f} % | {nombre(r.retirees)} | {nombre(r.ventes)} | "
                      f"{r.pct_restant:.1f} % |")
    lignes += ["", "## Seuils de prix au m² (R5, calculés avant le semestre de test)", "",
               "| Département | Type | Bas (€/m²) | Haut (€/m²) |", "|---|---|---|---|"]
    for (dep, typ), s in seuils.iterrows():
        lignes.append(f"| {dep} | {typ} | {nombre(s.bas)} | {nombre(s.haut)} |")
    return "\n".join(lignes) + "\n"


def executer(config):
    """Lit le Parquet, nettoie, écrit data/processed/ventes.parquet et reports/nettoyage.md."""
    ventes, rapport, seuils = nettoyer(lire_parquet(config), config)

    sortie = config["chemins"]["traite"] / "ventes.parquet"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    ventes.to_parquet(sortie, index=False)

    texte = en_markdown(rapport, seuils)
    chemin_rapport = config["chemins"]["rapports"] / "nettoyage.md"
    chemin_rapport.parent.mkdir(parents=True, exist_ok=True)
    chemin_rapport.write_text(texte, encoding="utf-8")
    rapport.to_csv(chemin_rapport.with_suffix(".csv"), index=False)   # pour le graphique du rapport
    print(texte)
    log.info("%d ventes propres écrites dans %s", len(ventes), sortie)
    return ventes
