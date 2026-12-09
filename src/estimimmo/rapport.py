"""Jalon 4 — Rapport généré automatiquement (Markdown + graphiques PNG).

Lancé par : python -m estimimmo rapport   (après preparer, entrainer, evaluer)
Produit   : reports/rapport.md et reports/figures/*.png
"""
import json
import logging

import matplotlib

matplotlib.use("Agg")   # pas de fenêtre : on écrit directement des fichiers PNG
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from estimimmo.volumetrie import en_markdown as volumetrie_markdown  # noqa: E402
from estimimmo.volumetrie import tableau_volumetrie  # noqa: E402

log = logging.getLogger(__name__)

# Palette catégorielle validée (8 teintes, ordre fixe). La couleur d'un département dépend de sa
# place dans config.toml, jamais de son rang dans un graphique. Au-delà de 8 : gris (jamais de teinte inventée).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRIS = "#8a8a8a"


def couleurs_departements(departements):
    """{"38": "#257de0", ...} dans l'ordre de config.toml."""
    return {dep: PALETTE[i] if i < len(PALETTE) else GRIS for i, dep in enumerate(departements)}


def nom_dep(code):
    return f"Dép. {code}"


COULEURS_TYPE = {"Appartement": "#257de0", "Maison": "#f47230"}
BLEU = "#257de0"
ENCRE, ENCRE_2, GRILLE, AXE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def style(ax, titre, x=None, y=None):
    """Axes discrets : grille fine, pas de cadre haut/droite, textes gris."""
    ax.set_title(titre, loc="left", color=ENCRE, fontsize=12, pad=12)
    if x:
        ax.set_xlabel(x, color=ENCRE_2)
    if y:
        ax.set_ylabel(y, color=ENCRE_2)
    ax.grid(color=GRILLE, linewidth=0.8)
    ax.set_axisbelow(True)
    for cote in ("top", "right"):
        ax.spines[cote].set_visible(False)
    for cote in ("left", "bottom"):
        ax.spines[cote].set_color(AXE)
    ax.tick_params(colors=ENCRE_2)


def euros(x, _=None):
    return f"{x:,.0f}".replace(",", " ")


# ---------------------------------------------------------------- les graphiques

def figure_prix_mensuel(ventes, debut_test, couleurs, chemin):
    """1. Prix médian au m² par mois et par département."""
    ventes = ventes.assign(prix_m2=ventes.valeur_fonciere / ventes.surface_reelle_bati,
                           mois=ventes.date_mutation.dt.to_period("M").dt.to_timestamp())
    serie = ventes.groupby(["mois", "code_departement"])["prix_m2"].median().unstack()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for dep, couleur in couleurs.items():
        if dep not in serie:
            continue
        ax.plot(serie.index, serie[dep], color=couleur, linewidth=2, label=nom_dep(dep))
        ax.annotate(nom_dep(dep), (serie.index[-1], serie[dep].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=ENCRE_2, fontsize=9)
    ax.axvline(pd.Timestamp(debut_test), color=AXE, linestyle="--", linewidth=1)
    ax.annotate("début du test", (pd.Timestamp(debut_test), ax.get_ylim()[1]), xytext=(4, -12),
                textcoords="offset points", color=ENCRE_2, fontsize=9)
    ax.yaxis.set_major_formatter(euros)
    style(ax, "Prix médian au m² par mois (ventes nettoyées)", y="€/m²")
    # Légende sous le graphique : en haut à gauche, elle masquait la courbe de la Savoie
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, labelcolor=ENCRE_2)
    fig.tight_layout()
    fig.savefig(chemin, dpi=120)
    plt.close(fig)


def figure_nettoyage(rapport_nettoyage, chemin):
    """2. Effet du nettoyage : ventes restantes après chaque règle."""
    r = rapport_nettoyage.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    barres = ax.barh(r["regle"], r["ventes"], color=BLEU, height=0.6)
    for barre, pct in zip(barres, r["pct_restant"]):
        ax.annotate(f"{euros(barre.get_width())}  ({pct:.0f} %)", (barre.get_width(), barre.get_y() + 0.3),
                    xytext=(4, 0), textcoords="offset points", va="center", color=ENCRE_2, fontsize=9)
    ax.xaxis.set_major_formatter(euros)
    ax.set_xlim(0, r["ventes"].max() * 1.25)
    style(ax, "Effet du nettoyage : ventes restantes après chaque règle", x="ventes")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(chemin, dpi=120)
    plt.close(fig)


def figure_comparaison(comparaison_test, chemin):
    """3. Erreur médiane des trois approches sur le test."""
    c = comparaison_test.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 3))
    barres = ax.barh(c.index, c["erreur_mediane_eur"], color=BLEU, height=0.55)
    for barre, mape in zip(barres, c["mape_pct"]):
        ax.annotate(f"{euros(barre.get_width())} €  (MAPE {mape:.1f} %)",
                    (barre.get_width(), barre.get_y() + 0.275), xytext=(4, 0),
                    textcoords="offset points", va="center", color=ENCRE_2, fontsize=9)
    ax.xaxis.set_major_formatter(euros)
    ax.set_xlim(0, c["erreur_mediane_eur"].max() * 1.45)
    style(ax, "Erreur absolue médiane sur le semestre de test (plus bas = mieux)", x="€")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(chemin, dpi=120)
    plt.close(fig)


def figure_estime_reel(estimations, chemin):
    """4. Prix estimé contre prix réel, avec la bande ±20 %."""
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(estimations["valeur_fonciere"], estimations["estimation"], s=6, color=BLEU,
               alpha=0.25, linewidths=0)
    tous = pd.concat([estimations["valeur_fonciere"], estimations["estimation"]])
    bornes = [tous.quantile(0.001) * 0.9, tous.quantile(0.999) * 1.1]   # cadrage tiré des données
    ax.plot(bornes, bornes, color=ENCRE_2, linewidth=1)
    ax.fill_between(bornes, [b * 0.8 for b in bornes], [b * 1.2 for b in bornes], color=GRILLE, alpha=0.6,
                    label="±20 % du prix réel")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(bornes)
    ax.set_ylim(bornes)
    ax.xaxis.set_major_formatter(euros)
    ax.yaxis.set_major_formatter(euros)
    style(ax, "Prix estimé contre prix réel (test, échelles log)", x="prix réel (€)", y="prix estimé (€)")
    ax.legend(frameon=False, loc="upper left", labelcolor=ENCRE_2)
    fig.tight_layout()
    fig.savefig(chemin, dpi=120)
    plt.close(fig)


def mape_par_groupe(estimations):
    e = estimations.assign(err=(estimations.estimation - estimations.valeur_fonciere).abs()
                           / estimations.valeur_fonciere * 100)
    return e.groupby(["code_departement", "type_local"])["err"].mean().unstack()


def figure_erreurs_groupes(estimations, departements, chemin):
    """5. MAPE par département et par type de bien."""
    m = mape_par_groupe(estimations)
    m = m.loc[[d for d in departements if d in m.index]]   # ordre de config.toml
    fig, ax = plt.subplots(figsize=(9, 4))
    largeur = 0.38
    positions = range(len(m))
    for k, (typ, couleur) in enumerate(COULEURS_TYPE.items()):
        if typ not in m:
            continue
        decalage = [p + (k - 0.5) * (largeur + 0.02) for p in positions]   # 2 % d'écart entre barres
        barres = ax.bar(decalage, m[typ], width=largeur, color=couleur, label=typ)
        for barre in barres:
            ax.annotate(f"{barre.get_height():.1f} %", (barre.get_x() + largeur / 2, barre.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", color=ENCRE_2, fontsize=9)
    ax.set_xticks(list(positions), [nom_dep(d) for d in m.index])
    style(ax, "Erreur relative moyenne (MAPE) par département et type de bien — test", y="MAPE (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, labelcolor=ENCRE_2)
    fig.tight_layout()
    fig.savefig(chemin, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- le document

def tableau_md(df, format_valeur="{:,.1f}"):
    """DataFrame -> tableau Markdown (sans bibliothèque supplémentaire)."""
    entetes = [df.index.name or ""] + list(df.columns)
    lignes = ["| " + " | ".join(map(str, entetes)) + " |", "|" + "---|" * len(entetes)]
    for index, ligne in df.iterrows():
        valeurs = [format_valeur.format(v).replace(",", " ") if isinstance(v, (int, float)) else str(v)
                   for v in ligne]
        lignes.append("| " + " | ".join([str(index)] + valeurs) + " |")
    return "\n".join(lignes)


def executer(config):
    """Assemble le rapport à partir des sorties de preparer / entrainer / evaluer (et des modules)."""
    rapports, traite = config["chemins"]["rapports"], config["chemins"]["traite"]
    figures = rapports / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    ventes = pd.read_parquet(traite / "ventes.parquet")
    estimations = pd.read_parquet(traite / "estimations_test.parquet")
    nettoyage = pd.read_csv(rapports / "nettoyage.csv")
    cv = pd.read_csv(rapports / "comparaison_cv.csv", index_col="modele")
    test = pd.read_csv(rapports / "comparaison_test.csv", index_col="modele")
    with open(config["chemins"]["modeles"] / f"{config['modele']['nom_fichier']}.json", encoding="utf-8") as f:
        meta = json.load(f)

    departements = config["donnees"]["departements"]
    figure_prix_mensuel(ventes, config["modele"]["debut_test"], couleurs_departements(departements),
                        figures / "1_prix_mensuel.png")
    figure_nettoyage(nettoyage, figures / "2_nettoyage.png")
    figure_comparaison(test, figures / "3_comparaison_modeles.png")
    figure_estime_reel(estimations, figures / "4_estime_reel.png")
    figure_erreurs_groupes(estimations, departements, figures / "5_erreurs_groupes.png")

    f = meta["fourchette"]
    noms_cv = {"erreur_mediane_eur_moy": "Erreur médiane (€)", "erreur_mediane_eur_ecart": "± écart-type (€)",
               "mape_pct_moy": "MAPE (%)", "a_10pct_moy": "à ±10 % (%)", "a_20pct_moy": "à ±20 % (%)"}
    noms_test = {"erreur_mediane_eur": "Erreur médiane (€)", "mape_pct": "MAPE (%)",
                 "a_10pct": "à ±10 % (%)", "a_20pct": "à ±20 % (%)"}
    mape = mape_par_groupe(estimations).round(1)
    mape.index.name = "Département"

    nettoyage_md = nettoyage.set_index("regle")[
        ["lignes_retirees", "lignes", "pct_lignes_restant", "retirees", "ventes", "pct_restant"]]
    nettoyage_md.index.name = "Règle"
    nettoyage_md.columns = ["Lignes retirées", "Lignes restantes", "% lignes",
                            "Ventes retirées", "Ventes restantes", "% ventes"]

    sections = [
        "# EstimImmo — rapport généré automatiquement",
        "",
        f"Modèle créé le {meta['cree_le']} · entraînement {meta['periode_entrainement']['debut']} → "
        f"{meta['periode_entrainement']['fin']} ({euros(meta['periode_entrainement']['ventes'])} ventes) · "
        f"test {meta['periode_test']['debut']} → {meta['periode_test']['fin']} "
        f"({euros(meta['periode_test']['ventes'])} ventes) · scikit-learn {meta['versions']['scikit-learn']}.",
        "",
        "## 1. Volumétrie",
        "",
        volumetrie_markdown(tableau_volumetrie(config)),
        "",
        "## 2. Nettoyage",
        "",
        "Lignes du fichier et ventes (`id_mutation`) : avant R2, une vente occupe plusieurs lignes ; "
        "après R2, une ligne = une vente. Les seuils de prix au m² (R5) sont calculés avant le semestre de test.",
        "",
        tableau_md(nettoyage_md, "{:,.0f}"),
        "",
        "![Effet du nettoyage](figures/2_nettoyage.png)",
        "",
        "## 3. Le marché",
        "",
        "![Prix médian au m² par mois](figures/1_prix_mensuel.png)",
        "",
        "## 4. Comparaison des modèles",
        "",
        "### Validation croisée temporelle (5 plis, sur l'entraînement) — c'est elle qui a servi à choisir",
        "",
        tableau_md(cv[list(noms_cv)].rename(columns=noms_cv).rename_axis("Modèle")),
        "",
        "### Évaluation finale sur le semestre de test (utilisé une seule fois)",
        "",
        tableau_md(test[list(noms_test)].rename(columns=noms_test).rename_axis("Modèle")),
        "",
        "![Comparaison des modèles](figures/3_comparaison_modeles.png)",
        "",
        "![Estimé contre réel](figures/4_estime_reel.png)",
        "",
        "## 5. Erreurs par groupe (modèle retenu, test)",
        "",
        "MAPE (%) par département et type de bien :",
        "",
        tableau_md(mape),
        "",
        "![Erreurs par groupe](figures/5_erreurs_groupes.png)",
        "",
        "## 6. Fourchette d'estimation",
        "",
        f"Calibrée sur le dernier pli de validation (sans le test) : le prix réel est entre "
        f"**{f['rapport_bas']:.2f}** et **{f['rapport_haut']:.2f}** fois l'estimation pour "
        f"{f['couverture_visee']:.0%} des ventes visées. Couverture mesurée sur le test : "
        f"**{f['couverture_test']:.1%}**.",
    ]

    # Modules (s'ils ont été exécutés)
    for titre, fichier in [("Module — détection d'anomalies", "anomalies.md"),
                           ("Module — carte des prix", "carte.md")]:
        if (rapports / fichier).exists():
            contenu = (rapports / fichier).read_text(encoding="utf-8").split("\n", 1)[1]   # sans son titre
            sections += ["", f"## {titre}", contenu]

    chemin = rapports / "rapport.md"
    chemin.write_text("\n".join(sections) + "\n", encoding="utf-8")
    log.info("Rapport écrit : %s (5 graphiques dans %s)", chemin, figures)
    return chemin
