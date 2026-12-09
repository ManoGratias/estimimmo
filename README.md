# EstimImmo

Estimateur de prix immobilier entraîné sur les données publiques **DVF géolocalisées** (Etalab).
Projet du module *Scripting Python* — Bachelor 3 IA & Big Data — réalisé **seul**.

> « Combien vaut un appartement de 45 m², 2 pièces, à cette adresse ? »
> → un prix, une fourchette, et les 5 ventes comparables qui le justifient.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS : source .venv/bin/activate)
pip install -r requirements.txt   # versions figées
pip install -e .                  # le paquet estimimmo (src/estimimmo)
```

Python 3.11+. Aucune donnée ni aucun modèle dans le dépôt : tout se régénère.

## Commandes

Toutes se lancent depuis la racine du projet ; chaque exécution écrit un journal dans `logs/`
et renvoie un code de sortie non nul en cas d'échec.

| Commande | Rôle |
|---|---|
| `python -m estimimmo pipeline` | **refait tout depuis zéro**, dans l'ordre ci-dessous |
| `python -m estimimmo telecharger` | télécharge les fichiers DVF (sans retélécharger un fichier valide, réessais à attente exponentielle) |
| `python -m estimimmo preparer` | Parquet partitionné année/département, rapport de volumétrie, nettoyage tracé |
| `python -m estimimmo entrainer` | compare les modèles en validation croisée temporelle, sauvegarde le modèle retenu |
| `python -m estimimmo evaluer` | évaluation finale, une seule fois, sur le semestre de test |
| `python -m estimimmo anomalies` | module : ventes suspectes et effet de leur retrait |
| `python -m estimimmo carte` | module : carte interactive des prix et des erreurs |
| `python -m estimimmo rapport` | rapport Markdown avec graphiques (`reports/rapport.md`) |
| `python -m estimimmo estimer ...` | estime un bien (voir ci-dessous) |
| `python -m pytest` | 30 tests |

```bash
python -m estimimmo estimer --type Appartement --surface 45 --pieces 2 --adresse "Place Saint-Léger, Chambéry"
python -m estimimmo estimer --type Maison --surface 110 --pieces 5 --terrain 600 --lon 5.7245 --lat 45.1885
```

Tous les paramètres (départements, années, chemins, seuils, graines…) sont dans **`config.toml`** :
aucun chemin ni paramètre n'est écrit en dur dans le code.

## Organisation du code

```
src/estimimmo/
  __main__.py         interface en ligne de commande (argparse, sous-commandes, codes de sortie)
  config.py           lecture de config.toml
  journal.py          journal de chaque exécution (console + logs/)
  reessai.py          décorateur @reessayer (attente exponentielle)
  ingestion.py        téléchargement
  stockage.py         CSV -> Parquet partitionné, types explicites
  volumetrie.py       lignes et tailles CSV / Parquet par partition
  nettoyage.py        les 5 règles de nettoyage et leur rapport
  caracteristiques.py caractéristiques, dont le prix de voisinage sans fuite
  modele.py           découpage temporel, 3 approches, validation croisée, évaluation, sauvegarde
  estimation.py       prix, fourchette, comparables, géocodage d'adresse
  rapport.py          rapport Markdown + graphiques
  anomalies.py        module détection d'anomalies
  carte.py            module carte des prix
tests/                30 tests pytest
```

## Choix et résultats

### Données
Isère (38), Savoie (73) et Drôme (26), années 2023 à 2025 : 9 fichiers, 405 126 lignes.
Trois marchés contrastés : urbain (Grenoble), montagne (stations de ski), plus rural.
En Parquet, les données sont 4 fois plus petites que le CSV décompressé (17 Mo contre 70 Mo).

### Nettoyage (5 règles, chacune une fonction testée)

Le rapport (`reports/nettoyage.md`) donne pour chaque règle les **lignes** et les **ventes** retirées
(avant R2, une vente occupe plusieurs lignes ; après R2, une ligne = une vente). Ventes restantes :

| Règle | Ventes restantes |
|---|---|
| Données brutes | 149 587 |
| R1 Ventes simples (`nature_mutation = Vente`) | 138 021 |
| R2 Un seul logement par vente (regroupement par `id_mutation`) | 84 068 |
| R3 Prix, surface, coordonnées présents | 83 364 |
| R4 Surface ≥ 9 m² (minimum légal) | 83 354 |
| R5 Prix au m² entre les quantiles 1 % et 99 % par département et type | 81 680 |

**Le piège DVF, et un second piège découvert dans les données** : une vente occupe plusieurs lignes,
avec le prix répété sur chacune. De plus, un même logement est **recopié** quand son terrain a plusieurs
natures de culture (« sols », « jardins »). Un regroupement naïf aurait écarté à tort 6 018 ventes d'un
seul logement. R2 identifie donc un logement par (parcelle, type, surface, pièces), et la surface du
terrain est la somme des parcelles **distinctes**.
Les seuils de R5 sont calculés **avant** le semestre de test, pour ne pas utiliser le futur.

### Caractéristiques
Surface, pièces, type, terrain, coordonnées, année, mois, et le **prix médian au m² du voisinage** :
les ventes de la même commune des **12 mois précédents, jour même exclu**
(`rolling("365D", closed="left")`), avec repli sur le département sous 5 ventes.
Un test prouve que ni la vente elle-même, ni une vente du même jour, ni une vente future ne l'influencent.

### Modèles
Découpage temporel : entraînement jusqu'au 30/06/2025 (67 269 ventes), **test** sur juillet-décembre 2025
(14 411 ventes), jamais utilisé pour les choix. Validation croisée temporelle (`TimeSeriesSplit`, 5 plis)
sur l'entraînement. Toute la préparation est dans des `Pipeline` scikit-learn.

| Évaluation finale (test) | Erreur médiane | MAPE | à ±10 % | à ±20 % |
|---|---|---|---|---|
| Référence naïve (médiane €/m² commune × surface) | 38 353 € | 31.0 % | 26.3 % | 50.4 % |
| Linéaire (Ridge, log prix) | 44 551 € | 34.4 % | 21.6 % | 42.3 % |
| **Gradient boosting (log prix) — retenu** | **33 537 €** | **26.4 %** | **28.7 %** | **55.5 %** |

- Le modèle retenu est choisi **automatiquement** : le plus bas sur `critere_choix` (erreur médiane) en
  validation croisée (`config.toml`). C'est le boosting sur log(prix) ; le test confirme le classement et des scores du même ordre.
- Les trois approches, y compris la référence naïve, sont dans des `Pipeline` scikit-learn.
- Le modèle linéaire fait moins bien que la référence : un effet linéaire de la longitude ou de la latitude n'a pas de sens pour un marché immobilier.
- Apprendre `log(prix)` améliore le MAPE (31.3 → 28.9 % en validation croisée) mais pas les parts à ±10/20 % : un gain réel mais modeste.
- Le plus difficile : la **Savoie** (prix très variables entre stations) et les **maisons** (DVF ne dit rien de leur état).

**Fourchette** : le rapport prix réel / prix estimé est calibré sur le dernier pli de validation (sans le test).
80 % visés, **81,4 % mesurés** sur le test.

**Limites** : DVF ne connaît ni l'état du bien, ni l'étage, ni le DPE, ni la vue ; une estimation sur deux reste à
plus de 20 % du prix réel. Pour les ventes de début 2023, la fenêtre de voisinage est plus courte que 12 mois,
car les données commencent en janvier 2023.

**Reproductibilité** : graines fixées ; `python -m estimimmo pipeline` relancé depuis zéro redonne exactement
les mêmes scores. Le modèle est sauvegardé avec ses métadonnées (`models/modele_prix.json` : date, versions,
périodes, caractéristiques, scores, fourchette).

## Modules réalisés

### Détection d'anomalies (niveau 2)
`IsolationForest` (2 %) sur des indicateurs appris sur l'entraînement seul : prix au m², surface, écart au prix
du secteur, m² par pièce, terrain, type. Résultat : 1 346 ventes suspectes, dont 722 à un prix très bas pour le secteur.

**Analyse à la main de l'échantillon** (`reports/anomalies.md`) :
- *À VÉRIFIER ET RÉDIGER PAR MOI.* Premières observations sur les 15 ventes les plus suspectes :
  - une majorité de maisons vendues 3 à 12 fois sous le prix du secteur, souvent avec un grand terrain
    (ex. 75 m² à Mercury pour 20 000 €) : probablement des ruines, des granges ou des ventes en famille ;
  - des surfaces avec « 1 pièce » pour 187 ou 345 m² : sans doute une saisie incomplète du nombre de pièces ;
  - deux ventes à **Courchevel** (plus de 16 000 €/m²) sont **plausibles** : du luxe en station.
    IsolationForest repère « l'inhabituel », pas seulement l'erroné.

**Effet du retrait** (même modèle, même test) : 33 537 € → 33 632 € d'erreur médiane, MAPE 26.4 → 26.6 %,
mais à ±20 % : 55.5 → 55.8 %. **Retirer les ventes suspectes n'améliore pas le modèle** : le boosting sur
`log(prix)` est déjà robuste à ces valeurs, et certaines « anomalies » sont de vraies ventes.

### Carte des prix (niveau 1)
`reports/carte_prix.html` (folium) : prix médian au m² des 825 communes ayant au moins 10 ventes, et une
seconde couche avec l'erreur du modèle par commune sur le test. Les communes les plus chères sont les stations
de Savoie (Val-d'Isère, Courchevel, Les Allues, Tignes). Données agrégées par commune : aucune vente individuelle
n'est affichée.

## Données personnelles
Les données décrivent des biens, pas des personnes. Les comparables et les rapports ne montrent jamais d'adresse :
seulement la commune et la distance.
