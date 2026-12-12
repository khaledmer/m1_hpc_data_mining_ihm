# DataForge · Atelier de data mining

Application **Streamlit** en français pour explorer un fichier, appliquer le TP1, comparer KNN, Naïve Bayes, C4.5 et CART, puis prédire la classe d’une nouvelle observation. L’ouverture charge automatiquement Iris. Les observations, les réglages et les modèles appartiennent à la session du navigateur.

## Lancer l’application

Depuis la racine du projet, avec Python 3.11 à 3.13, créez un environnement virtuel puis activez-le.

```bash
python -m venv .venv
source .venv/bin/activate
```

Sous Windows PowerShell, la commande d’activation est `.venv\Scripts\Activate.ps1`.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Ouvrez l’adresse affichée par Streamlit, habituellement `http://localhost:8501`. Le fichier de démonstration et la police sont inclus dans le projet.

## Démonstration en cinq étapes

1. Dans **Exploration**, inspectez les cinq premières fleurs, puis les statistiques, les histogrammes, les boîtes à moustaches et la corrélation. **Réglages des données** permet de changer de cible et de corriger les types ou les modalités.
2. Dans **Prétraitement**, appliquez les réglages proposés. Sur Iris, l’aperçu passe de 150 à 147 lignes après suppression de trois doublons. Le bouton de téléchargement exporte la table préparée.
3. Dans **Classification**, entraînez les quatre modèles avec 20 % de test, une graine de 42, K = 5 et une profondeur de 6. Les paramètres d’imputation, d’encodage et de normalisation sont recalculés sur le lot d’apprentissage.
4. Dans **Évaluation**, examinez les 29 prédictions de test, le taux d’erreur, l’AUC, l’arbre appris par C4.5 ou CART et, si besoin, une validation croisée à k plis. KNN en trouve 26 correctes. La matrice montre deux *Versicolor* prédites *Virginica* et une confusion dans le sens inverse.
5. Dans **Prédiction**, saisissez une longueur et une largeur de sépale de 5,2 et 3,4 cm, puis une longueur et une largeur de pétale de 1,45 et 0,2 cm. Avec ces réglages, les quatre modèles prédisent **Setosa**.

## Importer ses données

| Format | Lecture |
|---|---|
| CSV | En-têtes uniques sur la première ligne. Détection de virgule, point-virgule, tabulation ou barre verticale. Séparateur ajustable. Encodages UTF-8, UTF-16 avec marque et Windows-1252. Les virgules décimales sont reconnues avec un séparateur autre que la virgule. |
| Excel | `.xlsx` et `.xls` à une seule feuille, avec en-têtes sur la première ligne. Un classeur à plusieurs feuilles déclenche un message indiquant leur nombre. |
| ARFF | Lignes denses ou creuses, colonnes numériques, nominales, chaînes et dates conservées en texte. Le symbole `?` non cité marque une valeur manquante. |

L’import accepte un fichier jusqu’à 32 Mo. Dans un CSV ou un classeur, une cellule vide, `?`, `NA`, `N/A`, `NaN` ou `null` signale une valeur manquante. Les guillemets restés autour d’une valeur (par exemple `"7420"`) sont retirés, et une colonne d’index sans nom écrite par pandas (`Unnamed: 0` contenant 0, 1, 2…) est ignorée. Les colonnes 0/1 détectées sont proposées comme catégories. La liste des attributs quantitatifs est modifiable. La cible peut avoir des libellés textuels ou des codes numériques. L’entraînement stratifié requiert deux classes au minimum et deux observations utilisables par classe.

## TP1 et rapport

Le guide du TP1 intégré à l’application présente le dictionnaire des 14 attributs de Boston Housing. Les étapes du TP1 (types, manquants, doublons, catégories, cinq valeurs, box plots, normalisation et corrélation) sont disponibles dans les écrans **Exploration** et **Prétraitement**.

Le rapport présente les méthodes, la prévention des fuites de données, les mesures expérimentales, la matrice de confusion et la préparation de la soutenance. [Rapport PDF](rapport/rapport.pdf) · [Version modifiable](rapport/rapport.md)

## Vérifier les résultats

```bash
python -m unittest discover -s tests -v
```

La suite couvre les imports, le dédoublonnage après imputation, les règles apprises sur le train, les séparations de C4.5 et CART, les métriques et une nouvelle prédiction. Le test Streamlit AppTest suit les boutons de l’interface depuis l’exploration jusqu’à la prédiction. GitHub Actions lance ces tests avec les dépendances installées à chaque envoi au dépôt.

## Contenu du projet

| Chemin | Rôle |
|---|---|
| `app.py` | Point d’entrée Streamlit et navigation. |
| `atelier/data.py`, `atelier/preprocessing.py` | Lecture, contrôle des types, statistiques et transformations du TP1. |
| `atelier/models.py`, `atelier/experiment.py` | Quatre classifieurs, séparation stratifiée, mesures et inférence. |
| `atelier/workspace.py` | État du fichier, de la préparation et du dernier entraînement. |
| `atelier/exploration.py`, `atelier/screens.py`, `atelier/charts.py`, `atelier/presentation.py` | Contrôles et visualisations de l’interface. |
| `donnees/iris.csv` | Observations de l’expérience de référence. |

Le jeu Iris est attribué à R. A. Fisher et distribué par le dépôt UCI sous licence CC BY 4.0. Le fichier fourni conserve les mesures de la version ARFF, traduit les en-têtes et abrège les noms des espèces. [Notice UCI](https://doi.org/10.24432/C56C76) · [Exemple ARFF de SciPy](https://github.com/scipy/scipy/blob/main/scipy/io/arff/tests/data/iris.arff) · [Licence CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Pour la remise du **12 décembre 2026**, déposez les fichiers du projet, y compris `rapport/rapport.pdf`, à la racine de votre dépôt GitHub. Le lien à remettre est l’URL de ce dépôt. Le parcours Iris ci-dessus sert de fil conducteur pour la démonstration du **13 décembre**.
