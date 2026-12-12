# DataForge · Prétraitement et classification des données

**Projet final de data mining** · Rapport de réalisation · Décembre 2026

## De l’observation à la prédiction

Une fleur mesurée en centimètres peut-elle être classée à partir de quatre mesures ? DataForge utilise cette question pour illustrer un parcours réutilisable sur un fichier du groupe. L’utilisateur peut contrôler les données, appliquer les méthodes du TP1, comparer quatre classifieurs sur les mêmes observations et saisir une nouvelle observation dans ses unités d’origine.

L’expérience de référence utilise les 150 fleurs d’Iris. Après le retrait de trois répétitions, KNN classe correctement 26 des 29 fleurs du jeu de test. Les trois autres classifieurs en classent correctement 25. La matrice de confusion situe les erreurs entre *Versicolor* et *Virginica*.

### Utilisation de l’interface

| Écran | Action de l’utilisateur | Résultat observable |
|---|---|---|
| Exploration | Importer un CSV, un classeur Excel à une feuille ou un fichier ARFF. Choisir la cible. | Dimensions, cinq premières lignes ou table complète, types, distributions et diagnostics. |
| Prétraitement | Choisir les variables et les transformations, puis les appliquer. | Comparaison avant/après, données préparées et export CSV. |
| Classification | Sélectionner les modèles, la part de test, la graine et les paramètres. | Modèles ajustés sur un échantillon d’apprentissage commun. |
| Évaluation | Choisir un modèle à examiner. | Comparaison, matrice de confusion, scores par classe et prédictions du test. |
| Prédiction | Renseigner les valeurs d’une observation. | Classe prédite et score associé à chaque classe. |

### Réalisation

Streamlit gère les écrans, les formulaires et les graphiques interactifs. L’état de chaque session contient la table importée, les corrections, la recette de préparation et le dernier entraînement réussi. Un nouvel import ou un changement de cible réinitialise les résultats associés. La correction des types et des modalités peut être annulée en rétablissant les données importées.

Les fonctions Python du dossier `atelier/` séparent la lecture, les transformations, les algorithmes et l’évaluation. NumPy et pandas permettent de suivre les calculs et de les tester indépendamment de l’interface. `app.py` constitue le point d’entrée.

## Les sept étapes du TP1

| Étape | Mise en œuvre et interprétation |
|---|---|
| 1. Comprendre les données | Les cinq premières lignes permettent de lire une observation. La fiche de chaque attribut donne son type, les effectifs renseignés et distincts, le mode et sa fréquence. Les mesures quantitatives ont aussi une moyenne, un écart-type d’échantillon et des quartiles. |
| 2. Traiter les manquants | Le nombre de cases manquantes est affiché par attribut. La médiane constitue le réglage initial des mesures et le mode celui des catégories. L’utilisateur peut choisir la moyenne, le mode numérique ou les lignes complètes. Une cible absente exclut la ligne de l’analyse supervisée. |
| 3. Vérifier les doublons | L’inspection montre les occurrences d’une même ligne. Le traitement retire les répétitions sur les prédicteurs retenus et la cible. Une deuxième vérification après imputation repère les lignes devenues identiques. |
| 4. Examiner les catégories | Les effectifs et les pourcentages montrent les modalités fréquentes et rares. Une correction explicite peut rapprocher deux libellés. L’encodage one-hot du TP1 retire la première modalité. L’aperçu peut aussi garder les libellés ou appliquer le codage complet ou ordinal. |
| 5. Examiner la dispersion | Le tableau présente minimum, Q1, médiane, Q3 et maximum. Les histogrammes montrent la forme de la distribution. Une boîte à moustaches signale les points hors des bornes Q1 − 1,5 × IQR et Q3 + 1,5 × IQR, où IQR = Q3 − Q1. |
| 6. Normaliser | Le Z-score calcule (x − moyenne) / écart-type de population. Le min–max calcule (x − minimum) / (maximum − minimum). Une mesure constante reçoit 0 sur l’apprentissage. Le choix des colonnes limite la transformation aux mesures concernées. |
| 7. Étudier les relations | Une matrice annotée présente la corrélation de Pearson sur les paires renseignées. Une valeur proche de +1 ou de −1 indique une relation linéaire forte. La redondance, le coût de mesure et le sens métier guident le choix des prédicteurs. |

### Deux décisions à expliquer à l’oral

**Valeurs aberrantes.** Le bornage IQR est facultatif. Une mesure rare peut être réelle. L’utilisateur peut consulter les lignes signalées et choisir les variables à borner après avoir vérifié les unités et le contexte de la mesure.

**Variables quantitatives.** Les codes binaires 0/1 repérés à l’import sont proposés comme catégories. La commande de correction des types permet d’ajuster la liste explicite des mesures. Les colonnes indicatrices générées par l’encodage échappent au calcul des quartiles et à la normalisation.

## Quatre modèles et un protocole commun

| Modèle | Décision et réglages |
|---|---|
| KNN | Distance euclidienne sur les prédicteurs numériques encodés. Les K voisins votent et la classe majoritaire l’emporte. Les réglages initiaux utilisent K = 5 et le Z-score pour rendre les échelles comparables. |
| Naïve Bayes | Le modèle combine les probabilités a priori des classes et les vraisemblances des attributs sous l’hypothèse d’indépendance conditionnelle. Une gaussienne modélise chaque mesure. Les fréquences catégorielles utilisent un lissage de Laplace, y compris pour une modalité inédite. |
| Arbre C4.5 | Le meilleur seuil numérique d’un attribut maximise son gain d’information. Une catégorie crée une branche par modalité. Parmi les attributs dont le gain atteint le gain moyen, le rapport entre gain et information du partage détermine le choix. L’élagage pessimiste peut remplacer un sous-arbre par une feuille, avec un facteur de confiance de 25 %. |
| Arbre CART | Chaque séparation est binaire et maximise la diminution pondérée de l’impureté de Gini, définie par 1 − Σ p². L’algorithme examine les seuils numériques de la matrice encodée. La profondeur maximale règle la complexité. |

Les arbres ont une profondeur maximale de 6 par défaut. L’implémentation pédagogique de C4.5 traite les valeurs manquantes en amont. Pour une modalité inédite à un nœud, elle utilise les effectifs de ce nœud. Son élagage met en œuvre le remplacement par une feuille. KNN et CART emploient l’encodage choisi, avec un one-hot complet lorsque l’aperçu conserve les libellés. C4.5 et Bayes conservent les catégories afin d’exploiter leur structure nominale.

### Éviter les fuites entre apprentissage et test

L’aperçu descriptif ajuste les transformations sur toutes les observations étiquetées. L’entraînement repart des données corrigées, retire les doublons bruts si l’option est active, puis effectue une séparation stratifiée reproductible. Chaque classe doit pouvoir être représentée dans les deux lots. Les imputations, les modalités connues, les bornes IQR et les échelles sont apprises sur l’apprentissage. Les mêmes règles transforment ensuite le test et les futures saisies. Si l’imputation recrée un doublon du lot d’apprentissage dans le test, le dédoublonnage actif l’écarte du test.

### Lire les métriques

L’exactitude est la proportion totale de classes correctement prédites. Pour une classe donnée, la précision vaut VP / (VP + FP), le rappel vaut VP / (VP + FN), la spécificité vaut VN / (VN + FP) et F1 vaut 2 × précision × rappel / (précision + rappel). VP, FP, FN et VN désignent les vrais positifs, faux positifs, faux négatifs et vrais négatifs. Une division par zéro reçoit 0. La moyenne macro donne le même poids à chaque classe. La moyenne pondérée tient compte de l’effectif réel de chacune.

## Expérience reproductible sur Iris

Les quatre mesures décrivent la longueur et la largeur du sépale et du pétale en centimètres. La cible `Espèce` comporte 50 *Setosa*, 50 *Versicolor* et 50 *Virginica*. Cette version d’Iris contient trois répétitions et aucune valeur manquante. Quatre largeurs de sépale sortent des bornes IQR de 2,05 et 4,05 cm. Les mesures ont été conservées. La longueur et la largeur du pétale ont une corrélation de 0,963 sur les données brutes.

**Réglages de l’expérience.** Les quatre prédicteurs sont conservés. L’imputation médiane, le dédoublonnage et le Z-score sont activés. Le bornage IQR est désactivé. La part de test demandée est 20 %, la graine vaut 42, K vaut 5 et la profondeur maximale vaut 6. C4.5 utilise l’élagage. La répartition effective est de 118 observations d’apprentissage et de 29 observations de test.

| Modèle | Correctes / test | Exactitude | Précision macro | Rappel macro | F1 macro |
|---|---:|---:|---:|---:|---:|
| KNN | 26 / 29 | 89,66 % | 90,24 % | 90,00 % | 89,97 % |
| Naïve Bayes | 25 / 29 | 86,21 % | 87,50 % | 86,67 % | 86,53 % |
| C4.5 | 25 / 29 | 86,21 % | 87,50 % | 86,67 % | 86,53 % |
| CART | 25 / 29 | 86,21 % | 87,50 % | 86,67 % | 86,53 % |

![Projection de 150 fleurs selon les longueurs du sépale et du pétale, et matrice de confusion de KNN sur les 29 observations du test.](figure-iris.png)

KNN reconnaît les neuf *Setosa* du test. Deux *Versicolor* sont prédites *Virginica* et une *Virginica* est prédite *Versicolor*. Pour *Versicolor*, le rappel atteint 8/10 et la précision 8/9. L’écart d’exactitude entre KNN et les autres méthodes représente une seule fleur. La conclusion dépend donc sensiblement du partage choisi.

**Nouvelle observation.** Pour un sépale de 5,2 × 3,4 cm et un pétale de 1,45 × 0,2 cm, les quatre modèles prédisent *Setosa*. Cette combinaison exacte de mesures est absente du fichier. Les cinq voisins de KNN votent pour cette classe.

## Exercice Housing et préparation de l’oral

Une observation de Boston Housing représente un secteur de recensement. Le fichier historique comprend 506 secteurs. `TP1.ipynb` suit les neuf questions du support et recalcule les constats sur le `HousingData.csv` chargé. Les valeurs manquantes et les doublons dépendent de la version distribuée en cours. [Notice de Boston Housing](https://lib.stat.cmu.edu/datasets/boston)

| Attribut | Signification dans le jeu historique |
|---|---|
| CRIM | Taux de criminalité par habitant de la commune. |
| ZN | Part des terrains résidentiels zonés pour des parcelles de plus de 25 000 pieds carrés. |
| INDUS | Part des terrains affectés aux activités économiques hors commerce de détail. |
| CHAS | Indication binaire qu’un secteur borde la rivière Charles. |
| NOX | Concentration en oxydes d’azote, en parties pour dix millions. |
| RM | Nombre moyen de pièces par logement. |
| AGE | Part des logements occupés par leur propriétaire construits avant 1940. |
| DIS | Distance pondérée à cinq pôles d’emploi de Boston. |
| RAD | Indice d’accessibilité aux grands axes routiers radiaux. |
| TAX | Taux d’imposition foncière pour 10 000 dollars de valeur imposable. |
| PTRATIO | Nombre d’élèves par enseignant dans la commune. |
| B | Indice historique 1 000 × (Bk − 0,63)², dérivé de la proportion Bk de résidents noirs. Sa construction raciale est contestée. |
| LSTAT | Part de la population classée dans la catégorie socio-économique inférieure selon les auteurs. |
| MEDV | Valeur médiane des logements occupés par leur propriétaire, en milliers de dollars de l’époque. |

**Choix de la cible.** `MEDV` est un prix continu et sa prédiction directe relève de la régression. Pour un exercice de classification, l’application propose `CHAS` quand le fichier contient `CHAS` et `MEDV`. Les deux classes indiquent si le secteur borde la rivière. Le rappel de la classe rare complète alors l’exactitude globale.

**Organisation proposée.** Le groupe peut répartir l’import et l’exploration, le prétraitement, les classifieurs, puis l’évaluation et l’intégration. Pour la démonstration du 13 décembre, la personne désignée peut suivre le parcours Iris de la page précédente. Chaque membre peut le reproduire, expliquer une erreur de la matrice et justifier la séparation des données. La remise du 12 décembre comprend le lien du dépôt et le présent rapport.

**Sources.** Le CSV Iris reprend les observations du fichier d’exemple `iris.arff` de SciPy, avec des en-têtes français et des libellés d’espèce raccourcis. La définition du gain ratio et de l’élagage s’appuie sur les travaux de Quinlan. [Iris, dépôt UCI](https://doi.org/10.24432/C56C76) · [Quinlan, *C4.5: Programs for Machine Learning*](https://www.sciencedirect.com/book/9780080500584/c45)
