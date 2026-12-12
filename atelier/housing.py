"""Dictionnaire des attributs de la version classique de Boston Housing."""
HOUSING = {
    'CRIM': 'Taux de criminalité par habitant de la commune.',
    'ZN': 'Part des terrains résidentiels réservés à des parcelles de plus de 25 000 pieds carrés (%).',
    'INDUS': 'Part des terrains affectés aux activités économiques hors commerce de détail dans la commune (%).',
    'CHAS': 'Indicatrice de proximité avec la rivière Charles. 1 si le secteur la borde, 0 sinon.',
    'NOX': 'Concentration en oxydes d’azote, en parties pour dix millions.',
    'RM': 'Nombre moyen de pièces par logement.',
    'AGE': 'Part des logements occupés par leur propriétaire construits avant 1940 (%).',
    'DIS': 'Distance pondérée à cinq pôles d’emploi de Boston.',
    'RAD': 'Indice d’accessibilité aux grands axes routiers radiaux.',
    'TAX': 'Taux d’imposition foncière pour 10 000 dollars de valeur imposable.',
    'PTRATIO': 'Nombre d’élèves par enseignant dans la commune.',
    'B': 'Indice historique 1 000 × (Bk − 0,63)², où Bk est la proportion de résidents noirs dans la commune. Cette construction raciale est contestée et ne permet pas de retrouver directement la proportion.',
    'LSTAT': 'Part de la population classée dans la catégorie socio-économique inférieure selon la définition historique des auteurs (%).',
    'MEDV': 'Valeur médiane des logements occupés par leur propriétaire, en milliers de dollars de l’époque.',
}

HOUSING_EN = {
    'CRIM': 'Per-capita crime rate by town.',
    'ZN': 'Share of residential land zoned for lots over 25,000 square feet (%).',
    'INDUS': 'Share of non-retail business acres per town (%).',
    'CHAS': 'Charles River proximity indicator. 1 if the tract borders the river, 0 otherwise.',
    'NOX': 'Nitric oxide concentration in parts per ten million.',
    'RM': 'Average number of rooms per dwelling.',
    'AGE': 'Share of owner-occupied homes built before 1940 (%).',
    'DIS': 'Weighted distance to five Boston employment centres.',
    'RAD': 'Accessibility index to radial highways.',
    'TAX': 'Property tax rate per $10,000.',
    'PTRATIO': 'Pupil-to-teacher ratio in town.',
    'B': 'Historical index 1000 × (Bk − 0.63)², where Bk is the proportion of black residents. This racial construction is contested and does not directly recover the proportion.',
    'LSTAT': 'Share of the population in a lower socioeconomic status under the authors’ historical definition (%).',
    'MEDV': 'Median value of owner-occupied homes in thousands of historical dollars.',
}
