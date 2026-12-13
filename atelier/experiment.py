"""Séparation stratifiée, évaluation multiclasses et prédiction en unités d'origine."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import DataError
from .models import DecisionTree, KNearest, NaiveBayes
from .preprocessing import Processor, Recipe, clean_rows, distinct_rows


ALGORITHMS = {'knn': 'KNN', 'bayes': 'Naïve Bayes', 'c45': 'Arbre C4.5', 'cart': 'Arbre CART'}
ENCODED = {'knn', 'cart'}


def stratified_split(labels: pd.Series, test_percent: int, seed: int):
    classes, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if len(classes) < 2:
        raise DataError('Il faut au moins deux classes dans la cible après le nettoyage.')
    rare = classes[counts < 2]
    if len(rare):
        examples = ', '.join(map(str, rare[:5]))
        raise DataError(f'Chaque classe doit avoir deux observations utilisables pour figurer dans les deux lots. Classes trop rares : {examples}. Vérifiez la cible et le nettoyage.')
    if not 1 <= test_percent <= 99 or not 0 <= seed <= 2**32 - 1:
        raise DataError('Vérifiez la proportion de test et la graine aléatoire.')
    ideal = counts * test_percent / 100
    allocation = np.clip(np.floor(ideal).astype(int), 1, counts - 1)
    desired = int(np.clip(np.floor(len(labels) * test_percent / 100 + .5), len(classes), len(labels) - len(classes)))
    while allocation.sum() < desired:
        index = np.argmax(np.where(allocation < counts - 1, ideal - allocation, -np.inf))
        allocation[index] += 1
    while allocation.sum() > desired:
        index = np.argmax(np.where(allocation > 1, allocation - ideal, -np.inf))
        allocation[index] -= 1
    rng = np.random.default_rng(seed)
    train, test = [], []
    for index, size in enumerate(allocation):
        group = rng.permutation(np.flatnonzero(inverse == index))
        test.extend(group[:size])
        train.extend(group[size:])
    return rng.permutation(train), rng.permutation(test)


@dataclass
class Evaluation:
    matrix: np.ndarray
    by_class: pd.DataFrame
    summary: dict[str, float]
    weighted: dict[str, float]
    roc: dict | None = None        # classe -> (taux de faux positifs, taux de vrais positifs)
    macro_roc: tuple | None = None  # courbe moyenne des classes, sur une grille commune


def _auc(positive: np.ndarray, scores: np.ndarray) -> float:
    """Aire sous la courbe ROC (statistique de Mann-Whitney, ex aequo comptés pour moitié)."""
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if not n_pos or not n_neg:
        return float('nan')
    ranks = pd.Series(scores).rank(method='average').to_numpy()
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def roc_curve(positive: np.ndarray, scores: np.ndarray):
    """Courbe ROC d'une classe contre les autres : un point par seuil distinct, de (0, 0) à (1, 1)."""
    positive = np.asarray(positive, dtype=bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if not n_pos or not n_neg:
        return None
    order = np.argsort(-scores, kind='stable')
    scores, positive = scores[order], positive[order]
    last_of_tie = np.r_[np.flatnonzero(np.diff(scores)), len(scores) - 1]
    tpr = np.r_[0., np.cumsum(positive)[last_of_tie] / n_pos]
    fpr = np.r_[0., np.cumsum(~positive)[last_of_tie] / n_neg]
    return fpr, tpr


def _macro_roc(curves: dict, points: int = 101):
    """Moyenne des taux de vrais positifs des classes sur une grille commune de faux positifs."""
    if not curves:
        return None
    grid = np.linspace(0, 1, points)
    return grid, np.mean([np.interp(grid, fpr, tpr) for fpr, tpr in curves.values()], axis=0)


def evaluate(expected, predicted, classes, probabilities=None) -> Evaluation:
    """Les noms internes sont toujours en français ; l'écran les traduit à l'affichage."""
    expected, predicted = np.asarray(expected), np.asarray(predicted)
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    np.add.at(matrix, (expected, predicted), 1)
    true_positive = matrix.diagonal()
    support, predicted_totals = matrix.sum(axis=1), matrix.sum(axis=0)
    true_negative = matrix.sum() - support - predicted_totals + true_positive

    def divide(a, b):
        return np.divide(a, b, out=np.zeros(len(a), dtype=float), where=b != 0)

    precision = divide(true_positive, predicted_totals)
    recall = divide(true_positive, support)
    specificity = divide(true_negative, matrix.sum() - support)
    f1 = divide(2 * precision * recall, precision + recall)
    scores = {'Précision': precision, 'Rappel': recall, 'F1': f1, 'Spécificité': specificity}
    if probabilities is not None:
        probabilities = np.asarray(probabilities, dtype=float)
        scores['AUC'] = np.array([_auc(expected == index, probabilities[:, index]) for index in range(len(classes))])
    by_class = pd.DataFrame({'Classe': classes, 'Effectif': support, **scores})
    accuracy = float(true_positive.sum() / matrix.sum())
    summary = {'Exactitude': accuracy, "Taux d'erreur": 1 - accuracy,
               **{name: float(np.nanmean(values)) if not np.isnan(values).all() else float('nan')
                  for name, values in scores.items()}}
    weighted = {}
    for name, values in scores.items():
        valid = ~np.isnan(values)
        weighted[name] = float(np.average(values[valid], weights=support[valid])) if valid.any() and support[valid].sum() else float('nan')
    curves = None
    if probabilities is not None:
        curves = {}
        for index, name in enumerate(classes):
            curve = roc_curve(expected == index, probabilities[:, index])
            if curve is not None:
                curves[str(name)] = curve
    return Evaluation(matrix, by_class, summary, weighted, curves, _macro_roc(curves) if curves else None)


@dataclass(frozen=True)
class TrainOptions:
    algorithms: tuple[str, ...] = tuple(ALGORITHMS)
    test_percent: int = 20
    seed: int = 42
    k: int = 5
    depth: int = 6
    prune: bool = True


@dataclass
class Run:
    processor: Processor
    options: TrainOptions
    models: dict
    results: dict[str, Evaluation]
    classes: np.ndarray
    train_indices: tuple
    test_indices: tuple
    predictions: pd.DataFrame

    def predict(self, algorithm: str, values: dict):
        if algorithm not in self.models:
            raise DataError('Choisissez un modèle entraîné.')
        raw = pd.DataFrame([values])
        transformed = self.processor.transform_imputed(self.processor.impute(raw))
        features = self.processor.encode(transformed) if algorithm in ENCODED else transformed
        probabilities = self.models[algorithm].predict_proba(features)[0]
        return self.classes[np.argmax(probabilities)], pd.Series(probabilities, index=self.classes, name='Score')


def _check(options: TrainOptions) -> None:
    if not options.algorithms or not set(options.algorithms).issubset(ALGORITHMS):
        raise DataError('Sélectionnez au moins un des quatre algorithmes.')
    if not 1 <= options.depth <= 24:
        raise DataError('La profondeur des arbres doit être comprise entre 1 et 24.')


def _make_model(key: str, options: TrainOptions):
    if key == 'knn':
        return KNearest(options.k)
    if key == 'bayes':
        return NaiveBayes()
    return DecisionTree(key, options.depth, options.prune)


def _fit_once(features, labels, train, test, recipe: Recipe, options: TrainOptions, classes=None, strict=True):
    """Ajuste le prétraitement et les modèles sur train, puis les évalue sur test."""
    processor, imputed_train, y_train = Processor.fit(features.iloc[train], labels.iloc[train], recipe)
    y_test = labels.iloc[test]
    imputed_test = processor.impute(features.iloc[test])
    if recipe.deduplicate:
        reference = imputed_train.copy()
        reference[recipe.target] = y_train
        imputed_test, y_test = distinct_rows(imputed_test, y_test, reference)
        if strict and (y_test.empty or not set(y_train.unique()).issubset(y_test.unique())):
            raise DataError('Après imputation et suppression des doublons, une classe a disparu du test. Changez la graine, la part de test ou la sélection des variables.')
        if y_test.empty:
            raise DataError('Un pli de validation ne contient plus aucune observation après la suppression des doublons. Réduisez le nombre de plis.')
    if classes is None:
        classes = np.unique(y_train.to_numpy())
    train_encoded = np.searchsorted(classes, y_train.to_numpy())
    test_encoded = np.searchsorted(classes, y_test.to_numpy())
    native_train = processor.transform_imputed(imputed_train)
    native_test = processor.transform_imputed(imputed_test)
    if ENCODED.intersection(options.algorithms):
        matrix_train, matrix_test = processor.encode(native_train), processor.encode(native_test)
        if not matrix_train.shape[1]:
            raise DataError('L’encodage a supprimé toutes les colonnes constantes. Choisissez le one-hot complet ou ajoutez une variable.')
    models, results = {}, {}
    predictions = pd.DataFrame({'Classe réelle': y_test})
    for key in options.algorithms:
        model = _make_model(key, options)
        x_train, x_test = (matrix_train, matrix_test) if key in ENCODED else (native_train, native_test)
        model.fit(x_train, train_encoded, len(classes))
        probabilities = model.predict_proba(x_test)
        predicted = probabilities.argmax(axis=1)
        models[key] = model
        results[key] = evaluate(test_encoded, predicted, classes, probabilities)
        predictions[ALGORITHMS[key]] = classes[predicted]
    return Run(processor, options, models, results, classes, tuple(y_train.index), tuple(y_test.index), predictions)


def train_models(frame: pd.DataFrame, recipe: Recipe, options: TrainOptions) -> Run:
    _check(options)
    features, labels = clean_rows(frame, recipe)
    train, test = stratified_split(labels, options.test_percent, options.seed)
    return _fit_once(features, labels, train, test, recipe, options)


def stratified_folds(labels: pd.Series, folds: int, seed: int) -> list[np.ndarray]:
    """Répartit chaque classe à tour de rôle entre les plis, après un mélange reproductible."""
    if not 2 <= folds <= len(labels):
        raise DataError(f'Le nombre de plis doit être compris entre 2 et {len(labels)}.')
    classes, inverse = np.unique(labels, return_inverse=True)
    if len(classes) < 2:
        raise DataError('Il faut au moins deux classes dans la cible après le nettoyage.')
    rng = np.random.default_rng(seed)
    assignment = np.empty(len(labels), dtype=int)
    start = 0
    for index in range(len(classes)):
        members = rng.permutation(np.flatnonzero(inverse == index))
        assignment[members] = (start + np.arange(len(members))) % folds
        start = (start + len(members)) % folds
    return [np.flatnonzero(assignment == fold) for fold in range(folds)]


def cross_validate(frame: pd.DataFrame, recipe: Recipe, options: TrainOptions, folds: int = 5) -> pd.DataFrame:
    """Validation croisée stratifiée à k plis : le prétraitement est réappris sur chaque lot d'apprentissage."""
    _check(options)
    features, labels = clean_rows(frame, recipe)
    classes = np.unique(labels.to_numpy())
    parts = stratified_folds(labels, folds, options.seed)
    rows = []
    for fold, test in enumerate(parts, 1):
        train = np.concatenate([part for index, part in enumerate(parts, 1) if index != fold])
        run = _fit_once(features, labels, train, test, recipe, options, classes=classes, strict=False)
        for key, result in run.results.items():
            rows.append({'Pli': fold, 'Modèle': key, 'Exactitude': result.summary['Exactitude'],
                         "Taux d'erreur": result.summary["Taux d'erreur"], 'F1': result.summary['F1']})
    return pd.DataFrame(rows)
