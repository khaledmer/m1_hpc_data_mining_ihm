"""Séparation stratifiée, évaluation multiclasses et prédiction en unités d'origine."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import DataError
from .models import DecisionTree, KNearest, NaiveBayes
from .preprocessing import Processor, Recipe, clean_rows, distinct_rows
from .i18n import lang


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


def evaluate(expected, predicted, classes) -> Evaluation:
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
    if lang() == 'en':
        scores = {'Precision': precision, 'Recall': recall, 'F1': f1, 'Specificity': specificity}
        by_class = pd.DataFrame({'Class': classes, 'Count': support, **scores})
    else:
        scores = {'Précision': precision, 'Rappel': recall, 'F1': f1, 'Spécificité': specificity}
        by_class = pd.DataFrame({'Classe': classes, 'Effectif': support, **scores})
    accuracy = float(true_positive.sum() / matrix.sum())
    internal_names = {'Precision': 'Précision', 'Recall': 'Rappel', 'F1': 'F1', 'Specificity': 'Spécificité'}
    summary = {'Exactitude': accuracy,
               **{internal_names.get(name, name): float(values.mean()) for name, values in scores.items()}}
    weighted = {internal_names.get(name, name): float(np.average(values, weights=support))
                for name, values in scores.items()}
    return Evaluation(matrix, by_class, summary, weighted)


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


def train_models(frame: pd.DataFrame, recipe: Recipe, options: TrainOptions) -> Run:
    if not options.algorithms or not set(options.algorithms).issubset(ALGORITHMS):
        raise DataError('Sélectionnez au moins un des quatre algorithmes.')
    if not 1 <= options.depth <= 24:
        raise DataError('La profondeur des arbres doit être comprise entre 1 et 24.')
    features, labels = clean_rows(frame, recipe)
    train, test = stratified_split(labels, options.test_percent, options.seed)
    processor, imputed_train, y_train = Processor.fit(features.iloc[train], labels.iloc[train], recipe)
    y_test = labels.iloc[test]
    imputed_test = processor.impute(features.iloc[test])
    if recipe.deduplicate:
        reference = imputed_train.copy()
        reference[recipe.target] = y_train
        imputed_test, y_test = distinct_rows(imputed_test, y_test, reference)
        if y_test.empty or not set(y_train.unique()).issubset(y_test.unique()):
            raise DataError('Après imputation et suppression des doublons, une classe a disparu du test. Changez la graine, la part de test ou la sélection des variables.')
    classes, train_encoded = np.unique(y_train.to_numpy(), return_inverse=True)
    test_encoded = np.searchsorted(classes, y_test.to_numpy())
    native_train = processor.transform_imputed(imputed_train)
    native_test = processor.transform_imputed(imputed_test)
    if ENCODED.intersection(options.algorithms):
        matrix_train, matrix_test = processor.encode(native_train), processor.encode(native_test)
        if not matrix_train.shape[1]:
            raise DataError('L’encodage a supprimé toutes les colonnes constantes. Choisissez le one-hot complet ou ajoutez une variable.')
    models, results = {}, {}
    predictions = pd.DataFrame({('Actual class' if lang() == 'en' else 'Classe réelle'): y_test})
    for key in options.algorithms:
        if key == 'knn':
            model = KNearest(options.k)
        elif key == 'bayes':
            model = NaiveBayes()
        else:
            model = DecisionTree(key, options.depth, options.prune)
        x_train, x_test = (matrix_train, matrix_test) if key in ENCODED else (native_train, native_test)
        model.fit(x_train, train_encoded, len(classes))
        predicted = model.predict_proba(x_test).argmax(axis=1)
        models[key] = model
        results[key] = evaluate(test_encoded, predicted, classes)
        prediction_name = ({'knn': 'KNN', 'bayes': 'Naive Bayes', 'c45': 'C4.5 tree', 'cart': 'CART tree'}
                           if lang() == 'en' else ALGORITHMS)[key]
        predictions[prediction_name] = classes[predicted]
    return Run(processor, options, models, results, classes, tuple(y_train.index), tuple(y_test.index), predictions)
