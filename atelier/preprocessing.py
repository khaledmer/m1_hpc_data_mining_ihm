"""Règles du TP1, ajustées sur les seules observations fournies à fit."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import DataError, class_label, index_columns


@dataclass(frozen=True)
class Recipe:
    target: str
    features: tuple[str, ...]
    missing: str = 'median'
    scaling: str = 'standard'
    encoding: str = 'reference'
    deduplicate: bool = True
    clip: bool = False
    scale_columns: tuple[str, ...] | None = None
    clip_columns: tuple[str, ...] | None = None

    @classmethod
    def default(cls, frame: pd.DataFrame, target: str) -> Recipe:
        skipped = set(index_columns(frame))
        return cls(target, tuple(name for name in frame if name != target and name not in skipped))

    def validate(self, frame: pd.DataFrame) -> None:
        if self.target not in frame or self.target in self.features:
            raise DataError('Choisissez une cible distincte des variables explicatives.')
        if not self.features or not set(self.features).issubset(frame.columns):
            raise DataError('Sélectionnez au moins une variable explicative disponible.')
        if (self.missing not in {'median', 'mean', 'mode', 'drop'} or
                self.scaling not in {'standard', 'minmax', 'none'} or
                self.encoding not in {'reference', 'onehot', 'ordinal', 'native'}):
            raise DataError('Vérifiez les paramètres du prétraitement.')


def clean_rows(frame: pd.DataFrame, recipe: Recipe) -> tuple[pd.DataFrame, pd.Series]:
    recipe.validate(frame)
    data = frame.loc[frame[recipe.target].notna(), [*recipe.features, recipe.target]]
    if recipe.missing == 'drop':
        data = data.dropna()
    if recipe.deduplicate:
        data = data.drop_duplicates()
    if data.empty:
        raise DataError('Aucune observation étiquetée ne subsiste après ce nettoyage.')
    return data.loc[:, list(recipe.features)], data[recipe.target].map(class_label)


def distinct_rows(imputed: pd.DataFrame, labels: pd.Series, reference: pd.DataFrame | None = None):
    """Élimine aussi les doublons que l'imputation vient de créer."""
    labeled = imputed.copy()
    labeled[labels.name] = labels
    all_rows = pd.concat([reference, labeled], ignore_index=True) if reference is not None else labeled
    keep = ~all_rows.duplicated().to_numpy()[-len(labeled):]
    return imputed.loc[keep], labels.loc[keep]


@dataclass
class NumericTransform:
    lower: float
    upper: float
    offset: float
    scale: float

    @classmethod
    def fit(cls, values: pd.Series, clip: bool, scaling: str) -> NumericTransform:
        lower, upper = -np.inf, np.inf
        if clip:
            q1, q3 = values.quantile([.25, .75])
            width = 1.5 * (q3 - q1)
            lower, upper = q1 - width, q3 + width
        bounded = values.clip(lower, upper)
        offset, scale = 0., 1.
        if scaling == 'standard':
            offset, scale = float(bounded.mean()), float(bounded.std(ddof=0)) or 1.
        elif scaling == 'minmax':
            offset, scale = float(bounded.min()), float(bounded.max() - bounded.min()) or 1.
        return cls(lower, upper, offset, scale)


@dataclass
class Processor:
    recipe: Recipe
    fills: dict
    numeric_names: tuple[str, ...]
    numeric: dict[str, NumericTransform]
    levels: dict[str, tuple[str, ...]]

    @classmethod
    def fit(cls, train: pd.DataFrame, labels: pd.Series, recipe: Recipe):
        numeric_names = tuple(train.select_dtypes(include='number').columns)
        fills = {}
        for name in recipe.features:
            observed = train[name].dropna()
            if observed.empty:
                fills[name] = 0. if name in numeric_names else '(manquant)'
            elif name not in numeric_names or recipe.missing == 'mode':
                fills[name] = observed.mode().iloc[0]
            elif recipe.missing == 'mean':
                fills[name] = float(observed.mean())
            else:
                fills[name] = float(observed.median())
        processor = cls(recipe, fills, numeric_names, {}, {})
        imputed = processor.impute(train)
        if recipe.deduplicate:
            imputed, labels = distinct_rows(imputed, labels)
        for name in recipe.features:
            if name in numeric_names:
                clip = recipe.clip and (recipe.clip_columns is None or name in recipe.clip_columns)
                scale = recipe.scale_columns is None or name in recipe.scale_columns
                processor.numeric[name] = NumericTransform.fit(imputed[name], clip, recipe.scaling if scale else 'none')
            else:
                processor.levels[name] = tuple(sorted(imputed[name].unique()))
        return processor, imputed, labels

    def impute(self, frame: pd.DataFrame) -> pd.DataFrame:
        output = {}
        for name in self.recipe.features:
            if name not in frame:
                raise DataError(f'La variable « {name} » manque dans la saisie.')
            series = frame[name]
            if self.recipe.missing == 'drop' and series.isna().any():
                raise DataError(f'Renseignez « {name} » pour utiliser le traitement des lignes complètes.')
            if name in self.numeric_names:
                try:
                    values = pd.to_numeric(series, errors='raise').astype(float)
                except (TypeError, ValueError) as exc:
                    raise DataError(f'Saisissez un nombre pour « {name} ».') from exc
                if np.isinf(values).any():
                    raise DataError(f'Saisissez un nombre fini pour « {name} ».')
                output[name] = values.fillna(self.fills[name])
            else:
                output[name] = series.fillna(self.fills[name]).astype(str)
        return pd.DataFrame(output, index=frame.index)

    def transform_imputed(self, imputed: pd.DataFrame) -> pd.DataFrame:
        result = imputed.copy()
        for name, rule in self.numeric.items():
            result[name] = (result[name].clip(rule.lower, rule.upper) - rule.offset) / rule.scale
        return result

    def encode(self, transformed: pd.DataFrame) -> pd.DataFrame:
        """Matrice de KNN et de CART. C4.5 et Bayes traitent directement les modalités."""
        widths = [1 if self.recipe.encoding == 'ordinal' else len(levels) - int(self.recipe.encoding == 'reference')
                  for levels in self.levels.values()]
        if (len(self.numeric) + sum(widths)) * len(transformed) > 12_000_000:
            raise DataError('La matrice encodée dépasse la mémoire prévue. Excluez les identifiants ou choisissez le codage ordinal.')
        columns, names = [], []
        for name in self.recipe.features:
            if name in self.numeric:
                names.append(name)
                columns.append(transformed[name].to_numpy())
                continue
            levels = self.levels[name]
            codes = pd.Categorical(transformed[name], categories=levels).codes
            if self.recipe.encoding == 'ordinal':
                names.append(name)
                columns.append(codes.astype(float))
            else:
                start = int(self.recipe.encoding == 'reference')
                for index in range(start, len(levels)):
                    names.append(f'{name} = {levels[index]}')
                    columns.append((codes == index).astype(float))
        # Un nom de colonne importé peut coïncider avec celui d'une indicatrice.
        occupied, unique_names = {self.recipe.target}, []
        for name in names:
            candidate, suffix = name, 1
            while candidate in occupied:
                suffix += 1
                candidate = f'{name} ({suffix})'
            occupied.add(candidate)
            unique_names.append(candidate)
        if not columns:
            return pd.DataFrame(index=transformed.index)
        return pd.DataFrame(np.column_stack(columns), index=transformed.index, columns=unique_names)


def preview(frame: pd.DataFrame, recipe: Recipe) -> pd.DataFrame:
    features, labels = clean_rows(frame, recipe)
    processor, imputed, labels = Processor.fit(features, labels, recipe)
    transformed = processor.transform_imputed(imputed)
    result = transformed if recipe.encoding == 'native' else processor.encode(transformed)
    result[recipe.target] = labels
    return result
