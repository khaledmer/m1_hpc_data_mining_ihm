"""Quatre classifieurs supervisés. Les classes sont indexées de 0 à C − 1."""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np
import pandas as pd

from .data import DataError


class KNearest:
    def __init__(self, k: int):
        self.k = k

    def fit(self, frame, labels, n_classes):
        if not 1 <= self.k <= len(frame):
            raise DataError(f'K doit être compris entre 1 et {len(frame)}, le nombre de lignes d’apprentissage.')
        self.x = frame.to_numpy(dtype=float)
        self.y, self.n_classes = labels.copy(), n_classes

    def predict_proba(self, frame):
        votes = []
        for row in frame.to_numpy(dtype=float):
            distances = np.sum(np.square(self.x - row), axis=1)
            nearest = np.argsort(distances, kind='stable')[:self.k]
            vote = np.bincount(self.y[nearest], minlength=self.n_classes) / self.k
            tied = np.flatnonzero(vote == vote.max())
            if len(tied) > 1:
                # Égalité de votes : la classe du voisin le plus proche parmi les ex aequo l'emporte.
                closest = next(label for label in self.y[nearest] if label in tied)
                vote[closest] += 1e-9
                vote /= vote.sum()
            votes.append(vote)
        return np.array(votes)


class NaiveBayes:
    """Densités gaussiennes pour les mesures, fréquences lissées pour les modalités."""
    def fit(self, frame, labels, n_classes):
        counts = np.bincount(labels, minlength=n_classes)
        self.log_prior = np.log(counts / len(labels))
        self.gaussians, self.categories = {}, {}
        for name, series in frame.items():
            if pd.api.types.is_numeric_dtype(series):
                groups = [series.to_numpy()[labels == index] for index in range(n_classes)]
                floor = max(float(series.var(ddof=0)) * 1e-9, 1e-12)
                self.gaussians[name] = (np.array([g.mean() for g in groups]),
                                        np.array([g.var() + floor for g in groups]))
            else:
                table = {}
                for value, label in zip(series, labels):
                    if value not in table:
                        table[value] = np.zeros(n_classes)
                    table[value][label] += 1
                denominator = counts + len(table) + 1  # inclut une modalité inconnue
                self.categories[name] = ({v: np.log((freq + 1) / denominator) for v, freq in table.items()},
                                         np.log(1 / denominator))

    def predict_proba(self, frame):
        scores = np.tile(self.log_prior, (len(frame), 1))
        for name, (means, variances) in self.gaussians.items():
            difference = frame[name].to_numpy(dtype=float)[:, None] - means
            scores -= .5 * (np.log(2 * np.pi * variances) + difference ** 2 / variances)
        for name, (table, unknown) in self.categories.items():
            scores += np.stack([table.get(value, unknown) for value in frame[name]])
        probabilities = np.exp(scores - scores.max(axis=1, keepdims=True))
        return probabilities / probabilities.sum(axis=1, keepdims=True)


def entropy(counts: np.ndarray) -> float:
    nonzero = counts[counts > 0]
    probabilities = nonzero / nonzero.sum()
    return float(-np.sum(probabilities * np.log2(probabilities)))


@dataclass
class Split:
    column: int
    gain: float
    ratio: float
    threshold: float | None = None


@dataclass
class Node:
    counts: np.ndarray
    split: Split | None = None
    children: dict = field(default_factory=dict)


def _numeric_split(values, labels, counts, column, c45):
    order = np.argsort(values, kind='stable')
    sorted_values, sorted_y = values[order], labels[order]
    positions = np.flatnonzero(sorted_values[:-1] != sorted_values[1:]) + 1
    if not len(positions):
        return None
    n = len(values)
    left_n, right_n = positions, n - positions
    left_impurity = np.zeros(len(positions)) if c45 else np.ones(len(positions))
    right_impurity = left_impurity.copy()
    for label in np.flatnonzero(counts):
        left = np.cumsum(sorted_y == label)[positions - 1]
        p, q = left / left_n, (counts[label] - left) / right_n
        if c45:
            left_impurity -= p * np.log2(np.where(p > 0, p, 1))
            right_impurity -= q * np.log2(np.where(q > 0, q, 1))
        else:
            left_impurity -= p ** 2
            right_impurity -= q ** 2
    parent = entropy(counts) if c45 else 1 - np.sum((counts / n) ** 2)
    gains = parent - (left_n * left_impurity + right_n * right_impurity) / n
    best = int(np.argmax(gains))
    pos = positions[best]
    gain = float(gains[best])
    # Le milieu garde de la précision pour des grandeurs de signes opposés.
    a, b = float(sorted_values[pos - 1]), float(sorted_values[pos])
    threshold = a / 2 + b / 2
    if not a <= threshold < b:
        threshold = a
    split_info = entropy(np.array([pos, n - pos]))
    return Split(column, gain, gain / split_info, threshold)


def _nominal_split(values, labels, counts, column):
    levels, groups, sizes = np.unique(values, return_inverse=True, return_counts=True)
    if len(levels) == 1:
        return None
    # H(Y | A) = H(A,Y) − H(A), calculée à partir des seuls couples observés.
    pairs = groups.astype(np.int64) * len(counts) + labels
    joint = np.unique(pairs, return_counts=True)[1]
    split_info = entropy(sizes)
    gain = entropy(counts) - (entropy(joint) - split_info)
    return Split(column, gain, gain / split_info)


def _estimated_errors(counts):
    """Estimation pessimiste de C4.5, facteur de confiance de Quinlan de 25 %."""
    total = int(counts.sum())
    errors = total - int(counts.max())
    confidence = .25
    if errors == 0:
        return total * (1 - confidence ** (1 / total))
    if errors + .5 >= total:
        return float(total)
    z = NormalDist().inv_cdf(1 - confidence)
    f = (errors + .5) / total
    upper = (f + z*z / (2*total) + z * np.sqrt(f*(1-f)/total + z*z/(4*total**2))) / (1 + z*z/total)
    return float(total * upper)


class DecisionTree:
    def __init__(self, method: str, max_depth: int, prune: bool = True):
        self.c45 = method == 'c45'
        self.max_depth = max_depth
        self.prune = self.c45 and prune

    def fit(self, frame, labels, n_classes):
        self.names = tuple(frame.columns)
        numeric = frame.dtypes.map(pd.api.types.is_numeric_dtype).to_numpy()
        columns = [series.to_numpy() for _, series in frame.items()]

        def grow(indices, depth):
            local_y = labels[indices]
            counts = np.bincount(local_y, minlength=n_classes)
            node = Node(counts)
            leaf_errors = _estimated_errors(counts) if self.prune else 0.
            if np.count_nonzero(counts) == 1 or depth >= self.max_depth:
                return node, leaf_errors
            candidates = []
            for column, values in enumerate(columns):
                subset = values[indices]
                if numeric[column]:
                    split = _numeric_split(subset, local_y, counts, column, self.c45)
                else:
                    split = _nominal_split(subset, local_y, counts, column)
                if split is not None:
                    candidates.append(split)
            if not candidates:
                return node, leaf_errors
            if self.c45:
                mean_gain = np.mean([s.gain for s in candidates])
                admissible = [s for s in candidates if s.gain >= mean_gain - 1e-12]
                best = max(admissible, key=lambda s: s.ratio)
            else:
                best = max(candidates, key=lambda s: s.gain)
            if best.gain <= 1e-12:
                return node, leaf_errors
            values = columns[best.column][indices]
            branches = values if best.threshold is None else (values > best.threshold)
            subtree_errors = 0.
            node.split = best
            order = np.argsort(branches, kind='stable')
            sorted_branches = branches[order]
            boundaries = np.flatnonzero(sorted_branches[:-1] != sorted_branches[1:]) + 1
            for members in np.split(order, boundaries):
                child, errors = grow(indices[members], depth + 1)
                node.children[branches[members[0]]] = child
                subtree_errors += errors
            if self.prune and leaf_errors <= subtree_errors + .1:
                return Node(counts), leaf_errors
            return node, subtree_errors

        self.root, _ = grow(np.arange(len(frame)), 0)

    def predict_proba(self, frame):
        result = []
        for row in frame.itertuples(index=False, name=None):
            node = self.root
            while node.split is not None:
                split = node.split
                value = row[split.column]
                branch = value if split.threshold is None else value > split.threshold
                if branch not in node.children:
                    break
                node = node.children[branch]
            result.append(node.counts / node.counts.sum())
        return np.array(result)


def tree_lines(tree: DecisionTree, classes, describe_threshold=None, max_lines: int = 400) -> list[str]:
    """Représentation textuelle indentée d'un arbre ajusté.

    describe_threshold(name, threshold, above) renvoie le texte d'une condition numérique.
    """
    lines: list[str] = []

    def label(node):
        index = int(np.argmax(node.counts))
        return f'{classes[index]} ({int(node.counts.sum())} obs., {100 * node.counts[index] / node.counts.sum():.0f} %)'

    def condition(split, branch):
        name = tree.names[split.column]
        if split.threshold is None:
            return f'{name} = {branch}'
        if describe_threshold is not None:
            return describe_threshold(name, split.threshold, bool(branch))
        return f'{name} {">" if branch else "≤"} {split.threshold:.4g}'

    def walk(node, depth):
        if len(lines) >= max_lines:
            return
        if node.split is None:
            return
        branches = sorted(node.children, key=lambda b: (not isinstance(b, (bool, np.bool_)), str(b)))
        for branch in branches:
            child = node.children[branch]
            prefix = '│   ' * depth + '├── '
            if child.split is None:
                lines.append(f'{prefix}{condition(node.split, branch)} → {label(child)}')
            else:
                lines.append(f'{prefix}{condition(node.split, branch)}')
                walk(child, depth + 1)

    if tree.root.split is None:
        return [f'Feuille unique → {label(tree.root)}']
    walk(tree.root, 0)
    if len(lines) >= max_lines:
        lines.append('…')
    return lines


def tree_size(tree: DecisionTree) -> tuple[int, int]:
    """Nombre de nœuds et de feuilles."""
    def count(node):
        if node.split is None:
            return 1, 1
        nodes, leaves = 1, 0
        for child in node.children.values():
            n, l = count(child)
            nodes, leaves = nodes + n, leaves + l
        return nodes, leaves
    return count(tree.root)


def tree_dot(tree: DecisionTree, classes, describe_threshold=None, labels=None, max_nodes: int = 255) -> str | None:
    """Arbre au format Graphviz DOT : une boîte par nœud (règle, impureté, effectifs, classe).

    labels traduit les mots affichés ('samples', 'value', 'class', 'yes', 'no').
    Renvoie None si l'arbre dépasse max_nodes nœuds.
    """
    words = {'samples': 'samples', 'value': 'value', 'class': 'class', 'yes': 'oui', 'no': 'non', **(labels or {})}
    impurity_name = 'entropy' if tree.c45 else 'gini'
    if tree_size(tree)[0] > max_nodes:
        return None

    def quote(text):
        return str(text).replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n')

    def impurity(counts):
        value = entropy(counts) if tree.c45 else 1 - float(np.sum((counts / counts.sum()) ** 2))
        return abs(value)  # évite l'affichage « -0.000 » sur une feuille pure

    def condition(split):
        name = tree.names[split.column]
        if split.threshold is None:
            return f'{name} ?'
        if describe_threshold is not None:
            return describe_threshold(name, split.threshold, False)
        return f'{name} ≤ {split.threshold:.4g}'

    lines = ['digraph Tree {',
             'graph [ranksep=0.35, nodesep=0.12, bgcolor="transparent"];',
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, color="#9fb3b0", fillcolor="white"];',
             'edge [fontname="Helvetica", fontsize=9, color="#7c8f8c", fontcolor="#4b6269"];']
    counter = [0]

    def walk(node):
        identifier = counter[0]
        counter[0] += 1
        counts = node.counts
        details = [f'{impurity_name} = {impurity(counts):.3f}', f'{words["samples"]} = {int(counts.sum())}',
                   f'{words["value"]} = [{", ".join(str(int(c)) for c in counts)}]',
                   f'{words["class"]} = {classes[int(np.argmax(counts))]}']
        if node.split is None:
            lines.append(f'{identifier} [label="{quote(chr(10).join(details))}", fillcolor="#d9f99d", color="#84cc16"];')
            return identifier
        lines.append(f'{identifier} [label="{quote(chr(10).join([condition(node.split), *details]))}"];')
        branches = sorted(node.children, key=lambda b: (not isinstance(b, (bool, np.bool_)), str(b)))
        for branch in branches:
            child = walk(node.children[branch])
            if node.split.threshold is None:
                text = str(branch)
            else:
                text = words['no'] if branch else words['yes']
            lines.append(f'{identifier} -> {child} [label="{quote(text)}"];')
        return identifier

    walk(tree.root)
    lines.append('}')
    return '\n'.join(lines)
