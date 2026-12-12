"""Lecture des formats tabulaires et description des données brutes."""
from __future__ import annotations

import csv
import re
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from .i18n import lang


class DataError(ValueError):
    """Erreur de saisie présentable dans l'interface."""


def _decode(content: bytes) -> str:
    if content.startswith((b'\xff\xfe', b'\xfe\xff')):
        return content.decode('utf-16')
    try:
        return content.decode('utf-8-sig')
    except UnicodeDecodeError:
        return content.decode('cp1252')


def _table(headers, rows) -> pd.DataFrame:
    names = ['' if pd.isna(name) else str(name).strip() for name in headers]
    rows = [list(row) for row in rows]
    # Séparateur final sur chaque ligne : colonne sans nom et entièrement vide.
    blank = lambda value: value is None or (isinstance(value, float) and np.isnan(value)) or str(value).strip() == ''
    while names and not names[-1] and all(blank(row[-1]) for row in rows if row):
        names.pop()
        rows = [row[:-1] for row in rows]
    # Index écrit par pandas (to_csv sans index=False) : première colonne sans nom.
    if len(names) > 1 and not names[0] and all(names[1:]):
        names[0] = 'Unnamed: 0'
    if not names or not all(names) or len(set(names)) != len(names):
        raise DataError('Donnez un nom distinct et non vide à chaque colonne.')
    if not rows:
        raise DataError('Le fichier contient des en-têtes mais aucune observation.')
    return pd.DataFrame(rows, columns=names)


def _unwrap(value):
    """Retire des guillemets restés autour d'une valeur, comme "7420"."""
    if isinstance(value, str) and len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
        return value[1:-1].strip()
    return value


def _row_counter(series: pd.Series) -> bool:
    if len(series) < 2 or pd.api.types.is_bool_dtype(series):
        return False
    values = pd.to_numeric(series, errors='coerce')
    if values.isna().any():
        return False
    numbers = values.to_numpy(dtype=float)
    return any(np.array_equal(numbers, np.arange(start, start + len(numbers))) for start in (0, 1))


def index_columns(frame: pd.DataFrame) -> list[str]:
    """Colonnes qui ne sont qu'un numéro de ligne (0, 1, 2… ou 1, 2, 3…), comme l'index
    qu'écrit pandas (« Unnamed: 0 ») avec to_csv sans index=False. Elles n'apportent
    aucune information aux modèles : l'application les signale et les écarte par défaut."""
    if frame.shape[1] < 2:
        return []
    return [name for name in frame.columns if _row_counter(frame[name])]


def _read_csv(content: bytes, separator: str | None) -> tuple[pd.DataFrame, bool]:
    text = _decode(content)
    if not text.strip():
        raise DataError('Le fichier est vide.')
    if separator is None:
        try:
            separator = csv.Sniffer().sniff(text[:16_384], delimiters=',;\t|').delimiter
        except csv.Error:
            first = next((line for line in text.splitlines() if line.strip()), '')
            separator = max((',',';','\t','|'), key=first.count)
    reader = csv.reader(StringIO(text, newline=''), delimiter=separator, strict=True)
    header = next((row for row in reader if row and any(cell.strip() for cell in row)), [])
    rows = []
    for row in reader:
        if not row or (len(row) == 1 and not row[0].strip()):
            continue
        if len(row) != len(header):
            raise DataError(f'Ligne {reader.line_num} du CSV : {len(row)} champs pour {len(header)} colonnes. Vérifiez le séparateur.')
        rows.append(row)
    return _table(header, rows), separator != ','


def _arff_parts(line: str, split: bool = True) -> list[str]:
    """Découpe les champs hors guillemets et ignore le commentaire Weka final."""
    parts, field = [], []
    quote, escaped = '', False
    for char in line:
        if escaped:
            field.append(char)
            escaped = False
        elif quote:
            field.append(char)
            if char == '\\':
                escaped = True
            elif char == quote:
                quote = ''
        elif char in ('"', "'"):
            quote = char
            field.append(char)
        elif char == '%':
            break
        elif split and char == ',':
            parts.append(''.join(field).strip())
            field.clear()
        else:
            field.append(char)
    if quote:
        raise DataError('Chaîne entre guillemets incomplète dans le fichier ARFF.')
    parts.append(''.join(field).strip())
    return parts


def _unquote(token: str) -> str:
    if len(token) >= 2 and token[0] == token[-1] and token[0] in ('"', "'"):
        quote = token[0]
        value = token[1:-1].replace(quote * 2, quote)
        return re.sub(r'\\([\\\'"%])', r'\1', value)
    return token


_ATTRIBUTE = re.compile(r'''@attribute\s+('(?:\\.|''|[^'])*'|"(?:\\.|""|[^"])*"|\S+)\s+(.+)''', re.I)


def _read_arff(content: bytes) -> tuple[pd.DataFrame, set[str]]:
    names, kinds, defaults, rows = [], [], [], []
    categorical: set[str] = set()
    in_data = False
    for line_number, raw in enumerate(_decode(content).splitlines(), 1):
        line = _arff_parts(raw, split=False)[0]
        if not line:
            continue
        if not in_data:
            if line.lower() == '@data':
                in_data = True
                continue
            if re.match(r'@relation\s', line, re.I):
                continue
            match = _ATTRIBUTE.fullmatch(line)
            if not match:
                raise DataError(f'Déclaration ARFF invalide à la ligne {line_number}.')
            name, kind = _unquote(match[1]).strip(), match[2].strip()
            options = None
            if kind.startswith('{') and kind.endswith('}'):
                options = [_unquote(item) for item in _arff_parts(kind[1:-1])]
                if not all(options):
                    raise DataError(f'Modalité vide dans la déclaration de « {name} ».')
            elif not re.fullmatch(r'numeric|real|integer|string|date(?:\s+.+)?', kind, re.I):
                raise DataError(f'Type ARFF non pris en charge pour « {name} » : {kind}.')
            numeric = kind.lower() in {'numeric', 'real', 'integer'}
            if not numeric:
                categorical.add(name)
            names.append(name)
            kinds.append(set(options) if options else None)
            defaults.append(options[0] if options else (0.0 if numeric else None))
            continue
        if line.startswith('{') and line.endswith('}'):
            values = list(defaults)
            last = -1
            for item in _arff_parts(line[1:-1]) if line[1:-1].strip() else []:
                pair = item.split(maxsplit=1)
                if len(pair) != 2 or not pair[0].isdigit() or not last < int(pair[0]) < len(names):
                    raise DataError(f'Indice ARFF creux invalide à la ligne {line_number}.')
                last = int(pair[0])
                values[last] = None if pair[1] == '?' else _unquote(pair[1])
        else:
            values = [None if item == '?' else _unquote(item) for item in _arff_parts(line)]
        if len(values) != len(names):
            raise DataError(f'Nombre de champs incorrect à la ligne ARFF {line_number}.')
        for index, value in enumerate(values):
            if value is None:
                continue
            if kinds[index] is not None and value not in kinds[index]:
                raise DataError(f'Modalité inconnue pour « {names[index]} » à la ligne {line_number}.')
            if names[index] not in categorical:
                try:
                    values[index] = float(value)
                except ValueError as exc:
                    raise DataError(f'Nombre invalide à la ligne {line_number} dans « {names[index]} ».') from exc
        rows.append(values)
    if not in_data:
        raise DataError('La section @data est absente du fichier ARFF.')
    return _table(names, rows), categorical


def _read_excel(content: bytes, suffix: str) -> pd.DataFrame:
    engine = 'openpyxl' if suffix == '.xlsx' else 'xlrd'
    try:
        with pd.ExcelFile(BytesIO(content), engine=engine) as workbook:
            if len(workbook.sheet_names) != 1:
                raise DataError(f'Le classeur contient {len(workbook.sheet_names)} feuilles. Exportez la feuille souhaitée dans un classeur séparé.')
            cells = workbook.parse(0, header=None, dtype=object, keep_default_na=False)
    except DataError:
        raise
    except ImportError as exc:
        raise DataError(f'Le lecteur Excel {engine} est requis. Installez les dépendances de requirements.txt.') from exc
    except Exception as exc:
        raise DataError('Le classeur Excel est illisible. Vérifiez son format et son extension.') from exc
    if cells.empty:
        raise DataError('La feuille du classeur est vide.')
    return _table(cells.iloc[0], cells.iloc[1:].values.tolist())


def load_dataset(filename: str, content: bytes, separator: str | None = None) -> pd.DataFrame:
    suffix = Path(filename).suffix.lower()
    categorical: set[str] = set()
    decimal_comma = False
    try:
        if suffix == '.csv':
            frame, decimal_comma = _read_csv(content, separator)
        elif suffix in {'.xls', '.xlsx'}:
            frame = _read_excel(content, suffix)
            decimal_comma = True
        elif suffix == '.arff':
            frame, categorical = _read_arff(content)
        else:
            raise DataError('Choisissez un fichier CSV, Excel (.xlsx ou .xls) ou ARFF.')
    except (UnicodeError, csv.Error) as exc:
        raise DataError('Le texte est illisible. Vérifiez l’encodage et les guillemets du fichier.') from exc
    for name in frame:
        series = frame[name].map(lambda v: v.strip() if isinstance(v, str) else v)
        if suffix != '.arff':
            series = series.map(_unwrap)
            series = series.mask(series.isin(['', '?', 'NA', 'N/A', 'NaN', 'null']))
        if name not in categorical and not pd.api.types.is_datetime64_any_dtype(series):
            candidate = series.map(lambda v: v.replace(',', '.') if decimal_comma and isinstance(v, str) else v)
            numeric = pd.to_numeric(candidate, errors='coerce')
            if int(numeric.notna().sum()) == int(series.notna().sum()):
                numeric = numeric.astype(float).replace([np.inf, -np.inf], np.nan)
                distinct = set(numeric.dropna().unique())
                if distinct == {0., 1.}:
                    frame[name] = numeric.map(lambda v: class_label(v) if pd.notna(v) else np.nan).astype(object)
                else:
                    frame[name] = numeric
                continue
        frame[name] = series.map(lambda v: str(v) if pd.notna(v) else np.nan).astype(object)
    return frame


def default_target(frame: pd.DataFrame) -> str:
    usual = {'classe', 'class', 'cible', 'target', 'label', 'espèce', 'species'}
    for name in reversed(frame.columns):
        if name.casefold() in usual:
            return name
    canonical = {name.upper(): name for name in frame}
    if {'CHAS', 'MEDV'}.issubset(canonical):
        return canonical['CHAS']
    skipped = set(index_columns(frame))
    columns = [name for name in frame.columns if name not in skipped] or list(frame.columns)
    frame = frame[columns]
    last = frame.columns[-1]
    # Une mesure continue en dernière colonne relève de la régression : on préfère une catégorie.
    if pd.api.types.is_numeric_dtype(frame[last]) and frame[last].nunique() > 20:
        for name in reversed(frame.columns):
            values = frame[name].dropna()
            if not pd.api.types.is_numeric_dtype(frame[name]) and 2 <= values.nunique() <= 20 \
                    and values.value_counts().min() >= 2:
                return name
    return last


def class_label(value) -> str:
    if isinstance(value, (float, np.floating)) and np.isfinite(value) and value.is_integer():
        return str(int(value))
    return str(value)


def describe_variables(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, values in frame.items():
        numeric = pd.api.types.is_numeric_dtype(values)
        observed = values.dropna()
        has_measures = numeric and not observed.empty
        mode = values.mode()
        fr = lang() == 'fr'
        rows.append({
            'Variable' if fr else 'Attribute': name,
            'Type': 'Numérique' if fr and numeric else 'Catégorielle' if fr else 'Numeric' if numeric else 'Categorical',
            'Non nulles' if fr else 'Non-null': int(values.count()),
            'Manquantes' if fr else 'Missing': int(values.isna().sum()),
            'Distinctes' if fr else 'Distinct': values.nunique(),
            'Minimum': observed.min() if has_measures else None,
            'Médiane' if fr else 'Median': observed.median() if has_measures else None,
            'Q1': observed.quantile(.25) if has_measures else None, 'Q3': observed.quantile(.75) if has_measures else None,
            'Moyenne' if fr else 'Mean': observed.mean() if has_measures else None,
            'Maximum': observed.max() if has_measures else None,
            'Écart-type' if fr else 'Std. deviation': observed.std() if has_measures and len(observed) > 1 else None,
            'Mode': class_label(mode[0]) if len(mode) else None,
            'Fréquence du mode' if fr else 'Mode frequency': int((values == mode[0]).sum()) if len(mode) else 0,
        })
    return pd.DataFrame(rows)


def correct_types(frame: pd.DataFrame, quantitative: list[str]) -> pd.DataFrame:
    result = frame.copy()
    for name in frame:
        if name in quantitative:
            text = (frame[name].astype('string').str.strip().str.strip('"\'').str.strip()
                    .str.replace(',', '.', regex=False))
            values = pd.to_numeric(text, errors='coerce').astype(float)
            invalid = frame[name].notna() & (values.isna() | ~np.isfinite(values))
            if invalid.any():
                example = frame.loc[invalid, name].iloc[0]
                raise DataError(f'« {name} » contient une valeur non numérique : {example}. Corrigez cette modalité avant la conversion.')
            result[name] = values
        else:
            result[name] = frame[name].map(lambda v: class_label(v) if pd.notna(v) else np.nan).astype(object)
    return result


def outlier_summary(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    fr = lang() == 'fr'
    for name in columns:
        series = frame[name].dropna()
        q1, q3 = series.quantile([.25, .75])
        width = 1.5 * (q3 - q1)
        lower, upper = q1 - width, q3 + width
        outside = (series < lower) | (series > upper)
        rows.append({
            'Variable' if fr else 'Attribute': name,
            'Min': series.min(), 'Q1': q1, 'Médiane' if fr else 'Median': series.median(),
            'Q3': q3, 'Max': series.max(),
            'Borne basse' if fr else 'Lower bound': lower,
            'Borne haute' if fr else 'Upper bound': upper,
            'Hors bornes' if fr else 'Outside bounds': int(outside.sum())})
    return pd.DataFrame(rows)
