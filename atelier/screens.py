"""Écrans de préparation, de comparaison des modèles et d'inférence."""
from html import escape

import numpy as np
import pandas as pd
import streamlit as st

from .charts import heatmap
from .data import DataError
from .experiment import ALGORITHMS, TrainOptions, train_models
from .exploration import edit_dialog
from .preprocessing import Recipe
from .presentation import fr, go, metrics, panel, show_table, target_picker, title

MISSING = {'median': 'Médiane', 'mean': 'Moyenne', 'mode': 'Mode', 'drop': 'Supprimer les lignes incomplètes'}
SCALING = {'standard': 'Z-score', 'minmax': 'Min–max', 'none': 'Aucune'}
ENCODING = {'reference': 'One-hot · première modalité retirée', 'onehot': 'One-hot · toutes les modalités',
            'ordinal': 'Codes ordinaux', 'native': 'Conserver les modalités dans l’aperçu'}
DESCRIPTIONS = {'knn': 'Vote des K voisins les plus proches selon la distance euclidienne.',
                'bayes': 'Probabilités conditionnelles par classe, avec densités gaussiennes pour les mesures.',
                'c45': 'Rapport de gain, seuils numériques et branches par modalité.',
                'cart': 'Partitions binaires choisies par diminution de l’impureté de Gini.'}


def _choice(label, mapping, value):
    return st.selectbox(label, list(mapping), format_func=mapping.get, index=list(mapping).index(value))


def preprocessing(work):
    title('Prétraitement des données', 'Choisissez les variables et les transformations à appliquer à votre jeu de données.')
    left, right = st.columns([2, 1], vertical_alignment='bottom')
    with left:
        target_picker(work, 'prep_target')
    with right:
        if st.button('Corriger types et modalités', icon=':material/edit:'):
            edit_dialog(work)
    recipe, frame = work.recipe, work.frame
    available = [name for name in frame if name != recipe.target]
    numeric = [name for name in available if pd.api.types.is_numeric_dtype(frame[name])]
    with st.form(f'prepare_{work.version}'):
        panel('Variables explicatives', 'La cible conserve ses libellés. Les lignes dont la cible est absente sont écartées.')
        chosen = st.multiselect('Attributs à conserver', available, default=list(recipe.features))
        left, right = st.columns(2)
        with left:
            missing = _choice('Valeurs numériques manquantes', MISSING, recipe.missing)
            st.caption('Pour une variable catégorielle, l’imputation utilise sa modalité la plus fréquente.')
            encoding = _choice('Encodage des catégories', ENCODING, recipe.encoding)
            st.caption('C4.5 et Bayes gardent les modalités. KNN et CART utilisent le codage choisi, ou le one-hot complet si l’aperçu conserve les libellés.')
            dedup = st.checkbox('Supprimer les doublons', value=recipe.deduplicate,
                                help='Vérification avant et après imputation sur les attributs retenus et la cible.')
        with right:
            scaling = _choice('Normalisation', SCALING, recipe.scaling)
            scales = st.multiselect('Attributs à normaliser', numeric,
                                    default=numeric if recipe.scale_columns is None else list(recipe.scale_columns))
            clip = st.checkbox('Borner les valeurs aberrantes par l’IQR', value=recipe.clip,
                               help='Ramène les valeurs hors bornes à Q1 − 1,5 × IQR ou Q3 + 1,5 × IQR.')
            clips = st.multiselect('Attributs pour le bornage IQR', numeric,
                                   default=numeric if recipe.clip_columns is None else list(recipe.clip_columns))
        apply = st.form_submit_button('Appliquer le prétraitement', type='primary', icon=':material/tune:')
    if apply:
        scale_columns = None if set(scales) == set(numeric) else tuple(scales)
        clip_columns = None if set(clips) == set(numeric) else tuple(clips)
        selected = Recipe(recipe.target, tuple(chosen), missing, scaling, encoding, dedup, clip, scale_columns, clip_columns)
        try:
            work.apply(selected)
            st.success('Prétraitement appliqué.')
        except DataError as exc:
            st.error(str(exc))
    if work.prepared is None:
        st.caption('L’aperçu descriptif est calculé à l’application des choix. Lors de l’entraînement, chaque règle est recalculée sur le lot d’apprentissage.')
        return
    result = work.prepared
    raw = frame[[*work.recipe.features, work.recipe.target]]
    panel('Vérification avant et après', 'L’aperçu descriptif utilise toutes les lignes étiquetées. Les modèles repartent des données avant transformation.')
    def summarize(data):
        return [len(data), data.shape[1], int(data.isna().sum().sum()), int(data.duplicated().sum())]
    show_table(pd.DataFrame({'Indicateur': ['Observations', 'Attributs avec cible', 'Valeurs manquantes', 'Doublons'],
                             'Avant': summarize(raw), 'Après': summarize(result)}))
    with st.expander('Valeurs manquantes par attribut, avant et après'):
        before, after = raw.isna().sum(), result.isna().sum()
        show_table(pd.concat([before.rename('Avant'), after.rename('Après')], axis=1).rename_axis('Attribut').reset_index())
        st.caption('Une case vide signale un attribut ajouté ou retiré par l’encodage.')
    show_table(result, index=True, height=300)
    left, right = st.columns(2)
    with left:
        st.download_button('Télécharger le CSV préparé', result.to_csv(index=False).encode('utf-8-sig'),
                           file_name='donnees_preparees.csv', mime='text/csv', icon=':material/download:')
    with right:
        st.button('Passer à la classification', icon=':material/arrow_forward:', on_click=go, args=('Classification',))


def classification(work):
    title('Classification', 'Entraînez les algorithmes sur un lot commun pour comparer leurs prédictions.')
    target_picker(work, 'class_target')
    recipe = work.recipe
    st.caption(f'{work.filename} · {len(recipe.features)} variable(s) explicative(s) · Imputation : {MISSING[recipe.missing]} · Normalisation : {SCALING[recipe.scaling]}')
    options = work.run.options if work.run is not None else TrainOptions()
    with st.form(f'train_{work.version}'):
        panel('Algorithmes à entraîner')
        chosen = []
        for pair in [('knn', 'bayes'), ('c45', 'cart')]:
            for column, key in zip(st.columns(2), pair):
                with column.container(border=True):
                    if st.checkbox(ALGORITHMS[key], value=key in options.algorithms):
                        chosen.append(key)
                    st.caption(DESCRIPTIONS[key])
        panel('Protocole expérimental', 'La séparation stratifiée conserve au moins une observation de chaque classe dans chaque lot.')
        left, right = st.columns(2)
        with left:
            percent = st.slider('Part du jeu de test (%)', 10, 50, options.test_percent, step=1)
            k = st.number_input('Nombre de voisins K', 1, 10000, options.k, step=1)
        with right:
            seed = st.number_input('Graine aléatoire', 0, 2**32 - 1, options.seed, step=1)
            depth = st.number_input('Profondeur maximale des arbres', 1, 24, options.depth, step=1)
        prune = st.checkbox('Élagage pessimiste de C4.5', value=options.prune)
        submit = st.form_submit_button('Entraîner les modèles', type='primary', icon=':material/play_arrow:')
    if submit:
        try:
            with st.spinner('Entraînement et évaluation sur le jeu de test…'):
                run = train_models(work.frame, recipe, TrainOptions(tuple(chosen), percent, seed, k, depth, prune))
        except DataError as exc:
            st.error(str(exc))
        else:
            work.run = run
            st.session_state.pop('last_prediction', None)
            go('Évaluation')
            st.rerun()
    if work.run is not None:
        st.button('Consulter les résultats', icon=':material/bar_chart:', on_click=go, args=('Évaluation',))


def _needs_model():
    st.info('Entraînez un modèle pour utiliser cet écran.')
    st.button('Ouvrir la classification', type='primary', icon=':material/account_tree:', on_click=go, args=('Classification',))


def evaluation(work):
    title('Évaluation des modèles', 'Comparez les résultats sur le jeu de test et examinez les erreurs classe par classe.')
    run = work.run
    if run is None:
        _needs_model()
        return
    st.caption(f'{work.filename} · Cible : {work.recipe.target} · {len(run.train_indices)} observations d’apprentissage · {len(run.test_indices)} de test · Graine {run.options.seed}')
    with st.container(border=True):
        panel('Comparaison sur le jeu de test', 'Les scores sont exprimés en pourcentage. Les moyennes macro donnent le même poids à chaque classe.')
        comparison = []
        for key, result in run.results.items():
            scores = {('Exactitude (%)' if name == 'Exactitude' else f'{name} macro (%)'): round(100 * value, 2)
                      for name, value in result.summary.items()}
            comparison.append({'Modèle': ALGORITHMS[key], **scores})
        show_table(pd.DataFrame(comparison))
    selected = st.selectbox('Modèle à examiner', list(run.models), format_func=ALGORITHMS.get)
    result = run.results[selected]
    correct = int(np.trace(result.matrix))
    metrics([('Bonnes prédictions', fr(correct), '✓'), ('Erreurs', fr(result.matrix.sum() - correct), '×'),
             ('Exactitude', f'{fr(100 * result.summary["Exactitude"], 1)} %', '◎'),
             ('F1 macro', f'{fr(100 * result.summary["F1"], 1)} %', '∴')])
    panel('Matrice de confusion', 'Chaque ligne correspond à la classe réelle et chaque colonne à la classe prédite.')
    matrix = pd.DataFrame(result.matrix, index=run.classes, columns=run.classes)
    if len(run.classes) <= 25:
        heatmap(matrix, 'Classe prédite', 'Classe réelle')
    else:
        show_table(matrix, index=True)
    panel('Métriques par classe')
    detail = result.by_class.copy()
    score_cols = ['Précision', 'Rappel', 'F1', 'Spécificité']
    for name in score_cols:
        detail[f'{name} (%)'] = (100 * detail.pop(name)).round(2)
    show_table(detail)
    with st.expander('Moyennes pondérées et prédictions du test'):
        show_table(pd.DataFrame([{f'{name} pondéré (%)': round(100 * value, 2) for name, value in result.weighted.items()}]))
        show_table(run.predictions, index=True)
        st.caption('Une moyenne pondérée attribue à chaque classe un poids proportionnel à son effectif réel dans le test. Une division par zéro contribue un score de 0.')
    st.button('Saisir une observation', type='primary', icon=':material/arrow_forward:', on_click=go, args=('Prédiction',))


def prediction(work):
    title('Prédire une classe', 'Saisissez les valeurs d’une observation dans les unités du fichier importé.')
    run = work.run
    if run is None:
        _needs_model()
        return
    model = st.selectbox('Modèle entraîné', list(run.models), format_func=ALGORITHMS.get)
    example = st.toggle('Préremplir avec la première observation du test', key=f'example_{work.version}')
    first = work.frame.loc[run.test_indices[0]]
    values = {}
    with st.form(f'predict_{work.version}_{model}_{example}'):
        panel('Nouvelle observation', f'Cible à prédire · {work.recipe.target}')
        columns = st.columns(2)
        for index, name in enumerate(work.recipe.features):
            with columns[index % 2]:
                original = first[name] if example and pd.notna(first[name]) else None
                field_key = f'input_{work.version}_{model}_{example}_{index}'
                if name in run.processor.numeric:
                    values[name] = st.number_input(name, value=float(original) if original is not None else None,
                                                   format='%.6f', placeholder='Saisir un nombre', key=field_key)
                else:
                    levels = list(run.processor.levels[name])
                    if original is not None and original not in levels:
                        levels.append(original)
                    values[name] = st.selectbox(name, levels, index=levels.index(original) if original is not None else None,
                                                accept_new_options=True, placeholder='Choisir ou saisir une modalité', key=field_key)
        if work.recipe.missing != 'drop':
            st.caption('Une case vide utilise la valeur d’imputation apprise. Renseignez au moins un attribut pour prédire.')
        submit = st.form_submit_button('Prédire la classe', type='primary', icon=':material/my_location:')
    if submit:
        st.session_state.pop('last_prediction', None)
        try:
            if all(value is None for value in values.values()):
                raise DataError('Renseignez au moins un attribut de la nouvelle observation.')
            label, scores = run.predict(model, values)
            st.session_state.last_prediction = (id(run), model, example, label, scores)
        except DataError as exc:
            st.error(str(exc))
    previous = st.session_state.get('last_prediction')
    if previous and previous[:3] == (id(run), model, example):
        _, _, _, label, scores = previous
        st.html(f'<div class="result-class"><small>Classe prédite · {escape(ALGORITHMS[model])}</small><strong>{escape(str(label))}</strong></div>')
        show_table(pd.DataFrame({'Classe': scores.index, 'Score du modèle (%)': (100 * scores.values).round(2)}))
        if model == 'knn':
            st.caption('Les scores correspondent aux proportions de votes parmi les K voisins.')
        elif model in {'cart', 'c45'}:
            st.caption('Les scores correspondent aux fréquences des classes dans le nœud atteint.')
        else:
            st.caption('Les scores sont les probabilités a posteriori estimées par Naïve Bayes.')
