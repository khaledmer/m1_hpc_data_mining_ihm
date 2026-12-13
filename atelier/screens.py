"""Écrans de préparation, de comparaison des modèles et d'inférence."""
from html import escape

import numpy as np
import pandas as pd
import streamlit as st

from .charts import comparison_bars, confusion_table, roc_chart
from .data import DataError, index_columns
from .experiment import ALGORITHMS, TrainOptions, cross_validate, train_models
from .models import tree_dot, tree_lines, tree_size
from .exploration import edit_dialog
from .preprocessing import Recipe
from .presentation import fr, go, metrics, panel, show_table, target_picker, title
from .i18n import lang, t

MISSING = {'median': 'Médiane', 'mean': 'Moyenne', 'mode': 'Mode', 'drop': 'Supprimer les lignes incomplètes'}
SCALING = {'standard': 'Z-score', 'minmax': 'Min–max', 'none': 'Aucune'}
ENCODING = {'reference': 'One-hot · première modalité retirée', 'onehot': 'One-hot · toutes les modalités',
            'ordinal': 'Codes ordinaux', 'native': 'Conserver les modalités dans l’aperçu'}
DESCRIPTIONS = {'knn': 'Vote des K voisins les plus proches selon la distance euclidienne.',
                'bayes': 'Probabilités conditionnelles par classe, avec densités gaussiennes pour les mesures.',
                'c45': 'Rapport de gain, seuils numériques et branches par modalité.',
                'cart': 'Partitions binaires choisies par diminution de l’impureté de Gini.'}

DESCRIPTIONS_EN = {'knn': 'Vote from the K nearest neighbours using Euclidean distance.',
                   'bayes': 'Conditional probabilities by class, with Gaussian densities for measurements.',
                   'c45': 'Gain ratio, numeric thresholds, and modality branches.',
                   'cart': 'Binary partitions chosen by reducing Gini impurity.'}


def missing_map():
    if lang() == 'en':
        return {'median': 'Median', 'mean': 'Mean', 'mode': 'Mode', 'drop': 'Remove incomplete rows'}
    return MISSING


def scaling_map():
    if lang() == 'en':
        return {'standard': 'Z-score', 'minmax': 'Min–max', 'none': 'None'}
    return SCALING


def encoding_map():
    if lang() == 'en':
        return {'reference': 'One-hot · first modality removed', 'onehot': 'One-hot · all modalities',
                'ordinal': 'Ordinal codes', 'native': 'Keep modalities in preview'}
    return ENCODING


def algorithm_map():
    if lang() == 'en':
        return {'knn': 'KNN', 'bayes': 'Naive Bayes', 'c45': 'C4.5 tree', 'cart': 'CART tree'}
    return ALGORITHMS


def _choice(label, mapping, value):
    labels = list(mapping.values())
    selected = st.selectbox(label, labels, index=labels.index(mapping[value]))
    return next(key for key, label in mapping.items() if label == selected)


def preprocessing(work):
    title(t('preprocess_title'), t('preprocess_subtitle'))
    left, right = st.columns([2, 1], vertical_alignment='bottom')
    with left:
        target_picker(work, 'prep_target')
    with right:
        if st.button(t('edit_types_modalities'), icon=':material/edit:'):
            edit_dialog(work)
    recipe, frame = work.recipe, work.frame
    available = [name for name in frame if name != recipe.target]
    numeric = [name for name in available if pd.api.types.is_numeric_dtype(frame[name])]
    counters = [name for name in index_columns(frame) if name != recipe.target]
    if counters:
        names = ', '.join(f'« {name} »' for name in counters)
        st.info(f'Colonne d’index détectée : {names} ne contient que des numéros de ligne (0, 1, 2…). '
                'Elle est retirée des attributs par défaut ; vous pouvez la rajouter ci-dessous.' if lang() == 'fr'
                else f'Index column detected: {names} only holds row numbers (0, 1, 2…). '
                'It is left out of the attributes by default; you can add it back below.',
                icon=':material/format_list_numbered:')
    with st.form(f'prepare_{work.version}'):
        panel('Variables explicatives' if lang() == 'fr' else 'Explanatory variables',
              'La cible conserve ses libellés. Les lignes dont la cible est absente sont écartées.' if lang() == 'fr'
              else 'The target keeps its labels. Rows with no target are removed.')
        chosen = st.multiselect('Attributs à conserver' if lang() == 'fr' else 'Attributes to keep',
                                available, default=list(recipe.features))
        left, right = st.columns(2)
        with left:
            missing = _choice('Valeurs numériques manquantes' if lang() == 'fr' else 'Missing numeric values',
                              missing_map(), recipe.missing)
            st.caption('Pour une variable catégorielle, l’imputation utilise sa modalité la plus fréquente.' if lang() == 'fr'
                       else 'For a categorical variable, imputation uses the most frequent modality.')
            encoding = _choice('Encodage des catégories' if lang() == 'fr' else 'Categorical encoding',
                               encoding_map(), recipe.encoding)
            st.caption('C4.5 et Bayes gardent les modalités. KNN et CART utilisent le codage choisi, ou le one-hot complet si l’aperçu conserve les libellés.' if lang() == 'fr'
                       else 'C4.5 and Bayes keep modalities. KNN and CART use the selected encoding, or full one-hot if the preview keeps labels.')
            dedup = st.checkbox('Supprimer les doublons' if lang() == 'fr' else 'Remove duplicates',
                                value=recipe.deduplicate)
        with right:
            scaling = _choice('Normalisation' if lang() == 'fr' else 'Scaling', scaling_map(), recipe.scaling)
            scales = st.multiselect('Attributs à normaliser' if lang() == 'fr' else 'Attributes to scale', numeric,
                                    default=numeric if recipe.scale_columns is None else list(recipe.scale_columns))
            clip = st.checkbox('Borner les valeurs aberrantes par l’IQR' if lang() == 'fr' else 'Cap outliers using IQR',
                               value=recipe.clip)
            clips = st.multiselect('Attributs pour le bornage IQR' if lang() == 'fr' else 'Attributes for IQR capping', numeric,
                                   default=numeric if recipe.clip_columns is None else list(recipe.clip_columns))
        apply = st.form_submit_button(t('apply_preprocessing'), type='primary', icon=':material/tune:')
    if apply:
        scale_columns = None if set(scales) == set(numeric) else tuple(scales)
        clip_columns = None if set(clips) == set(numeric) else tuple(clips)
        selected = Recipe(recipe.target, tuple(chosen), missing, scaling, encoding, dedup, clip, scale_columns, clip_columns)
        try:
            work.apply(selected)
            st.success('Prétraitement appliqué.' if lang() == 'fr' else 'Preprocessing applied.')
        except DataError as exc:
            st.error(str(exc))
    if work.prepared is None:
        st.caption(t('preview_caption'))
        return
    result = work.prepared
    raw = frame[[*work.recipe.features, work.recipe.target]]
    panel(t('before_after'), t('before_after_subtitle'))
    def summarize(data):
        return [len(data), data.shape[1], int(data.isna().sum().sum()), int(data.duplicated().sum())]
    show_table(pd.DataFrame({
        t('indicator'): [t('observations'), 'Attributs avec cible' if lang() == 'fr' else 'Attributes with target',
                         t('missing_values'), 'Doublons' if lang() == 'fr' else 'Duplicates'],
        t('before'): summarize(raw), t('after'): summarize(result)}))
    with st.expander(t('before_after_missing')):
        before, after = raw.isna().sum(), result.isna().sum()
        show_table(pd.concat([before.rename(t('before')), after.rename(t('after'))], axis=1).rename_axis(t('attribute')).reset_index())
        st.caption(t('encoded_note'))
    show_table(result, index=True, height=300)
    left, right = st.columns(2)
    with left:
        st.download_button(t('download_prepared'), result.to_csv(index=False).encode('utf-8-sig'),
                           file_name='donnees_preparees.csv', mime='text/csv', icon=':material/download:')
    with right:
        st.button(t('next_classification'), icon=':material/arrow_forward:', on_click=go, args=('Classification',))


def classification(work):
    title(t('classification_title'), t('classification_subtitle'))
    target_picker(work, 'class_target')
    recipe = work.recipe
    imputation_label = missing_map()[recipe.missing]
    scaling_label = scaling_map()[recipe.scaling]
    st.caption(f'{work.filename} · {len(recipe.features)} ' + ('variable(s) explicative(s)' if lang() == 'fr' else 'explanatory variable(s)') +
               (' · Imputation : ' if lang() == 'fr' else ' · Imputation: ') + imputation_label +
               (' · Normalisation : ' if lang() == 'fr' else ' · Scaling: ') + scaling_label)
    options = work.run.options if work.run is not None else TrainOptions()
    with st.form(f'train_{work.version}'):
        panel(t('algorithms'))
        chosen = []
        for pair in [('knn', 'bayes'), ('c45', 'cart')]:
            for column, key in zip(st.columns(2), pair):
                with column.container(border=True):
                    if st.checkbox(algorithm_map()[key], value=key in options.algorithms):
                        chosen.append(key)
                    st.caption(DESCRIPTIONS_EN[key] if lang() == 'en' else DESCRIPTIONS[key])
        panel(t('experimental_protocol'), t('protocol_caption'))
        left, right = st.columns(2)
        with left:
            percent = st.slider('Part du jeu de test (%)' if lang() == 'fr' else 'Test-set proportion (%)',
                                10, 50, options.test_percent, step=1)
            k = st.number_input('Nombre de voisins K' if lang() == 'fr' else 'Number of neighbours K',
                                1, 10000, options.k, step=1)
        with right:
            seed = st.number_input('Graine aléatoire' if lang() == 'fr' else 'Random seed',
                                   0, 2**32 - 1, options.seed, step=1)
            depth = st.number_input('Profondeur maximale des arbres' if lang() == 'fr' else 'Maximum tree depth',
                                    1, 24, options.depth, step=1)
        prune = st.checkbox('Élagage pessimiste de C4.5' if lang() == 'fr' else 'C4.5 pessimistic pruning',
                            value=options.prune)
        submit = st.form_submit_button(t('train_models'), type='primary', icon=':material/play_arrow:')
    if submit:
        try:
            with st.spinner('Entraînement et évaluation sur le jeu de test…' if lang() == 'fr'
                            else 'Training and evaluating on the test set…'):
                run = train_models(work.frame, recipe, TrainOptions(tuple(chosen), percent, seed, k, depth, prune))
        except DataError as exc:
            st.error(str(exc))
        else:
            work.run = run
            st.session_state.pop('last_prediction', None)
            go('Évaluation')
            st.rerun()
    if work.run is not None:
        st.button(t('view_results'), icon=':material/bar_chart:', on_click=go, args=('Évaluation',))


def _needs_model():
    st.info(t('no_model'))
    st.button(t('open_classification'), type='primary', icon=':material/account_tree:', on_click=go, args=('Classification',))


def evaluation(work):
    title(t('evaluation_title'), t('evaluation_subtitle'))
    run = work.run
    if run is None:
        _needs_model()
        return
    st.caption(f'{work.filename} · {t("target")} : {work.recipe.target} · {len(run.train_indices)} ' +
               ('observations d’apprentissage' if lang() == 'fr' else 'training observations') + ' · ' +
               f'{len(run.test_indices)} ' + ('observations de test' if lang() == 'fr' else 'test observations') +
               (' · Graine ' if lang() == 'fr' else ' · Seed ') + str(run.options.seed))
    with st.container(border=True):
        panel(t('test_comparison'), t('test_comparison_caption'))
        comparison = []
        for key, result in run.results.items():
            names = {
                'Exactitude': 'Accuracy (%)' if lang() == 'en' else 'Exactitude (%)',
                "Taux d'erreur": 'Error rate (%)' if lang() == 'en' else "Taux d'erreur (%)",
                'AUC': 'AUC macro (%)',
                'Précision': 'Precision macro (%)' if lang() == 'en' else 'Précision macro (%)',
                'Rappel': 'Recall macro (%)' if lang() == 'en' else 'Rappel macro (%)',
                'F1': 'F1 macro (%)',
                'Spécificité': 'Specificity macro (%)' if lang() == 'en' else 'Spécificité macro (%)',
            }
            scores = {names[name]: round(100 * value, 2) for name, value in result.summary.items() if name in names}
            comparison.append({('Modèle' if lang() == 'fr' else 'Model'): algorithm_map()[key], **scores})
        show_table(pd.DataFrame(comparison))
        _comparison_charts(run)
    selected = st.selectbox(t('model_to_inspect'), list(run.models), format_func=algorithm_map().get)
    result = run.results[selected]
    correct = int(np.trace(result.matrix))
    metrics([('Bonnes prédictions' if lang() == 'fr' else 'Correct predictions', fr(correct), '✓'),
             ('Erreurs' if lang() == 'fr' else 'Errors', fr(result.matrix.sum() - correct), '×'),
             ('Exactitude' if lang() == 'fr' else 'Accuracy', f'{fr(100 * result.summary["Exactitude"], 1)} %', '◎'),
             ('F1 macro', f'{fr(100 * result.summary["F1"], 1)} %', '∴')])
    panel(t('confusion_matrix'), t('confusion_caption'))
    matrix = pd.DataFrame(result.matrix, index=run.classes, columns=run.classes)
    if len(run.classes) <= 25:
        confusion_table(matrix, t('predicted_axis'), t('actual_axis'))
    else:
        show_table(matrix, index=True)
    _roc_panel(run, selected, result)
    panel(t('metrics_by_class'))
    detail = result.by_class.copy()
    score_cols = [name for name in ['Précision', 'Rappel', 'F1', 'Spécificité', 'AUC'] if name in detail]
    for name in score_cols:
        detail[f'{name} (%)'] = (100 * detail.pop(name)).round(2)
    if lang() == 'en':
        detail = detail.rename(columns={'Classe': 'Class', 'Effectif': 'Count', 'Précision (%)': 'Precision (%)',
                                        'Rappel (%)': 'Recall (%)', 'Spécificité (%)': 'Specificity (%)'})
    show_table(detail)
    with st.expander(t('weighted_expander')):
        weighted_names = {'Précision': 'Precision weighted (%)', 'Rappel': 'Recall weighted (%)',
                          'F1': 'F1 weighted (%)', 'Spécificité': 'Specificity weighted (%)', 'AUC': 'AUC weighted (%)'}
        show_table(pd.DataFrame([{
            weighted_names[name] if lang() == 'en' else f'{name} pondéré (%)': round(100 * value, 2)
            for name, value in result.weighted.items()}]))
        shown = run.predictions
        if lang() == 'en':
            shown = shown.rename(columns={'Classe réelle': 'Actual class', 'Arbre C4.5': 'C4.5 tree',
                                          'Arbre CART': 'CART tree', 'Naïve Bayes': 'Naive Bayes'})
        show_table(shown, index=True)
        st.caption(t('weighted_caption'))
    _trees_section(run, selected)
    _cross_validation(work, run)
    st.button(t('enter_observation'), type='primary', icon=':material/arrow_forward:', on_click=go, args=('Prédiction',))


def _roc_panel(run, key, result):
    """Courbe ROC du modèle choisi : une courbe par classe (une contre les autres) avec son AUC."""
    if not result.roc:
        return
    fr_ui = lang() == 'fr'
    panel('Courbe ROC' if fr_ui else 'ROC curve',
          'Une courbe par classe (cette classe contre les autres). Plus elle s’écarte de la diagonale, mieux le modèle sépare la classe.'
          if fr_ui else 'One curve per class (that class against the others). The further from the diagonal, the better the class is separated.')
    auc = dict(zip(result.by_class.iloc[:, 0].astype(str), result.by_class['AUC']))
    st.markdown(f'**AUC macro : {fr(100 * result.summary["AUC"], 1)} %**' if fr_ui else
                f'**Macro AUC: {fr(100 * result.summary["AUC"], 1)} %**')
    st.caption('L’AUC est l’aire sous la courbe ROC : 100 % = séparation parfaite, 50 % = hasard.' if fr_ui
               else 'AUC is the area under the ROC curve: 100% = perfect separation, 50% = chance.')
    roc_chart([(name, fpr, tpr, auc.get(name)) for name, (fpr, tpr) in result.roc.items()],
              key=f'roc_{id(run)}_{key}_{lang()}')


def _comparison_charts(run):
    """Barres d'exactitude et de F1, et courbes ROC moyennes de tous les modèles."""
    fr_ui = lang() == 'fr'
    names = algorithm_map()
    bars = [(names[key], 100 * result.summary['Exactitude'], 100 * result.summary['F1']) for key, result in run.results.items()]
    curves = [(names[key], *result.macro_roc, result.summary.get('AUC')) for key, result in run.results.items()
              if result.macro_roc is not None]
    left, right = st.columns(2)
    with left:
        st.markdown('**' + ('Exactitude et F1' if fr_ui else 'Accuracy and F1') + '**')
        comparison_bars(bars, key=f'bars_{id(run)}_{lang()}')
    with right:
        st.markdown('**' + ('Courbes ROC (moyenne des classes)' if fr_ui else 'ROC curves (class average)') + '**')
        if curves:
            roc_chart(curves, key=f'roc_all_{id(run)}_{lang()}')


def _threshold_text(run):
    processor = run.processor
    fr_ui = lang() == 'fr'

    def number(value):
        if abs(value) >= 1000:
            return fr(value, 0 if abs(value - round(value)) < 1e-9 else 2)
        text = f'{value:.4g}'
        return text.replace('.', ',') if fr_ui else text

    def describe(name, threshold, above):
        if name in processor.numeric:
            rule = processor.numeric[name]
            value = threshold * rule.scale + rule.offset
            return f'{name} {">" if above else "≤"} {number(value)}'
        if ' = ' in name and threshold < 1:
            attribute, level = name.split(' = ', 1)
            return f'{attribute} {"=" if above else "≠"} {level}'
        if name in processor.levels and processor.recipe.encoding == 'ordinal':
            levels = processor.levels[name]
            cut = int(np.floor(threshold)) + 1
            chosen = levels[cut:] if above else levels[:cut]
            return f'{name} ∈ {{{", ".join(map(str, chosen))}}}'
        return f'{name} {">" if above else "≤"} {number(threshold)}'
    return describe


def _trees_section(run, key):
    """Arbre du modèle sélectionné (C4.5 ou CART), dessiné comme dans un rapport Graphviz."""
    if key not in ('c45', 'cart') or key not in run.models:
        return
    fr_ui = lang() == 'fr'
    name = ALGORITHMS[key].replace('Arbre ', '')
    panel((f'Arbre de décision {name}' if fr_ui else f'Decision tree {name}'),
          'Structure apprise par le modèle sélectionné.' if fr_ui else 'Structure learned by the selected model.')
    words = ({'samples': 'effectif', 'value': 'répartition', 'class': 'classe', 'yes': 'oui', 'no': 'non'} if fr_ui
             else {'samples': 'samples', 'value': 'value', 'class': 'class', 'yes': 'True', 'no': 'False'})
    describe = _threshold_text(run)
    tree = run.models[key]
    nodes, leaves = tree_size(tree)
    st.caption(f'{nodes} ' + ('nœuds' if fr_ui else 'nodes') + f' · {leaves} ' + ('feuilles' if fr_ui else 'leaves') +
               ' · ' + ('entropie (gain ratio)' if key == 'c45' else 'indice de Gini') if fr_ui else
               f'{nodes} nodes · {leaves} leaves · ' + ('entropy (gain ratio)' if key == 'c45' else 'Gini index'))
    dot = tree_dot(tree, run.classes, describe, words)
    if dot is None:
        st.info('L’arbre est trop grand pour être dessiné. Réduisez la profondeur maximale ou consultez la version texte.'
                if fr_ui else 'The tree is too large to draw. Reduce the maximum depth or read the text version.')
    else:
        st.graphviz_chart(dot, width='stretch')
    st.caption('Les feuilles (en vert) donnent la classe prédite ; chaque nœud indique sa règle de séparation, '
               'dans les unités du fichier importé.' if fr_ui else
               'Leaves (green) show the predicted class; each node lists its split rule in the units of the imported file.')
    with st.expander('Version texte' if fr_ui else 'Text version'):
        st.code('\n'.join(tree_lines(tree, run.classes, describe)), language=None)


def _cross_validation(work, run):
    label = 'Validation croisée stratifiée (k plis)' if lang() == 'fr' else 'Stratified cross-validation (k folds)'
    with st.expander(label):
        st.caption('Chaque pli sert une fois de test ; le prétraitement et les modèles sont réappris sur les autres plis. '
                   'Les réglages sont ceux du dernier entraînement.' if lang() == 'fr' else
                   'Each fold is used once as the test set; preprocessing and models are refitted on the other folds. '
                   'Settings are those of the last training run.')
        folds = st.number_input('Nombre de plis k' if lang() == 'fr' else 'Number of folds k', 2, 20, 5, step=1,
                                key=f'folds_{work.version}')
        if st.button('Lancer la validation croisée' if lang() == 'fr' else 'Run cross-validation',
                     icon=':material/repeat:', key=f'cv_{work.version}'):
            try:
                with st.spinner('Validation croisée…' if lang() == 'fr' else 'Cross-validating…'):
                    st.session_state.cv_result = (id(run), int(folds), cross_validate(work.frame, work.recipe, run.options, int(folds)))
            except DataError as exc:
                st.error(str(exc))
        stored = st.session_state.get('cv_result')
        if stored and stored[0] == id(run):
            folds_used, table = stored[1], stored[2]
            summary = table.groupby('Modèle', sort=False).agg(['mean', 'std'])
            rows = []
            for key, values in summary.iterrows():
                rows.append({('Modèle' if lang() == 'fr' else 'Model'): algorithm_map()[key],
                             ('Exactitude moyenne (%)' if lang() == 'fr' else 'Mean accuracy (%)'): round(100 * values[('Exactitude', 'mean')], 2),
                             ('Écart-type (%)' if lang() == 'fr' else 'Std. deviation (%)'): round(100 * values[('Exactitude', 'std')], 2),
                             ("Taux d'erreur moyen (%)" if lang() == 'fr' else 'Mean error rate (%)'): round(100 * values[("Taux d'erreur", 'mean')], 2),
                             ('F1 macro moyen (%)' if lang() == 'fr' else 'Mean macro F1 (%)'): round(100 * values[('F1', 'mean')], 2)})
            st.write((f'{folds_used} plis' if lang() == 'fr' else f'{folds_used} folds'))
            show_table(pd.DataFrame(rows))


def prediction(work):
    title(t('prediction_title'), t('prediction_subtitle'))
    run = work.run
    if run is None:
        _needs_model()
        return
    model = st.selectbox('Modèle entraîné' if lang() == 'fr' else 'Trained model',
                         list(run.models), format_func=algorithm_map().get)
    example = st.toggle('Préremplir avec la première observation du test' if lang() == 'fr'
                        else 'Prefill with the first test observation', key=f'example_{work.version}')
    first = work.frame.loc[run.test_indices[0]]
    values = {}
    with st.form(f'predict_{work.version}_{model}_{example}'):
        panel('Nouvelle observation' if lang() == 'fr' else 'New observation',
              f'{t("target")} · {work.recipe.target}')
        columns = st.columns(2)
        for index, name in enumerate(work.recipe.features):
            with columns[index % 2]:
                original = first[name] if example and pd.notna(first[name]) else None
                field_key = f'input_{work.version}_{model}_{example}_{index}'
                if name in run.processor.numeric:
                    values[name] = st.number_input(name, value=float(original) if original is not None else None,
                                                   format='%.6f',
                                                   placeholder='Saisir un nombre' if lang() == 'fr' else 'Enter a number',
                                                   key=field_key)
                else:
                    levels = list(run.processor.levels[name])
                    if original is not None and original not in levels:
                        levels.append(original)
                    values[name] = st.selectbox(name, levels, index=levels.index(original) if original is not None else None,
                                                accept_new_options=True,
                                                placeholder='Choisir ou saisir une modalité' if lang() == 'fr'
                                                else 'Choose or enter a modality', key=field_key)
        if work.recipe.missing != 'drop':
            st.caption('Une case vide utilise la valeur d’imputation apprise. Renseignez au moins un attribut pour prédire.' if lang() == 'fr'
                       else 'A blank field uses the learned imputation value. Enter at least one attribute to predict.')
        submit = st.form_submit_button('Prédire la classe' if lang() == 'fr' else 'Predict class',
                                       type='primary', icon=':material/my_location:')
    if submit:
        st.session_state.pop('last_prediction', None)
        try:
            if all(value is None for value in values.values()):
                raise DataError('Renseignez au moins un attribut de la nouvelle observation.' if lang() == 'fr'
                                 else 'Enter at least one attribute for the new observation.')
            label, scores = run.predict(model, values)
            st.session_state.last_prediction = (id(run), model, example, label, scores)
        except DataError as exc:
            st.error(str(exc))
    previous = st.session_state.get('last_prediction')
    if previous and previous[:3] == (id(run), model, example):
        _, _, _, label, scores = previous
        predicted_label = 'Classe prédite' if lang() == 'fr' else 'Predicted class'
        st.html(f'<div class="result-class"><small>{predicted_label} · {escape(algorithm_map()[model])}</small><strong>{escape(str(label))}</strong></div>')
        show_table(pd.DataFrame({'Classe' if lang() == 'fr' else 'Class': scores.index,
                                 'Score du modèle (%)' if lang() == 'fr' else 'Model score (%)': (100 * scores.values).round(2)}))
        if model == 'knn':
            st.caption(t('knn_scores'))
        elif model in {'cart', 'c45'}:
            st.caption(t('tree_scores'))
        else:
            st.caption(t('bayes_scores'))
