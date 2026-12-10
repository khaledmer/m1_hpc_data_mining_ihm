"""Exploration interactive et diagnostics du TP1."""
from html import escape

import numpy as np
import pandas as pd
import streamlit as st

from . import charts
from .data import DataError, class_label, correct_types, describe_variables, outlier_summary
from .presentation import fr, import_dialog, metrics, panel, show_table, target_picker, title


@st.dialog('Corriger les données', width='large')
def edit_dialog(work):
    method = st.radio('Modification', ['Types des attributs', 'Valeur catégorielle', 'Rétablir l’import'], horizontal=True)
    frame = work.frame
    if method == 'Types des attributs':
        quantitative = st.multiselect('Attributs quantitatifs', frame.columns.tolist(),
                                      default=frame.select_dtypes('number').columns.tolist())
        st.caption('Les autres attributs seront catégoriels. Utilisez cette liste pour distinguer une mesure d’un code, par exemple CHAS ou RAD dans Housing.')
        if st.button('Appliquer les types', type='primary'):
            try:
                revised = correct_types(frame, quantitative)
            except DataError as exc:
                st.error(str(exc))
            else:
                if not revised.equals(frame):
                    work.revise(revised)
                st.rerun()
    elif method == 'Valeur catégorielle':
        names = frame.select_dtypes(exclude='number').columns.tolist()
        if not names:
            st.info('Le jeu de données contient uniquement des variables quantitatives.')
            return
        name = st.selectbox('Attribut à corriger', names)
        levels = sorted(frame[name].dropna().unique())
        if not levels:
            st.info('Toutes les valeurs de cet attribut sont manquantes.')
            return
        old = st.selectbox('Valeur actuelle', levels)
        missing = st.checkbox('Marquer cette valeur comme manquante')
        new = st.text_input('Valeur corrigée', disabled=missing, placeholder='Ex. Versicolor')
        n = int((frame[name] == old).sum())
        if st.button(f'Corriger {n} valeur(s)', disabled=not missing and not new.strip(), type='primary'):
            revised = frame.copy()
            revised.loc[revised[name] == old, name] = np.nan if missing else new.strip()
            work.revise(revised)
            st.rerun()
    else:
        st.write('Cette action recharge les valeurs et les types du fichier ouvert et réinitialise l’entraînement.')
        if st.button('Rétablir les données importées', type='primary'):
            work.revise(work.source.copy())
            st.rerun()


def _group_labels(series):
    labels = series.map(class_label, na_action='ignore')
    missing = '(cible absente)'
    while missing in set(labels.dropna()):
        missing += ' ·'
    labels = labels.fillna(missing)
    counts = labels.value_counts()
    if len(counts) > len(charts.PALETTE):
        keep = counts.index[:len(charts.PALETTE) - 1]
        others = f'Autres ({len(counts) - len(keep)})'
        while others in keep:
            others += ' ·'
        labels = labels.where(labels.isin(keep), others)
        counts = labels.value_counts().reindex([*keep, others])
    return labels, counts


def _balance(counts):
    stops, lines = [], []
    cumulative = 0.
    total = counts.sum()
    for i, (label, count) in enumerate(counts.items()):
        color = charts.PALETTE[i]
        percent = 100 * count / total
        end = cumulative + percent
        stops.append(f'{color} {cumulative:.5f}% {end:.5f}%')
        cumulative = end
        lines.append(f'<div class="balance-line"><span class="level"><i class="dot" style="--dot:{color}"></i>{escape(str(label))}</span>'
                     f'<span class="counts"><b>{fr(count)}</b>{fr(percent, 1)} %</span></div>')
    donut = (f'<div class="donut-wrap"><div class="donut" aria-hidden="true" style="background:conic-gradient({",".join(stops)})">'
             f'<div><strong>{fr(total)}</strong><small>observations</small></div></div></div>')
    st.html(donut + ''.join(lines))


def _projection(work, quantitative, groups, counts):
    frame = work.frame
    if len(quantitative) >= 2:
        heading, controls = st.columns([3.6, 1], vertical_alignment='center')
        with heading:
            panel('Projection des observations', f'Couleur des points selon la cible « {work.recipe.target} ».')
        with controls.popover('Axes', icon=':material/tune:'):
            x = st.selectbox('Axe horizontal', quantitative, key=f'x_{work.version}')
            ys = [name for name in quantitative if name != x]
            preferred = 'Longueur pétale' if 'Longueur pétale' in ys else ys[0]
            y = st.selectbox('Axe vertical', ys, index=ys.index(preferred), key=f'y_{work.version}_{x}')
        shown = charts.scatter(frame, x, y, groups, counts.index.tolist())
        legend = ''.join(f'<span><i class="dot" style="--dot:{charts.PALETTE[i]}"></i>{escape(str(label))}</span>'
                         for i, label in enumerate(counts.index))
        st.html(f'<div class="plot-legend">{legend}</div>')
        if shown < len(frame):
            st.html(f'<div class="panel-sub">{fr(shown)} points affichés avec deux coordonnées connues (maximum 2 000).</div>')
    elif quantitative:
        panel('Distribution des observations', quantitative[0])
        charts.histogram(frame[quantitative[0]], dark=True)
    else:
        panel('Distribution des observations', 'Effectif des modalités de la cible')
        chart_data = pd.DataFrame({'classe': counts.index, 'effectif': counts.values})
        charts.render(chart_data, {'height': 200, 'mark': {'type': 'bar', 'color': charts.MINT}, 'encoding': {
            'x': {'field': 'effectif', 'type': 'quantitative', 'title': 'Effectif'},
            'y': {'field': 'classe', 'type': 'nominal', 'title': 'Classe'}}}, dark=True)


def _distributions(frame, numeric, version):
    mode = st.radio('Type de distribution', ['Quantitative', 'Catégorielle'], horizontal=True)
    if mode == 'Catégorielle':
        names = frame.select_dtypes(exclude='number').columns.tolist()
        if not names:
            st.info('Aucun attribut catégoriel. Vous pouvez corriger un code numérique dans les types des attributs.')
            return
        name = st.selectbox('Attribut catégoriel', names, key=f'freq_{version}')
        counts = frame[name].value_counts(dropna=False)
        distribution = pd.DataFrame({'Modalité': ['(manquante)' if pd.isna(v) else str(v) for v in counts.index],
                                     'Effectif': counts.values, 'Part (%)': (100 * counts / len(frame)).round(2).values})
        charts.render(distribution.head(15), {
            'height': max(85, 23 * min(len(distribution), 15)),
            'mark': {'type': 'bar', 'color': '#439e90', 'cornerRadiusEnd': 3},
            'encoding': {'x': {'field': 'Effectif', 'type': 'quantitative'},
                         'y': {'field': 'Modalité', 'type': 'nominal', 'sort': '-x'},
                         'tooltip': [{'field': 'Modalité'}, {'field': 'Effectif'}]}})
        show_table(distribution)
        if len(distribution):
            st.caption(f'La modalité la plus fréquente est « {distribution.iloc[0, 0]} » ({fr(distribution.iloc[0, 2], 1)} %). Vérifiez les variantes de saisie avant de les regrouper.')
        return
    selected = st.multiselect('Attributs quantitatifs à tracer', numeric, default=numeric, key=f'dist_{version}')
    if not selected:
        st.info('Sélectionnez au moins un attribut quantitatif dans la liste des types.')
        return
    summary = outlier_summary(frame, selected)
    show_table(summary)
    st.caption('Un point au-delà de Q1 − 1,5 × IQR ou Q3 + 1,5 × IQR est atypique. Vérifiez son contexte avant de décider de le conserver, de le corriger ou de le borner.')
    with st.expander('Observations hors des bornes IQR'):
        bounds = summary.set_index('Variable')
        outside = frame[selected].lt(bounds['Borne basse']) | frame[selected].gt(bounds['Borne haute'])
        show_table(frame.loc[outside.any(axis=1)], index=True)
    for name in selected:
        st.markdown(f'**{_md(name)}**')
        if frame[name].notna().sum() == 0:
            st.caption('Aucune valeur renseignée.')
            continue
        left, right = st.columns(2)
        with left:
            st.caption('Histogramme')
            charts.histogram(frame[name])
        with right:
            st.caption('Boîte à moustaches')
            charts.boxplot(frame[name])


def _md(value):
    return ''.join('\\' + c if c in '\\`*_[]<>#' else c for c in str(value))


def _correlations(frame, numeric, version):
    selected = st.multiselect('Attributs de la matrice de Pearson', numeric, default=numeric, key=f'corr_{version}')
    if len(selected) < 2:
        st.info('Sélectionnez au moins deux variables quantitatives.')
        return
    corr = frame[selected].corr()
    charts.heatmap(corr, 'Attribut en colonne', 'Attribut en ligne', correlation=True)
    pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
    if len(pairs):
        a, b = pairs.abs().idxmax()
        st.caption(f'La paire la plus corrélée en valeur absolue est « {a} » / « {b} » (r = {fr(pairs.loc[a, b], 3)}). Une association forte invite à examiner la redondance et le sens des variables avant une exclusion.')
    st.caption('Pearson utilise les lignes où les deux valeurs sont renseignées. Le tiret indique une corrélation indéfinie, par exemple sur un attribut constant.')


def _quality(frame):
    a, b = st.columns(2)
    with a:
        st.markdown('**Valeurs manquantes par attribut**')
        show_table(pd.DataFrame({'Attribut': frame.columns, 'Manquantes': frame.isna().sum().values,
                                 'Part (%)': (100 * frame.isna().mean()).round(1).values}))
    with b:
        st.markdown('**Lignes en double**')
        count = int(frame.duplicated().sum())
        st.write(f'{fr(count)} répétition(s) de lignes complètes.')
        if count:
            show_table(frame.loc[frame.duplicated(keep=False)], index=True)
            st.caption('Chaque groupe contient la première occurrence et ses répétitions.')


def explore(work):
    frame = work.frame
    left, right = st.columns([3.4, 1.15], vertical_alignment='center')
    with left:
        title('Exploration des données', 'Inspectez les observations, les distributions et la qualité de votre jeu de données.')
    with right:
        if st.button('Importer un fichier', type='primary', icon=':material/upload:', use_container_width=True):
            import_dialog()
    target = work.recipe.target
    metrics([('Observations', fr(len(frame)), '▤'), ('Attributs', fr(len(frame.columns)), '▥'),
             ('Classes', fr(frame[target].nunique()), '∴'), ('Valeurs manquantes', fr(frame.isna().sum().sum()), '∅')])
    numeric = frame.select_dtypes('number').columns.tolist()
    groups, counts = _group_labels(frame[target])
    left, right = st.columns([1.85, 1], gap='medium')
    with left.container(key='scatter', border=True):
        _projection(work, [name for name in numeric if name != target], groups, counts)
    with right.container(key='balance', border=True):
        panel('Répartition des classes', f'Variable cible · {target}')
        _balance(counts)
    with st.container(key='inspection', border=True):
        left, right = st.columns([2.8, 1], vertical_alignment='center')
        with left:
            panel('Inspection du jeu de données', work.filename)
        with right.popover('Réglages des données', icon=':material/tune:'):
            target_picker(work, 'explore_target')
            if st.button('Corriger types et modalités', icon=':material/edit:'):
                edit_dialog(work)
        section = st.segmented_control('Vue des données', ['Observations', 'Statistiques', 'Distributions', 'Corrélations', 'Qualité'],
                                       default='Observations', label_visibility='collapsed', key=f'view_{work.version}')
        if section == 'Statistiques':
            show_table(describe_variables(frame))
        elif section == 'Distributions':
            _distributions(frame, numeric, work.version)
        elif section == 'Corrélations':
            _correlations(frame, numeric, work.version)
        elif section == 'Qualité':
            _quality(frame)
        else:
            all_rows = st.toggle('Afficher toutes les observations', key=f'all_{work.version}')
            show_table(frame if all_rows else frame.head(5), index=True, height=360 if all_rows else None)
            st.caption(f'{fr(len(frame) if all_rows else min(5, len(frame)))} lignes affichées sur {fr(len(frame))}.')
