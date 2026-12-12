"""Exploration interactive et diagnostics du TP1."""
from html import escape

import numpy as np
import pandas as pd
import streamlit as st

from . import charts
from .data import DataError, class_label, correct_types, describe_variables, index_columns, outlier_summary
from .presentation import fr, import_dialog, metrics, panel, show_table, target_picker, title
from .i18n import lang, t


@st.dialog('DataForge', width='large')
def edit_dialog(work):
    methods = ([t('edit_types'), t('edit_value'), t('edit_restore')] if lang() == 'fr'
               else [t('edit_types'), t('edit_value'), t('edit_restore')])
    method = st.radio(t('edit_modification'), methods, horizontal=True)
    frame = work.frame
    if method in {'Types des attributs', 'Attribute types'}:
        quantitative = st.multiselect(t('quantitative_attributes'), frame.columns.tolist(),
                                      default=frame.select_dtypes('number').columns.tolist())
        st.caption(t('edit_types_caption'))
        if st.button(t('apply_types'), type='primary'):
            try:
                revised = correct_types(frame, quantitative)
            except DataError as exc:
                st.error(str(exc))
            else:
                if not revised.equals(frame):
                    work.revise(revised)
                st.rerun()
    elif method in {'Valeur catégorielle', 'Categorical value'}:
        names = frame.select_dtypes(exclude='number').columns.tolist()
        if not names:
            st.info(t('no_quantitative_data'))
            return
        name = st.selectbox(t('attribute_to_fix'), names)
        levels = sorted(frame[name].dropna().unique())
        if not levels:
            st.info(t('all_missing_attribute'))
            return
        old = st.selectbox(t('current_value'), levels)
        missing = st.checkbox(t('mark_missing'))
        new = st.text_input(t('corrected_value'), disabled=missing, placeholder='Ex. Versicolor')
        n = int((frame[name] == old).sum())
        if st.button(t('correct_values').format(count=n), disabled=not missing and not new.strip(), type='primary'):
            revised = frame.copy()
            revised.loc[revised[name] == old, name] = np.nan if missing else new.strip()
            work.revise(revised)
            st.rerun()
    else:
        st.write(t('restore_confirmation'))
        if st.button(t('restore_data'), type='primary'):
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
             f'<div><strong>{fr(total)}</strong><small>{escape(t("observations_count"))}</small></div></div></div>')
    st.html(donut + ''.join(lines))


def _projection(work, quantitative, groups, counts):
    frame = work.frame
    if len(quantitative) >= 2:
        heading, controls = st.columns([3.6, 1], vertical_alignment='center')
        with heading:
            panel(t('projection'), t('projection_subtitle').format(target=work.recipe.target))
        with controls.popover(t('axes'), icon=':material/tune:'):
            x = st.selectbox(t('horizontal_axis'), quantitative, key=f'x_{work.version}')
            ys = [name for name in quantitative if name != x]
            preferred = 'Longueur pétale' if 'Longueur pétale' in ys else ys[0]
            y = st.selectbox(t('vertical_axis'), ys, index=ys.index(preferred), key=f'y_{work.version}_{x}')
        shown = charts.scatter(frame, x, y, groups, counts.index.tolist())
        legend = ''.join(f'<span><i class="dot" style="--dot:{charts.PALETTE[i]}"></i>{escape(str(label))}</span>'
                         for i, label in enumerate(counts.index))
        st.html(f'<div class="plot-legend">{legend}</div>')
        if shown < len(frame):
            st.html(f'<div class="panel-sub">{t("points_shown").format(shown=fr(shown))}</div>')
    elif quantitative:
        panel(t('distribution_observations'), quantitative[0])
        charts.histogram(frame[quantitative[0]], dark=True)
    else:
        panel(t('distribution_observations'), t('target_effect'))
        chart_data = pd.DataFrame({t('class'): counts.index, t('effect'): counts.values})
        charts.render(chart_data, {'height': 200, 'mark': {'type': 'bar', 'color': charts.MINT}, 'encoding': {
            'x': {'field': t('effect'), 'type': 'quantitative', 'title': t('count')},
            'y': {'field': t('class'), 'type': 'nominal', 'title': t('class')}}}, dark=True)


def _distributions(frame, numeric, version):
    mode = st.radio(t('distribution_type'),
                    [t('distribution_quantitative'), t('distribution_categorical')], horizontal=True)
    if mode in {t('distribution_categorical')}:
        names = frame.select_dtypes(exclude='number').columns.tolist()
        if not names:
            st.info(t('no_categorical_attribute'))
            return
        name = st.selectbox(t('categorical_attribute'), names, key=f'freq_{version}')
        counts = frame[name].value_counts(dropna=False)
        distribution = pd.DataFrame({t('modality'): [f'({t("missing")})' if pd.isna(v) else str(v) for v in counts.index],
                                     t('count'): counts.values, t('share'): (100 * counts / len(frame)).round(2).values})
        charts.render(distribution.head(15), {
            'height': max(85, 23 * min(len(distribution), 15)),
            'mark': {'type': 'bar', 'color': '#439e90', 'cornerRadiusEnd': 3},
            'encoding': {'x': {'field': t('count'), 'type': 'quantitative'},
                         'y': {'field': t('modality'), 'type': 'nominal', 'sort': '-x'},
                         'tooltip': [{'field': t('modality')}, {'field': t('count')}]}})
        show_table(distribution)
        if len(distribution):
            st.caption(t('most_frequent').format(value=distribution.iloc[0, 0],
                                                 share=fr(distribution.iloc[0, 2], 1)))
        return
    selected = st.multiselect(t('quantitative_to_plot'), numeric, default=numeric, key=f'dist_{version}')
    if not selected:
        st.info(t('select_quantitative'))
        return
    summary = outlier_summary(frame, selected)
    show_table(summary)
    st.caption(t('iqr_caption'))
    with st.expander(t('iqr_outliers')):
        bounds = summary.set_index(t('attribute') if lang() == 'en' else 'Variable')
        lower_key = 'Lower bound' if lang() == 'en' else 'Borne basse'
        upper_key = 'Upper bound' if lang() == 'en' else 'Borne haute'
        outside = frame[selected].lt(bounds[lower_key]) | frame[selected].gt(bounds[upper_key])
        show_table(frame.loc[outside.any(axis=1)], index=True)
    for name in selected:
        st.markdown(f'**{_md(name)}**')
        if frame[name].notna().sum() == 0:
            st.caption(t('no_value'))
            continue
        left, right = st.columns(2)
        with left:
            st.caption(t('histogram'))
            charts.histogram(frame[name])
        with right:
            st.caption(t('boxplot'))
            charts.boxplot(frame[name])


def _md(value):
    return ''.join('\\' + c if c in '\\`*_[]<>#' else c for c in str(value))


def _correlations(frame, numeric, version):
    selected = st.multiselect(t('pearson_matrix'), numeric, default=numeric, key=f'corr_{version}')
    if len(selected) < 2:
        st.info(t('select_two'))
        return
    corr = frame[selected].corr()
    charts.heatmap(corr, 'Attribut en colonne' if lang() == 'fr' else 'Column attribute',
                   'Attribut en ligne' if lang() == 'fr' else 'Row attribute', correlation=True)
    pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
    if len(pairs):
        a, b = pairs.abs().idxmax()
        st.caption(t('most_correlated').format(a=a, b=b, value=fr(pairs.loc[a, b], 3)))
    st.caption(t('pearson_caption'))


def _quality(frame):
    counters = index_columns(frame)
    if counters:
        names = ', '.join(f'« {name} »' for name in counters)
        st.warning(f'Colonne d’index détectée : {names} ne contient que des numéros de ligne (0, 1, 2…), '
                   'sans doute l’index écrit par pandas. Elle sera écartée des attributs au prétraitement.' if lang() == 'fr'
                   else f'Index column detected: {names} only holds row numbers (0, 1, 2…), probably the index '
                   'written by pandas. It will be left out of the attributes during preprocessing.',
                   icon=':material/format_list_numbered:')
    a, b = st.columns(2)
    with a:
        st.markdown(f'**{t("missing_by_attribute")}**')
        show_table(pd.DataFrame({t('attribute'): frame.columns, t('missing_values'): frame.isna().sum().values,
                                 t('share'): (100 * frame.isna().mean()).round(1).values}))
    with b:
        st.markdown(f'**{t("duplicates")}**')
        count = int(frame.duplicated().sum())
        st.write(t('duplicate_rows').format(count=fr(count)))
        if count:
            show_table(frame.loc[frame.duplicated(keep=False)], index=True)
            st.caption(t('duplicate_caption'))


def explore(work):
    frame = work.frame
    left, right = st.columns([3.4, 1.15], vertical_alignment='center')
    with left:
        title(t('explore_title'), t('explore_subtitle'))
    with right:
        if st.button(t('import_file'), type='primary', icon=':material/upload:', width='stretch'):
            import_dialog()
    target = work.recipe.target
    metrics([(t('observations'), fr(len(frame)), '▤'), (t('attributes'), fr(len(frame.columns)), '▥'),
             (t('classes'), fr(frame[target].nunique()), '∴'), (t('missing_values'), fr(frame.isna().sum().sum()), '∅')])
    numeric = frame.select_dtypes('number').columns.tolist()
    groups, counts = _group_labels(frame[target])
    left, right = st.columns([1.85, 1], gap='medium')
    with left.container(key='scatter', border=True):
        # Une colonne d'index reste proposée comme axe, mais en dernier : elle n'est pas un axe par défaut.
        counters = set(index_columns(frame))
        axes = [name for name in numeric if name != target]
        _projection(work, [name for name in axes if name not in counters] + [name for name in axes if name in counters],
                    groups, counts)
    with right.container(key='balance', border=True):
        panel(t('class_distribution'), f'{t("target")} · {target}')
        _balance(counts)
    with st.container(key='inspection', border=True):
        left, right = st.columns([2.8, 1], vertical_alignment='center')
        with left:
            panel(t('data_inspection'), work.filename)
        with right.popover(t('data_settings'), icon=':material/tune:'):
            target_picker(work, 'explore_target')
            if st.button(t('edit_types_modalities'), icon=':material/edit:'):
                edit_dialog(work)
        view_options = ([t('observations'), t('statistics'), t('distributions'), t('correlations'), t('quality')]
                        if lang() == 'fr' else [t('observations'), t('statistics'), t('distributions'), t('correlations'), t('quality')])
        section = st.radio('Vue des données' if lang() == 'fr' else 'Data view', view_options,
                           horizontal=True, key=f'view_{work.version}', label_visibility='collapsed')
        if section in {'Statistiques', 'Statistics'}:
            show_table(describe_variables(frame))
        elif section in {'Distributions'}:
            _distributions(frame, numeric, work.version)
        elif section in {'Corrélations', 'Correlations'}:
            _correlations(frame, numeric, work.version)
        elif section in {'Qualité', 'Quality'}:
            _quality(frame)
        else:
            all_rows = st.toggle(t('show_all'), key=f'all_{work.version}')
            show_table(frame if all_rows else frame.head(5), index=True, height=360 if all_rows else None)
            st.caption(t('rows_shown').format(
                shown=fr(len(frame) if all_rows else min(5, len(frame))),
                total=fr(len(frame))))
