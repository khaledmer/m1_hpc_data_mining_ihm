"""Spécifications Vega-Lite des graphiques, rendues par Streamlit."""
import pandas as pd
import streamlit as st
from .i18n import lang

MINT = '#79dcc0'
DARK = '#163739'
PALETTE = [MINT, '#b5a3ed', '#f3b77a', '#78b6eb', '#eba2b5', '#cedb88', '#96a9ae']


def render(data, spec, dark=False):
    muted = '#b2c9c7' if dark else '#4b6269'
    grid = '#315052' if dark else '#e3ebeb'
    config = {
        'view': {'stroke': None},
        'axis': {'gridColor': grid, 'gridDash': [3, 4], 'domain': False, 'tickSize': 0,
                 'labelColor': muted, 'titleColor': muted, 'labelPadding': 7, 'titlePadding': 12,
                 'labelFontSize': 11, 'titleFontSize': 11, 'titleFontWeight': 'normal'},
    }
    st.vega_lite_chart(data, {**spec, 'background': DARK if dark else 'transparent', 'config': config},
                       width='stretch', theme=None)


def scatter(data, x, y, groups, domain):
    view = data.dropna(subset=[x, y])
    if view.empty:
        st.html('<div class="panel-sub">' + ('Aucune observation ne renseigne ces deux coordonnées.' if lang() == 'fr' else 'No observation provides both coordinates.') + '</div>')
        return 0
    if len(view) > 2000:
        view = view.sample(2000, random_state=42)
    plot = pd.DataFrame({'horizontal': view[x], 'vertical': view[y], 'groupe': groups.loc[view.index]})
    render(plot, {'height': 235, 'mark': {'type': 'circle', 'size': 65, 'opacity': .87,
                                          'stroke': DARK, 'strokeWidth': .6},
                  'encoding': {
                      'x': {'field': 'horizontal', 'type': 'quantitative', 'title': x, 'scale': {'zero': False}},
                      'y': {'field': 'vertical', 'type': 'quantitative', 'title': y, 'scale': {'zero': False}},
                      'color': {'field': 'groupe', 'type': 'nominal', 'legend': None,
                                'scale': {'domain': domain, 'range': PALETTE[:len(domain)]}},
                      'tooltip': [{'field': 'horizontal', 'title': x}, {'field': 'vertical', 'title': y},
                                  {'field': 'groupe', 'title': 'Classe' if lang() == 'fr' else 'Class'}]}}, dark=True)
    return len(view)


def histogram(series, dark=False):
    data = pd.DataFrame({'valeur': series.dropna()})
    count_title = 'Effectif' if lang() == 'fr' else 'Count'
    interval_title = 'Intervalle' if lang() == 'fr' else 'Interval'
    render(data, {'height': 170, 'mark': {'type': 'bar', 'color': MINT if dark else '#439e90', 'binSpacing': 2,
                                         'cornerRadiusTopLeft': 3, 'cornerRadiusTopRight': 3},
                  'encoding': {'x': {'field': 'valeur', 'type': 'quantitative', 'bin': {'maxbins': 20}, 'title': series.name},
                               'y': {'aggregate': 'count', 'type': 'quantitative', 'title': count_title},
                               'tooltip': [{'field': 'valeur', 'type': 'quantitative', 'bin': {'maxbins': 20}, 'title': interval_title},
                                           {'aggregate': 'count', 'title': count_title}]}}, dark=dark)


def boxplot(series):
    render(pd.DataFrame({'valeur': series.dropna()}), {
        'height': 170, 'mark': {'type': 'boxplot', 'extent': 1.5, 'size': 38, 'color': '#8c80bf',
                                'median': {'color': '#26332e'}, 'outliers': {'color': '#cb7a48'}},
        'encoding': {'x': {'field': 'valeur', 'type': 'quantitative', 'title': series.name, 'scale': {'zero': False}}},
    })


def heatmap(matrix, title_x, title_y, correlation=False):
    rows = []
    for vertical, series in matrix.iterrows():
        for horizontal, value in series.items():
            decimal = f'{value:.2f}' if not pd.isna(value) else ''
            if lang() == 'fr':
                decimal = decimal.replace('.', ',')
            label = '—' if pd.isna(value) else (decimal if correlation else str(int(value)))
            rows.append({'horizontal': str(horizontal), 'vertical': str(vertical),
                         'valeur': None if pd.isna(value) else value, 'texte': label})
    scale = ({'domain': [-1, 0, 1], 'range': ['#26769b', '#f2f2e9', '#b66340']} if correlation
             else {'domain': [0, max(1, int(matrix.to_numpy().max()))], 'range': ['#edf5f1', '#127769']})
    threshold = .68 if correlation else max(1, matrix.to_numpy().max()) * .52
    render(pd.DataFrame(rows), {
        'height': max(155, 34 * len(matrix)) if correlation else max(200, 56 * len(matrix)),
        'encoding': {
            'x': {'field': 'horizontal', 'type': 'nominal', 'sort': list(map(str, matrix.columns)), 'title': title_x,
                  'axis': {'labelAngle': -30, 'labelLimit': 160}},
            'y': {'field': 'vertical', 'type': 'nominal', 'sort': list(map(str, matrix.index)), 'title': title_y},
            'tooltip': [{'field': 'vertical', 'title': title_y}, {'field': 'horizontal', 'title': title_x},
                        {'field': 'texte', 'title': ('Corrélation' if lang() == 'fr' else 'Correlation') if correlation else ('Observations' if lang() == 'fr' else 'Observations')}]},
        'layer': [
            {'mark': {'type': 'rect', 'stroke': 'white', 'strokeWidth': 2, 'cornerRadius': 3},
             'encoding': {'color': {'condition': {'test': 'isValid(datum.valeur)', 'field': 'valeur',
                                                   'type': 'quantitative', 'scale': scale, 'legend': None}, 'value': '#e8ecec'}}},
            {'mark': {'type': 'text', 'fontSize': 12, 'fontWeight': 600}, 'encoding': {
                'text': {'field': 'texte', 'type': 'nominal'},
                'color': {'condition': {'test': f'abs(datum.valeur) > {threshold}', 'value': 'white'}, 'value': '#213c43'}}}]})


def confusion_table(matrix, title_x, title_y):
    """Matrice de confusion en HTML : rendu statique, toujours fidèle au modèle choisi."""
    from html import escape
    values = matrix.to_numpy()
    top = max(1, int(values.max()))

    def cell(value):
        share = value / top
        red, green, blue = (int(a + (b - a) * share) for a, b in zip((0xed, 0xf5, 0xf1), (0x12, 0x77, 0x69)))
        color = 'white' if share > .52 else '#213c43'
        return (f'<td style="background:rgb({red},{green},{blue});color:{color};text-align:center;'
                f'font-weight:600;padding:10px 6px;border:2px solid white;border-radius:4px">{int(value)}</td>')

    head = ''.join(f'<th style="padding:6px;font-weight:500;color:#4b6269">{escape(str(c))}</th>' for c in matrix.columns)
    body = ''.join(f'<tr><th style="padding:6px 10px;text-align:right;font-weight:500;color:#4b6269">{escape(str(r))}</th>'
                   + ''.join(cell(v) for v in row) + '</tr>' for r, row in zip(matrix.index, values))
    st.html(f'<div style="overflow-x:auto"><table style="border-collapse:separate;width:100%;table-layout:fixed;font-size:13px">'
            f'<tr><th style="padding:6px;color:#4b6269;font-size:11px;text-align:right">{escape(title_y)} \\ {escape(title_x)}</th>{head}</tr>'
            f'{body}</table></div>')
