from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from .data import DataError, load_dataset
from .housing import HOUSING, HOUSING_EN
from .workspace import Workspace
from .i18n import lang, language_selector, page_name, t

ROOT = Path(__file__).resolve().parents[1]
PAGES = {'Exploration': 'scatter_plot', 'Prétraitement': 'tune', 'Classification': 'account_tree',
         'Évaluation': 'bar_chart', 'Prédiction': 'my_location'}


def fr(value, digits=0):
    result = f'{value:,.{digits}f}'
    if lang() == 'fr':
        return result.replace(',', '\u202f').replace('.', ',')
    return result


def title(text, subtitle):
    st.html(f'<div class="heading"><h1>{escape(text)}</h1><p>{escape(subtitle)}</p></div>')


def panel(text, subtitle=''):
    st.html(f'<div class="card-intro"><div class="panel-title">{escape(text)}</div>'
            f'<div class="panel-sub">{escape(subtitle)}</div></div>')


def metrics(items):
    tiles = ''.join(f'<div class="metric-tile"><span class="metric-icon" aria-hidden="true">{icon}</span>'
                    f'<div class="metric-label">{escape(label)}</div><div class="metric-value">{escape(str(value))}</div></div>'
                    for label, value, icon in items)
    st.html(f'<div class="metric-grid">{tiles}</div>')


def show_table(frame, *, index=False, height=None):
    kwargs = {'height': height} if height is not None else {}
    st.dataframe(frame, hide_index=not index, use_container_width=True, **kwargs)


def iris(version=0):
    path = ROOT / 'donnees' / 'iris.csv'
    return Workspace.open(path.name, load_dataset(path.name, path.read_bytes()), version)


def go(page):
    st.session_state.page = page


@st.dialog('DataForge')
def import_dialog():
    upload = st.file_uploader(t('import_upload'), type=['csv', 'xlsx', 'xls', 'arff'])
    separators = ({'Automatique': None, 'Virgule (,)': ',', 'Point-virgule (;)': ';', 'Tabulation': '\t', 'Barre verticale (|)': '|'}
                  if lang() == 'fr' else {'Automatic': None, 'Comma (,)': ',', 'Semicolon (;)': ';', 'Tab': '\t', 'Pipe (|)': '|'})
    separator = None
    if upload and upload.name.lower().endswith('.csv'):
        separator = separators[st.selectbox(t('csv_separator'), list(separators))]
    if st.button(t('import_open'), type='primary', disabled=upload is None, icon=':material/upload_file:'):
        try:
            frame = load_dataset(upload.name, upload.getvalue(), separator)
            st.session_state.work = Workspace.open(upload.name, frame, st.session_state.work.version + 1)
            go('Exploration')
            st.rerun()
        except DataError as exc:
            st.error(str(exc))
    st.divider()
    st.caption(t('iris_caption'))
    if st.button(t('import_iris'), icon=':material/local_florist:'):
        st.session_state.work = iris(st.session_state.work.version + 1)
        go('Exploration')
        st.rerun()


@st.dialog('DataForge', width='large')
def guide_dialog():
    section = st.radio(t('guide_consult'), [t('demo'), t('dictionary')], horizontal=True)
    if section == t('dictionary'):
        st.write(t('housing_description'))
        housing = HOUSING_EN if lang() == 'en' else HOUSING
        show_table(pd.DataFrame(housing.items(), columns=[t('housing_attribute'), t('housing_meaning')]), height=390)
        st.caption(t('housing_warning'))
    else:
        st.markdown(t('guide_steps'))


def sidebar(work):
    with st.sidebar:
        language_selector()
        st.html('<div class="brand"><span class="brandmark" aria-hidden="true"><i></i><i></i><i></i></span>'
                f'<div><div class="brand-name">DataForge<b>.</b></div><div class="brand-sub">{escape(t("brand_subtitle"))}</div></div></div>')
        st.html(f'<div class="side-section">{escape(t("workspace"))}</div>')
        with st.container(key='navigation'):
            for page, icon in PAGES.items():
                st.button(page_name(page), icon=f':material/{icon}:', key=f'nav_{page}',
                          type='primary' if st.session_state.page == page else 'secondary',
                          on_click=go, args=(page,), use_container_width=True)
        st.html(f'<div class="side-file"><span class="filemark" aria-hidden="true">▤</span><div>'
                f'<strong>{escape(work.filename)}</strong><small>{fr(len(work.frame))} ' + ('lignes' if lang() == 'fr' else 'rows') + f' · {len(work.frame.columns)} ' + ('colonnes' if lang() == 'fr' else 'columns') + '</small></div></div>')
        if st.button(t('guide'), icon=':material/menu_book:', use_container_width=True):
            guide_dialog()
    current = escape(page_name(st.session_state.page))
    st.html(f'<div class="contextbar"><span>{escape(t("brand_subtitle"))} <span class="slash">/</span> <strong>{current}</strong></span>'
            f'<span class="session-tag"><i></i> {escape(t("session"))}</span></div>')


def target_picker(work, key):
    names = work.frame.columns.tolist()
    selected = st.selectbox(t('target'), names, index=names.index(work.recipe.target), key=f'{key}_{work.version}')
    if selected != work.recipe.target:
        work.revise(work.frame, selected)
        st.rerun()
