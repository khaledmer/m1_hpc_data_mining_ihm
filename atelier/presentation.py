from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from .data import DataError, load_dataset
from .housing import HOUSING
from .workspace import Workspace

ROOT = Path(__file__).resolve().parents[1]
PAGES = {'Exploration': 'scatter_plot', 'Prétraitement': 'tune', 'Classification': 'account_tree',
         'Évaluation': 'bar_chart', 'Prédiction': 'my_location'}


def fr(value, digits=0):
    return f'{value:,.{digits}f}'.replace(',', '\u202f').replace('.', ',')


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


@st.dialog('Importer un jeu de données')
def import_dialog():
    upload = st.file_uploader('Fichier CSV, Excel à une feuille ou ARFF', type=['csv', 'xlsx', 'xls', 'arff'])
    separators = {'Automatique': None, 'Virgule (,)': ',', 'Point-virgule (;)': ';', 'Tabulation': '\t', 'Barre verticale (|)': '|'}
    separator = None
    if upload and upload.name.lower().endswith('.csv'):
        separator = separators[st.selectbox('Séparateur du CSV', list(separators))]
    if st.button('Ouvrir le fichier', type='primary', disabled=upload is None, icon=':material/upload_file:'):
        try:
            frame = load_dataset(upload.name, upload.getvalue(), separator)
            st.session_state.work = Workspace.open(upload.name, frame, st.session_state.work.version + 1)
            go('Exploration')
            st.rerun()
        except DataError as exc:
            st.error(str(exc))
    st.divider()
    st.caption('Le jeu Iris contient 150 fleurs, quatre mesures en centimètres et trois espèces.')
    if st.button('Charger l’exemple Iris', icon=':material/local_florist:'):
        st.session_state.work = iris(st.session_state.work.version + 1)
        go('Exploration')
        st.rerun()


@st.dialog('Guide du TP1', width='large')
def guide_dialog():
    section = st.radio('Consulter', ['Parcours de démonstration', 'Dictionnaire Housing'], horizontal=True)
    if section == 'Dictionnaire Housing':
        st.write('Boston Housing décrit des secteurs de recensement de l’agglomération de Boston à partir de données historiques. Une ligne correspond à un secteur. MEDV mesure une valeur immobilière médiane en milliers de dollars.')
        show_table(pd.DataFrame(HOUSING.items(), columns=['Attribut', 'Signification']), height=390)
        st.caption('Pour l’exercice de classification, CHAS fournit deux classes. La prédiction directe d’un prix MEDV relève de la régression.')
    else:
        st.markdown('1. Ouvrez **Exploration**. Vérifiez la cible, les cinq premières lignes, les types et les graphiques du TP1.\n2. Dans **Prétraitement**, choisissez les transformations et comparez les données avant et après.\n3. Dans **Classification**, sélectionnez les modèles et la taille du jeu de test.\n4. Dans **Évaluation**, lisez la matrice de confusion et le rappel de chaque classe.\n5. Dans **Prédiction**, saisissez une observation dans ses unités d’origine.')


def sidebar(work):
    with st.sidebar:
        st.html('<div class="brand"><span class="brandmark" aria-hidden="true"><i></i><i></i><i></i></span>'
                '<div><div class="brand-name">Strate<b>.</b></div><div class="brand-sub">Atelier de data mining</div></div></div>')
        st.html('<div class="side-section">Espace de travail</div>')
        with st.container(key='navigation'):
            for page, icon in PAGES.items():
                st.button(page, icon=f':material/{icon}:', key=f'nav_{page}',
                          type='primary' if st.session_state.page == page else 'secondary',
                          on_click=go, args=(page,), use_container_width=True)
        st.html(f'<div class="side-file"><span class="filemark" aria-hidden="true">▤</span><div>'
                f'<strong>{escape(work.filename)}</strong><small>{fr(len(work.frame))} lignes · {len(work.frame.columns)} colonnes</small></div></div>')
        if st.button('Guide du TP1', icon=':material/menu_book:', use_container_width=True):
            guide_dialog()
    current = escape(st.session_state.page)
    st.html(f'<div class="contextbar"><span>Atelier de data mining <span class="slash">/</span> <strong>{current}</strong></span>'
            '<span class="session-tag"><i></i> Session active</span></div>')


def target_picker(work, key):
    names = work.frame.columns.tolist()
    selected = st.selectbox('Variable cible', names, index=names.index(work.recipe.target), key=f'{key}_{work.version}')
    if selected != work.recipe.target:
        work.revise(work.frame, selected)
        st.rerun()
