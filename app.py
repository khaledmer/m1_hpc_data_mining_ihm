"""Lancement : python -m streamlit run app.py"""
import streamlit as st
from atelier.i18n import page_name, t

st.set_page_config(page_title='DataForge · ' + ('Atelier de data mining' if st.session_state.get('language', 'fr') == 'fr' else 'Data mining workshop'), page_icon=':material/scatter_plot:',
                   layout='wide', initial_sidebar_state='expanded')

from atelier.exploration import explore
from atelier.presentation import ROOT, iris, sidebar
from atelier.screens import classification, evaluation, prediction, preprocessing


def main():
    st.html(f'<style>{(ROOT / "static" / "atelier.css").read_text(encoding="utf-8")}</style>')
    if 'work' not in st.session_state:
        st.session_state.work = iris()
    if 'page' not in st.session_state:
        st.session_state.page = 'Exploration'
    work = st.session_state.work
    sidebar(work)
    pages = {'Exploration': explore, 'Prétraitement': preprocessing, 'Classification': classification,
             'Évaluation': evaluation, 'Prédiction': prediction}
    pages[st.session_state.page](work)


if __name__ == '__main__':
    main()
