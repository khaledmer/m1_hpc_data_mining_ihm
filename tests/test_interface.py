"""Test du parcours avec le moteur officiel Streamlit AppTest."""
import unittest
from importlib.util import find_spec
from pathlib import Path


@unittest.skipUnless(find_spec('streamlit'), 'Le paquet Streamlit est requis pour AppTest.')
class InterfaceTest(unittest.TestCase):
    def test_language_switch_updates_navigation(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'), default_timeout=30).run()
        language = next(w for w in app.selectbox if w.label == 'Langue')
        language.select('English').run()
        self.assertEqual(app.session_state['language'], 'en')
        self.assertIsNotNone(next((b for b in app.button if b.label == 'Preprocessing'), None))
        self.assertIsNone(next((b for b in app.button if b.label == 'Prétraitement'), None))

    def test_demo_from_exploration_to_prediction(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'), default_timeout=30).run()

        def click(label):
            next(b for b in app.button if b.label == label).click().run()
            self.assertEqual(len(app.exception), 0)

        self.assertEqual(len(app.exception), 0)
        click('Prétraitement')
        click('Appliquer le prétraitement')
        self.assertEqual(len(app.session_state['work'].prepared),147)
        click('Passer à la classification')
        click('Entraîner les modèles')
        self.assertEqual(app.session_state['page'],'Évaluation')
        self.assertEqual(len(app.session_state['work'].run.results),4)
        click('Saisir une observation')
        app.toggle[0].set_value(True).run()
        click('Prédire la classe')
        self.assertIn(app.session_state['last_prediction'][3], ['Setosa','Versicolor','Virginica'])

    def test_switching_language_after_training_keeps_evaluation_working(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'), default_timeout=60).run()
        next(w for w in app.selectbox if w.label == 'Langue').select('English').run()
        next(b for b in app.button if b.label == 'Classification').click().run()
        next(b for b in app.button if b.label == 'Train models').click().run()
        for language in ['Français', 'English', 'Français']:
            next(w for w in app.selectbox if w.label in ('Langue', 'Language')).select(language).run()
            self.assertEqual(len(app.exception), 0)
        self.assertIn('Classe réelle', app.dataframe[-1].value.columns.tolist() + app.dataframe[-2].value.columns.tolist())
        for key in ['c45', 'cart']:
            next(s for s in app.selectbox if s.label == 'Modèle à examiner').set_value(key).run()
            self.assertEqual(len(app.exception), 0)
        next(b for b in app.button if b.label == 'Lancer la validation croisée').click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertIn('cv_result', app.session_state)

    def test_confusion_matrix_follows_selected_model(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'), default_timeout=60).run()
        next(b for b in app.button if b.label == 'Classification').click().run()
        next(b for b in app.button if b.label == 'Entraîner les modèles').click().run()

        def matrix_html():
            return next(h.proto.body for h in app.get('html') if '<table' in h.proto.body)

        knn = matrix_html()
        self.assertEqual(len(app.get('graphviz_chart')), 0)
        next(s for s in app.selectbox if s.label == 'Modèle à examiner').set_value('c45').run()
        self.assertNotEqual(matrix_html(), knn)
        self.assertIn('>7</td>', matrix_html())
        self.assertEqual(len(app.get('graphviz_chart')), 1)
        self.assertNotIn('-0.000', app.get('graphviz_chart')[0].proto.spec)
        next(s for s in app.selectbox if s.label == 'Modèle à examiner').set_value('bayes').run()
        self.assertEqual(len(app.get('graphviz_chart')), 0)

    def test_roc_curves_for_each_model_and_comparison(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'), default_timeout=60).run()
        next(b for b in app.button if b.label == 'Classification').click().run()
        next(b for b in app.button if b.label == 'Entraîner les modèles').click().run()
        self.assertEqual(len(app.exception), 0)
        # comparaison : barres + ROC de tous les modèles ; modèle choisi : ROC par classe
        charts = app.get('arrow_vega_lite_chart')
        self.assertGreaterEqual(len(charts), 3)
        before = [c.proto.data.SerializeToString() for c in charts]
        next(s for s in app.selectbox if s.label == 'Modèle à examiner').set_value('c45').run()
        self.assertEqual(len(app.exception), 0)
        after = [c.proto.data.SerializeToString() for c in app.get('arrow_vega_lite_chart')]
        self.assertEqual(len(after), len(before))
        self.assertNotEqual(after, before)  # la courbe ROC par classe change avec le modèle choisi
