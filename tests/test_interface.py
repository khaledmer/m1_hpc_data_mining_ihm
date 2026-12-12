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
