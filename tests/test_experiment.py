import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from atelier.data import DataError, load_dataset
from atelier.experiment import TrainOptions, evaluate, stratified_split, train_models
from atelier.models import DecisionTree
from atelier.preprocessing import Processor, Recipe, clean_rows, preview
from atelier.workspace import Workspace


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'donnees' / 'iris.csv'
        cls.iris = load_dataset(path.name, path.read_bytes())

    def test_reference_encoding_rechecks_duplicates_after_imputation(self):
        df = pd.DataFrame({'x': [1., np.nan, 2., 8.], 'cat': ['a','a','a','b'], 'y': ['A','A','A','B']})
        cfg = replace(Recipe.default(df, 'y'), scaling='none')
        prepared = preview(df, cfg)
        self.assertEqual(prepared.columns.tolist(), ['x', 'cat = b', 'y'])
        self.assertEqual(prepared.x.tolist(), [1, 2, 8])
        self.assertEqual(prepared.duplicated().sum(), 0)
        self.assertEqual(prepared.isna().sum().sum(), 0)

    def test_iqr_and_scaling_use_only_selected_columns(self):
        df = pd.DataFrame({'x': [1.,2,3,4,100], 'constant': [7.]*5, 'flag': ['0','1','0','1','1'], 'y': list('aabab')})
        cfg = replace(Recipe.default(df,'y'), scaling='minmax', clip=True, scale_columns=('x',), clip_columns=('x',))
        x, y = clean_rows(df, cfg)
        proc, imp, _ = Processor.fit(x, y, cfg)
        self.assertEqual(proc.numeric['x'].upper, 7)
        result = proc.encode(proc.transform_imputed(imp))
        self.assertEqual(result.x.tolist(), [0, 1/6, 2/6, .5, 1])
        self.assertEqual(set(result.constant), {7})
        self.assertEqual(set(result['flag = 1']), {0,1})
        constant = preview(df, replace(cfg, scale_columns=None))
        self.assertTrue((constant.constant == 0).all())

    def test_optional_encoding_keeps_preview_nominal_and_knn_numeric(self):
        df = pd.DataFrame({'couleur': ['vert', 'bleu'] * 4, 'y': ['A', 'B'] * 4})
        cfg = replace(Recipe.default(df, 'y'), encoding='native', deduplicate=False)
        self.assertEqual(preview(df, cfg)['couleur'].tolist(), df['couleur'].tolist())
        run = train_models(df, cfg, TrainOptions(k=1))
        for key in run.models:
            self.assertEqual(run.predict(key, {'couleur': 'vert'})[0], 'A')

    def test_stratification_alignment_seed_and_rare_class(self):
        labels = pd.Series(['a']*75 + ['b']*23 + ['c']*2)
        train, test = stratified_split(labels, 20, 73)
        self.assertEqual((len(train),len(test)),(80,20))
        self.assertFalse(set(train) & set(test))
        self.assertEqual(set(labels.iloc[train]),set(labels.iloc[test]))
        np.testing.assert_array_equal(test, stratified_split(labels,20,73)[1])
        with self.assertRaisesRegex(DataError,'rares'):
            stratified_split(pd.Series(['a','a','b']),20,73)

    def test_training_transforms_never_see_test_values_or_categories(self):
        df = pd.DataFrame({'x': np.arange(30,dtype=float), 'cat':['a','b']*15, 'y':['A','B']*15})
        cfg = replace(Recipe.default(df,'y'),deduplicate=False)
        options = TrainOptions(k=3)
        first = train_models(df,cfg,options)
        modified = df.copy()
        modified.loc[list(first.test_indices),'x'] = 100000.
        modified.loc[list(first.test_indices),'cat'] = 'inédite'
        second = train_models(modified,cfg,options)
        self.assertEqual(first.train_indices,second.train_indices)
        self.assertEqual(first.processor.numeric,second.processor.numeric)
        self.assertEqual(first.processor.levels,second.processor.levels)
        self.assertNotIn('inédite',second.processor.levels['cat'])
        for name in second.models:
            label, scores = second.predict(name, {'x':None,'cat':'inédite'})
            self.assertIn(label, ['A', 'B'])
            self.assertAlmostEqual(scores.sum(), 1)

    def test_c45_gain_ratio_favors_signal_over_identifier_and_splits_nominal(self):
        labels = np.tile([0,1,2],6)
        frame = pd.DataFrame({'id':[f'id{i}' for i in range(18)], 'signal': np.tile(['A','B','C'],6)})
        tree = DecisionTree('c45',6)
        tree.fit(frame,labels,3)
        self.assertEqual(tree.names[tree.root.split.column], 'signal')
        self.assertIsNone(tree.root.split.threshold)
        self.assertEqual(set(tree.root.children),{'A','B','C'})
        np.testing.assert_array_equal(tree.predict_proba(frame).argmax(axis=1),labels)
        np.testing.assert_allclose(tree.predict_proba(pd.DataFrame([{'id':'new','signal':'D'}])),[[1/3]*3])

    def test_numeric_tree_threshold_and_cart_gini(self):
        frame = pd.DataFrame({'x':[-1.,0.,1.,4.,5.,6.]})
        labels = np.array([0,0,0,1,1,1])
        for method in ['cart','c45']:
            tree = DecisionTree(method, 1, False)
            tree.fit(frame, labels, 2)
            self.assertEqual(tree.root.split.threshold,2.5)
            self.assertAlmostEqual(tree.root.split.gain, .5 if method=='cart' else 1.)
            np.testing.assert_array_equal(tree.predict_proba(frame).argmax(axis=1),labels)

    def test_metrics_use_real_rows_and_predicted_columns(self):
        result=evaluate([0,0,0,1,1,1],[0,1,0,1,1,1],['A','B'])
        self.assertEqual(result.matrix.tolist(),[[2,1],[0,3]])
        self.assertAlmostEqual(result.summary['Exactitude'],5/6)
        self.assertAlmostEqual(result.by_class.loc[1,'Précision'],3/4)
        self.assertAlmostEqual(result.by_class.loc[0,'F1'],.8)
        self.assertAlmostEqual(result.by_class.loc[0,'Spécificité'],1.)

    def test_report_example_and_manual_prediction(self):
        work = Workspace.open('iris.csv',self.iris)
        work.apply(work.recipe)
        self.assertEqual(len(work.prepared),147)
        run=train_models(work.frame,work.recipe,TrainOptions())
        self.assertEqual((len(run.train_indices),len(run.test_indices)),(118,29))
        self.assertEqual(run.results['knn'].matrix.tolist(),[[9,0,0],[0,8,2],[0,1,9]])
        sample = dict(zip(work.recipe.features, [5.2, 3.4, 1.45, 0.2]))
        for name in run.models:
            self.assertEqual(run.predict(name,sample)[0],'Setosa')
        work.run = run
        with self.assertRaises(DataError):
            work.apply(replace(work.recipe,features=()))
        self.assertIs(work.run,run)
        work.apply(replace(work.recipe,scaling='none'))
        self.assertIsNone(work.run)
        work.revise(work.frame)
        self.assertIsNone(work.prepared)

    def test_drop_and_invalid_k(self):
        cfg = replace(Recipe.default(self.iris,'Espèce'),missing='drop')
        run=train_models(self.iris,cfg,TrainOptions(algorithms=('knn',)))
        with self.assertRaisesRegex(DataError,'Renseignez'):
            run.predict('knn',dict.fromkeys(cfg.features,None))
        with self.assertRaisesRegex(DataError,'K doit'):
            train_models(self.iris,cfg,TrainOptions(k=1000))


class AddedEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / 'donnees' / 'iris.csv'
        cls.iris = load_dataset(path.name, path.read_bytes())

    def test_auc_error_rate_and_internal_names(self):
        result = evaluate([0, 0, 1, 1], [0, 1, 1, 1], ['A', 'B'], np.array([[.9, .1], [.4, .6], [.35, .65], [.2, .8]]))
        self.assertAlmostEqual(result.summary["Taux d'erreur"], .25)
        self.assertAlmostEqual(result.by_class.loc[1, 'AUC'], 1.)
        self.assertIn('Précision', result.by_class)

    def test_cross_validation_and_tree_text(self):
        from atelier.experiment import cross_validate, stratified_folds
        from atelier.models import tree_lines
        recipe = Recipe.default(self.iris, 'Espèce')
        folds = stratified_folds(pd.Series(['a'] * 10 + ['b'] * 5), 5, 0)
        self.assertEqual(sorted(np.concatenate(folds).tolist()), list(range(15)))
        table = cross_validate(self.iris, recipe, TrainOptions(), 5)
        self.assertEqual(len(table), 20)
        self.assertGreater(table['Exactitude'].mean(), .85)
        run = train_models(self.iris, recipe, TrainOptions(algorithms=('c45', 'cart')))
        from atelier.models import tree_dot, tree_size
        for key in run.models:
            self.assertTrue(any('Setosa' in line for line in tree_lines(run.models[key], run.classes)))
            dot = tree_dot(run.models[key], run.classes)
            self.assertTrue(dot.startswith('digraph'))
            self.assertEqual(dot.count('fillcolor="#d9f99d"'), tree_size(run.models[key])[1])
            self.assertIn('entropy' if key == 'c45' else 'gini', dot)

    def test_knn_tie_goes_to_nearest_neighbour(self):
        from atelier.models import KNearest
        knn = KNearest(2)
        knn.fit(pd.DataFrame({'x': [0., 1.]}), np.array([0, 1]), 2)
        self.assertEqual(knn.predict_proba(pd.DataFrame({'x': [.9]})).argmax(), 1)


class RocTests(unittest.TestCase):
    def test_roc_curve_points_and_area(self):
        from atelier.experiment import roc_curve
        fpr, tpr = roc_curve(np.array([1, 0, 1, 0]), np.array([.9, .8, .7, .6]))
        np.testing.assert_allclose(fpr, [0, 0, .5, .5, 1])
        np.testing.assert_allclose(tpr, [0, .5, .5, 1, 1])
        self.assertIsNone(roc_curve(np.array([1, 1]), np.array([.2, .3])))

    def test_ties_make_one_step_and_area_matches_auc(self):
        from atelier.experiment import roc_curve
        positive = np.array([1, 0, 1, 0, 0])
        scores = np.array([.5, .5, .5, .1, .1])
        fpr, tpr = roc_curve(positive, scores)
        np.testing.assert_allclose(fpr, [0, 1 / 3, 1])
        result = evaluate([0, 1, 0, 1, 1], [0, 0, 0, 1, 1], ['A', 'B'],
                          np.array([[.5, .5], [.5, .5], [.5, .5], [.1, .9], [.1, .9]]))
        area = np.trapezoid(result.roc['A'][1], result.roc['A'][0])
        self.assertAlmostEqual(area, result.by_class.loc[0, 'AUC'])
        self.assertIsNotNone(result.macro_roc)
