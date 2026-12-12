import unittest
from io import BytesIO
from pathlib import Path
from importlib.util import find_spec

import numpy as np
import pandas as pd
from openpyxl import Workbook

from atelier.data import (DataError, correct_types, default_target, describe_variables, index_columns, load_dataset,
                          outlier_summary)
from atelier.preprocessing import Recipe


class ImportAndInspectionTests(unittest.TestCase):
    def test_csv_french_decimal_encoding_quotes_and_missing(self):
        data = 'mesure;type;classe\r\n1,25;"grand;bleu";A\r\n?;été;B\r\n'.encode('cp1252')
        frame = load_dataset('Table.CSV', data)
        self.assertEqual(frame.loc[0, 'mesure'], 1.25)
        self.assertTrue(pd.isna(frame.loc[1, 'mesure']))
        self.assertEqual(frame.loc[0, 'type'], 'grand;bleu')
        self.assertEqual(frame.loc[1, 'type'], 'été')
        self.assertEqual(default_target(frame), 'classe')

    def test_xlsx_single_sheet_and_reject_multiple(self):
        book = Workbook()
        book.active.append(['mesure', 'classe'])
        book.active.append([2.5, 'A'])
        file = BytesIO()
        book.save(file)
        self.assertEqual(load_dataset('exemple.xlsx', file.getvalue()).iloc[0].tolist(), [2.5, 'A'])
        book.create_sheet('Autre')
        file = BytesIO()
        book.save(file)
        with self.assertRaisesRegex(DataError, '2 feuilles'):
            load_dataset('exemple.xlsx', file.getvalue())

    @unittest.skipUnless(find_spec('xlrd'), 'Le lecteur xlrd est requis pour Excel 97–2003.')
    def test_xls(self):
        content = Path(__file__).with_name('fixtures').joinpath('mono.xls').read_bytes()
        frame = load_dataset('table.xls', content)
        self.assertEqual(frame['mesure'].tolist(), [2.5, 3.5])

    def test_dense_and_sparse_arff_preserve_declared_categories(self):
        source = b'''% commentaire\n@relation 'exemple'\n@attribute 'x test' real\n@attribute code {1,2}\n@attribute texte string\n@data\n1.5,2,'a,b%z' % commentaire\n{0 3, 2 "a,b"}\n?,?,'?'\n'''
        result = load_dataset('test.arff', source)
        self.assertEqual(result.iloc[0].tolist(), [1.5, '2', 'a,b%z'])
        self.assertEqual(result.iloc[1].tolist(), [3., '1', 'a,b'])
        self.assertTrue(pd.isna(result.iloc[2, 1]))
        self.assertEqual(result.iloc[2, 2], '?')

    def test_invalid_files_are_actionable(self):
        for name, content in [('a.csv', b'a,a\n1,2'), ('a.csv', b'a;b\n1;2;3'), ('a.xlsx', b'bad'),
                              ('a.arff', b'@relation a\n@attribute x numeric\n@data\nx'), ('a.txt', b'abc')]:
            with self.subTest(name=name, content=content), self.assertRaises(DataError):
                load_dataset(name, content)

    def test_quantitative_list_can_correct_codes_and_decimal_strings(self):
        frame = load_dataset('housing.csv', b'RM,CHAS,MEDV\n6.2,1,18\n3,0,24')
        self.assertEqual(default_target(frame), 'CHAS')
        self.assertEqual(frame.select_dtypes('number').columns.tolist(), ['RM', 'MEDV'])
        explicit = correct_types(frame, ['RM', 'CHAS'])
        self.assertEqual(explicit.select_dtypes('number').columns.tolist(), ['RM', 'CHAS'])
        self.assertEqual(explicit['MEDV'].tolist(), ['18', '24'])
        with self.assertRaises(DataError):
            correct_types(pd.DataFrame({'x': ['1,2', 'abc']}), ['x'])

    def test_statistics_given_missing_and_outlier(self):
        df = pd.DataFrame({'x': [1., 2., 3., 4., 100., np.nan], 'cat': ['a', 'a', 'b', 'b', 'b', None]})
        stats = describe_variables(df).set_index('Variable')
        self.assertEqual(stats.loc['x', ['Non nulles','Q1','Médiane','Q3','Manquantes']].tolist(), [5,2,3,4,1])
        self.assertEqual(stats.loc['cat', ['Distinctes','Mode','Fréquence du mode']].tolist(), [2,'b',3])
        self.assertEqual(outlier_summary(df, ['x'])['Hors bornes'].tolist(), [1])


class ImportRepairTests(unittest.TestCase):
    def test_quoted_numbers_index_column_and_continuous_target(self):
        data = b'Unnamed: 0,price,area,furnishing\n0,10.5,"""7420""",furnished\n1,9.0,"""8960""",unfurnished\n' \
               b'2,8.0,"""9960""",furnished\n3,7.5,"""7500""",unfurnished\n'
        frame = load_dataset('housing.csv', data)
        # La colonne d'index reste visible : c'est l'application qui la détecte et l'écarte.
        self.assertEqual(frame.columns.tolist(), ['Unnamed: 0', 'price', 'area', 'furnishing'])
        self.assertEqual(index_columns(frame), ['Unnamed: 0'])
        self.assertEqual(Recipe.default(frame, 'furnishing').features, ('price', 'area'))
        self.assertEqual(frame['area'].tolist(), [7420., 8960., 9960., 7500.])
        self.assertEqual(correct_types(pd.DataFrame({'x': ['"1,5"', "'2'"]}), ['x'])['x'].tolist(), [1.5, 2.])

    def test_pandas_index_and_trailing_separator(self):
        self.assertEqual(load_dataset('a.csv', b',x,y\n0,1,a\n1,2,b\n').columns.tolist(), ['Unnamed: 0', 'x', 'y'])
        self.assertEqual(load_dataset('a.csv', b'x,y,\n1,a,\n2,b,\n').columns.tolist(), ['x', 'y'])

    def test_categorical_target_preferred_over_continuous_last_column(self):
        frame = pd.DataFrame({'kind': ['a', 'b'] * 15, 'price': np.arange(30, dtype=float)})
        self.assertEqual(default_target(frame), 'kind')
