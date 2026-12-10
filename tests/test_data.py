import unittest
from io import BytesIO
from pathlib import Path
from importlib.util import find_spec

import numpy as np
import pandas as pd
from openpyxl import Workbook

from atelier.data import DataError, correct_types, default_target, describe_variables, load_dataset, outlier_summary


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
