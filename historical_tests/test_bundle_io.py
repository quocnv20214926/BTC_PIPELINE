"""Bundle without pickle: written/read as a zip (meta.json + history.npz + XGBoost JSON files + ONNX + numeric arrays of the preprocessor).
- A preprocessor rebuilt from the arrays gives results IDENTICAL to the original.
- Real bundle: the zip version forecasts exactly like the joblib version; no pickle is read when loading the zip; load_bundle can still read the old joblib."""
import io
import json
import sys
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'model_training'))

BUNDLE = ROOT / 'artifacts' / '1h_strategy_v2' / 'models_final.joblib'


class PrepRoundtrip(unittest.TestCase):
    def test_prep_arrays_roundtrip_is_exact(self):
        import nn_models
        rng = np.random.default_rng(1)
        X = rng.normal(size=(500, 6)) * [1, 10, 100, 1, 5, 2]
        X[rng.random(X.shape) < 0.05] = np.nan
        prep = nn_models.Prep().fit(X)
        back = nn_models.prep_from_arrays(nn_models.prep_to_arrays(prep))
        Y = rng.normal(size=(40, 6)) * 20
        Y[3, 2] = np.nan
        np.testing.assert_array_equal(prep.transform(Y), back.transform(Y))

    def test_prep_arrays_are_plain_numpy(self):
        import nn_models
        prep = nn_models.Prep().fit(np.random.default_rng(2).normal(size=(100, 3)))
        for v in nn_models.prep_to_arrays(prep).values():
            self.assertIsInstance(v, np.ndarray)
            self.assertNotEqual(v.dtype, object)


class SyntheticBundle(unittest.TestCase):
    def test_write_read_preserves_structure(self):
        import bundle_io
        raw = {'format': 'portable-v2', 'strategy': 's', 'config': {'a': 1, 'seeds': (1, 2), 'x': {'y': [1, 2]}},
               'models': [{'seed': 1, 'touch_json': b'{"t":1}', 'touch_best': 7, 'T_touch': 1.25, 'dir_json': b'{"d":2}',
                           'dir_best': 9, 'nn': {}}],
               'direction_blend': {'xgb': 0.5}, 'touch_names': ['a', 'b'], 'dir_names': ['c'], 'trained_quarter': '2026Q4',
               'history': __import__('pandas').DataFrame({'t_ns': np.array([1, 2], np.int64), 'p_touch': [0.1, 0.2], 'p_up': [0.6, 0.4]}),
               'data_end_ns': 123}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'b.zip'
            bundle_io.write_bundle(raw, p)
            self.assertTrue(zipfile.is_zipfile(p))
            back = bundle_io.read_bundle(p)
        self.assertEqual(back['models'][0]['touch_json'], b'{"t":1}')
        self.assertEqual(back['models'][0]['dir_best'], 9)
        self.assertEqual(back['trained_quarter'], '2026Q4')
        self.assertEqual(list(back['history'].columns), ['t_ns', 'p_touch', 'p_up'])
        self.assertEqual(back['history'].t_ns.dtype, np.int64)
        np.testing.assert_array_equal(back['history'].p_up.to_numpy(), [0.6, 0.4])
        self.assertEqual(json.loads(json.dumps(back['config']))['a'], 1)

    def test_is_bundle_zip_detects_formats(self):
        import bundle_io
        with tempfile.TemporaryDirectory() as d:
            z, j = Path(d) / 'a.zip', Path(d) / 'a.joblib'
            with zipfile.ZipFile(z, 'w') as f:
                f.writestr('meta.json', '{}')
            j.write_bytes(b'\x80\x04junk')
            self.assertTrue(bundle_io.is_zip_bundle(z))
            self.assertFalse(bundle_io.is_zip_bundle(j))


@unittest.skipUnless(BUNDLE.exists(), 'v2 bundle missing')
class RealBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.filterwarnings('ignore')
        import joblib
        import bundle_io
        import strategy_h1 as st
        cls.st, cls.bio = st, bundle_io
        cls.tmp = tempfile.TemporaryDirectory()
        cls.zip = Path(cls.tmp.name) / 'models_final.zip'
        bundle_io.write_bundle(joblib.load(BUNDLE), cls.zip)
        cls.old = st.load_bundle(BUNDLE)
        cls.new = st.load_bundle(cls.zip)
        rng = np.random.default_rng(0)
        n = 300
        cls.xt = rng.normal(size=(n, len(cls.old['touch_names'])))
        cls.xd = rng.normal(size=(n, len(cls.old['dir_names'])))
        cls.ts = (np.arange(n, dtype=np.int64) * 3_600_000_000_000)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_predictions_identical_to_joblib_bundle(self):
        a = self.st.predict_bundle(self.old, self.xt, self.xd, self.ts)
        b = self.st.predict_bundle(self.new, self.xt, self.xd, self.ts)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])

    def test_metadata_and_history_identical(self):
        for k in ('trained_quarter', 'data_end_ns', 'touch_names', 'dir_names', 'direction_blend', 'strategy'):
            self.assertEqual(self.old[k], self.new[k], k)
        self.assertEqual(self.old['config'], self.new['config'])
        self.assertTrue(self.old['history'].reset_index(drop=True).equals(self.new['history'].reset_index(drop=True)))

    def test_zip_has_no_pickle_and_loader_never_unpickles(self):
        with zipfile.ZipFile(self.zip) as z:
            names = z.namelist()
            self.assertIn('meta.json', names)
            self.assertFalse([n for n in names if n.endswith(('.pkl', '.pickle', '.joblib'))])
            for n in names:
                if n.endswith('.npz'):
                    np.load(io.BytesIO(z.read(n)), allow_pickle=False).files      # allow_pickle not needed
        with mock.patch('joblib.load', side_effect=AssertionError('joblib.load was called while loading the zip')), \
                mock.patch('pickle.loads', side_effect=AssertionError('pickle.loads')):
            self.st.load_bundle(self.zip)

    def test_legacy_joblib_still_loads(self):
        self.assertEqual(self.old['format'], 'portable-v2')
