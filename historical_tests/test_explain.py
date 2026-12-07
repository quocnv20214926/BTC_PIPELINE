"""Tests for the feature explanation (strategy_h1.explain_contrib): explanation only, it must never change the signal.

Uses the real bundle (artifacts/1h_strategy_v2/models_final.joblib) with random inputs; skipped if the bundle is missing.
"""

import json
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'model_training'))

BUNDLE = ROOT / 'artifacts' / '1h_strategy_v2' / 'models_final.zip'
if not BUNDLE.exists():
    BUNDLE = BUNDLE.with_suffix('.joblib')


@unittest.skipUnless(BUNDLE.exists(), 'v2 bundle missing')
class ExplainContribTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.filterwarnings('ignore')
        import strategy_h1 as st
        cls.st = st
        cls.bundle = st.load_bundle(BUNDLE)
        rng = np.random.default_rng(0)
        cls.xt = rng.normal(size=(2, len(cls.bundle['touch_names'])))
        cls.xd = rng.normal(size=(2, len(cls.bundle['dir_names'])))

    def one_seed(self):
        return {**self.bundle, 'models': [self.bundle['models'][0]]}

    def test_touch_sum_is_the_model_logit(self):
        """With one seed: sigmoid(sum of contributions + bias) must equal the raw XGBoost probability."""
        import modelv2 as mv2
        e = self.st.explain_contrib(self.one_seed(), self.xt, self.xd)
        raw = float(mv2.raw_proba(self.bundle['models'][0]['touch'], self.xt[-1:])[0])
        self.assertAlmostEqual(1.0 / (1.0 + np.exp(-e['touch']['total'])), raw, places=5)

    def test_direction_sum_is_log_odds_up_vs_down(self):
        """With one seed: the sum of direction contributions = log(P(up first) / P(down first)) of the 3-class model."""
        model, best = self.bundle['models'][0]['direction']
        e = self.st.explain_contrib(self.one_seed(), self.xt, self.xd)
        pr = model.predict_proba(self.xd[-1:].astype(np.float32), iteration_range=(0, best))[0]
        self.assertEqual(len(pr), 3)
        self.assertAlmostEqual(e['direction']['total'], float(np.log(pr[1] / pr[2])), places=4)

    def test_top_features_sorted_by_abs_contribution_and_topk(self):
        e = self.st.explain_contrib(self.bundle, self.xt, self.xd, topk=4)
        for part in ('touch', 'direction'):
            c = [abs(f['contrib']) for f in e[part]['top']]
            self.assertEqual(len(c), 4)
            self.assertEqual(c, sorted(c, reverse=True))
        names = set(self.bundle['touch_names'])
        self.assertTrue(all(f['feature'] in names for f in e['touch']['top']))

    def test_nan_feature_gives_valid_json(self):
        """Positioning data may be missing (NaN): the result must be storable in jsonb (no NaN)."""
        xd = self.xd.copy()
        xd[-1, :] = np.nan
        e = self.st.explain_contrib(self.bundle, self.xt, xd)
        json.dumps(e, allow_nan=False)

    def test_uses_only_last_row(self):
        a = self.st.explain_contrib(self.bundle, self.xt, self.xd)
        b = self.st.explain_contrib(self.bundle, self.xt[-1:], self.xd[-1:])
        self.assertEqual(a['touch']['top'], b['touch']['top'])
        self.assertEqual(a['direction']['top'], b['direction']['top'])


if __name__ == '__main__':
    unittest.main()
