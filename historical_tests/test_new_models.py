"""Pure parts of model_training/exp_new_models.py. Run: python -m unittest historical_tests.test_new_models"""
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model_training"))
import exp_new_models as en  # noqa: E402


class DirectionTables(unittest.TestCase):
    def table(self):
        return pd.DataFrame({"p_touch": [0.3, 0.4], "p_up": [0.6, 0.4], "p_up_s1000": [0.6, 0.4]})

    def test_replace_keeps_touch_and_sets_mean_of_seeds(self):
        Q = en.with_direction(self.table(), {1000: np.array([0.2, 0.8]), 1001: np.array([0.4, 0.6])})
        np.testing.assert_allclose(Q.p_up, [0.3, 0.7], atol=1e-6)
        np.testing.assert_allclose(Q.p_touch, [0.3, 0.4])

    def test_half_blend(self):
        Q = en.half_blend(self.table(), np.array([0.8, 0.2]))
        np.testing.assert_allclose(Q.p_up, [0.7, 0.3], atol=1e-6)


class RawChannels(unittest.TestCase):
    def data(self, n=900):
        rng = np.random.default_rng(0)
        t = pd.date_range("2021-01-01", periods=n, freq="1h", tz="UTC")
        c = 30000 * np.exp(np.cumsum(rng.normal(0, .005, n)))
        o = np.r_[30000, c[:-1]]
        df = pd.DataFrame({"timestamp": t, "open": o, "high": np.maximum(o, c) * 1.001, "low": np.minimum(o, c) * .999,
                           "close": c, "volume": rng.uniform(1, 9, n), "funding_rate": 1e-4})
        df["taker_buy_volume"] = df.volume * .75
        P = pd.DataFrame({"open_time_ms": t.as_unit("ms").asi8 + 55 * 60_000, "oi": np.arange(n) + 1000.0,
                          "top_acct_ls": 1.5, "top_pos_ls": 1.2, "acct_ls": np.exp(np.arange(n) / 1000), "prem_close": 2e-4})
        return df, P

    def test_values_belong_to_their_own_hour(self):
        df, P = self.data()
        R = en.raw_channels(df, P)
        self.assertAlmostEqual(R["taker"].iloc[5], 0.5)
        self.assertAlmostEqual(R["acct_ls"].iloc[5], 5 / 1000)
        self.assertAlmostEqual(R["prem"].iloc[5], 2.0)
        self.assertAlmostEqual(R["ret"].iloc[5], np.log(df.close[5] / df.open[5]))

    def test_past_only(self):
        df, P = self.data()
        full, cut = en.raw_channels(df, P), en.raw_channels(df[:800], P[:800])
        pd.testing.assert_frame_equal(full[:800], cut)

    def test_inputs_of_each_model(self):
        self.assertEqual(en.params_of("xlstm").seq_len, 24)
        self.assertEqual(en.params_of("xlstm_raw"), en.nnm.LSTMParams(seq_len=72))
        self.assertEqual(en.params_of("lstm_raw"), en.nnm.LSTMParams(seq_len=72))


class Rule(unittest.TestCase):
    def test_passes_with_two_better_years_and_no_lower_R(self):
        self.assertTrue(en.passes({2022: .60, 2023: .59, 2024: .55}, {2022: .59, 2023: .58, 2024: .56}, 0.21, 0.21))

    def test_fails_with_one_better_year(self):
        self.assertFalse(en.passes({2022: .60, 2023: .57, 2024: .55}, {2022: .59, 2023: .58, 2024: .56}, 0.30, 0.21))

    def test_fails_with_lower_R(self):
        self.assertFalse(en.passes({2022: .60, 2023: .59, 2024: .57}, {2022: .59, 2023: .58, 2024: .56}, 0.20, 0.21))


class Models(unittest.TestCase):
    def test_xlstm_maps_sequences_to_class_logits(self):
        import torch
        net = en.build_xlstm(d_in=10, n_out=3, p=en.nnm.LSTMParams())
        out = net(torch.randn(4, 24, 11))
        self.assertEqual(tuple(out.shape), (4, 1, 3))

    def test_xlstm_builds_on_a_gpu_machine_without_cuda_toolkit(self):
        # xlstm's sLSTM import looks for CUDA_HOME whenever a GPU is present, even for the plain PyTorch backend
        code = ("import sys, torch; sys.path.insert(0, r'%s'); torch.cuda.is_available = lambda: True; "
                "import exp_new_models as en; en.build_xlstm(10, 3, en.nnm.LSTMParams())") % (
                    Path(__file__).resolve().parents[1] / "model_training")
        env = {k: v for k, v in os.environ.items() if k not in ("CUDA_HOME", "CUDA_PATH")}
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr[-600:])

    def test_tabicl_predicts_in_chunks_and_uses_latest_train_rows(self):
        seen = {}

        class Fake:
            def fit(self, X, y):
                seen["X"] = X

            def predict_proba(self, X):
                seen.setdefault("chunks", []).append(len(X))
                return np.tile([0.2, 0.6, 0.2], (len(X), 1))

        X = np.arange(40, dtype=np.float32).reshape(20, 2)
        y = np.tile([0, 1, 2, 1], 5)
        pr = en.tabicl_proba(Fake(), X, y, train=np.arange(10), window=np.arange(10, 15), max_train=6, chunk=2)
        self.assertEqual(seen["chunks"], [2, 2, 1])
        np.testing.assert_array_equal(seen["X"], X[4:10])
        self.assertEqual(pr.shape, (5, 3))


if __name__ == "__main__":
    unittest.main()
