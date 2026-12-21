"""Scientific invariants that do not require study recordings or checkpoints."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
from config import BANDS, HZ, LAGS, SUBJECTS
from examples.synthetic import simulate
from src.acoustic_features import analysis_mask, basis, phone_features, rises
from src.preprocessing import band_amplitude, segments, wav_bounds
from src.statistics import cluster_test, describe, holm
from src.trf_encoding import EFFECTS, MODELS, moments, score, shifted_r2, shifted_terms


class Inputs(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(set(SUBJECTS)), 18)
        seg = SimpleNamespace(attrs={"nk_start_stamp": "001"}, story_blocks=list(range(12)))

        class Segment:
            attrs = seg.attrs

            def __getitem__(self, k):
                return getattr(seg, k)

        h = {"recording": {"segment_001": Segment()}}
        mock = SimpleNamespace(
            attrs={"subject": "sub011", "trigger_qc_pass": True, "missing_story_blocks": [13, 14]},
            filename="example",
            values=h.values,
        )
        self.assertEqual(len(segments(mock)), 1)
        mock.attrs["subject"] = "sub001"
        with self.assertRaises(ValueError):
            segments(mock)

    def test_alignment_and_controls(self):
        r = SimpleNamespace(
            native_frames=500,
            wav_duration_s=10,
            leading_silence_s=1.5,
            content_end_wav_s=8,
            material_role="natural_story",
        )
        self.assertEqual(wav_bounds(5000, 500, r), (8.5, 18.5))
        np.testing.assert_array_equal(np.flatnonzero(analysis_mask(r)), np.arange(75, 400))
        r.material_role = "control"
        self.assertFalse(analysis_mask(r).any())

    def test_rises(self):
        amplitude = np.array([[2.0, 1.0], [1.0, 1.0], [1.0, 3.0], [0.0, 0.0]])
        g, l, flux = rises(amplitude)
        self.assertTrue(np.isnan(g[:2]).all())
        np.testing.assert_allclose(g[2:], [1, 0])
        np.testing.assert_allclose(l[2:], [2, 0])
        np.testing.assert_allclose(flux[2:], np.sqrt([5, 2]))

    def test_annotation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.TextGrid"
            path.write_text(
                'name = "phones"\nxmin = 0\nxmax = 0.04\ntext = "sil"\nxmin = 0.04\nxmax = 0.1\ntext = "p"'
            )
            p = phone_features(path, np.arange(5) / HZ)
            np.testing.assert_array_equal(p, [[0, 0], [0, 0], [1, 1], [0, 1], [0, 1]])

    def test_carriers(self):
        if "high_gamma" in BANDS:
            self.assertEqual(list(BANDS), ["high_gamma"])
            self.assertEqual(BANDS["high_gamma"], tuple((k, k + 10) for k in range(70, 150, 10)))
        else:
            self.assertEqual(list(BANDS), ["delta", "theta", "alpha", "beta", "gamma"])
            edges = [pair for band in BANDS.values() for pair in band]
            self.assertEqual(edges[0][0], 1)
            self.assertTrue(all(0 < a < b <= 70 for a, b in edges))
            self.assertTrue(all(a[1] == b[0] for a, b in zip(edges, edges[1:])))
        self.assertGreater(simulate(), 0.95)

    def test_flat_is_masked(self):
        raw = np.full((3000, 1, 2), 32768, dtype="uint16")
        self.assertTrue(np.isnan(band_amplitude(raw, 500, np.arange(0, 3000, 10))).all())


class Estimation(unittest.TestCase):
    def test_lags_and_models(self):
        lag, h = basis()
        self.assertEqual(h.shape, (21, 5))
        np.testing.assert_allclose(h.sum(0), 1)
        self.assertEqual((lag.min(), lag.max()), (0, 20))
        self.assertEqual((LAGS.min(), LAGS.max()), (-5, 25))
        self.assertEqual(MODELS, dict(M1="M", M2="ME", M3="MEG", M4="MEL"))
        self.assertEqual(EFFECTS["L-G"], ("M4", "M3"))

    def test_prediction_and_additive_terms(self):
        rng = np.random.default_rng(92)
        x = np.c_[np.ones(400), rng.normal(size=(400, 2 * len(LAGS)))]
        w = rng.normal(size=(x.shape[1], 1))
        y = 7 - 2 * (x @ w) + rng.normal(size=(400, 1))
        expected = np.corrcoef(y[:, 0], (x @ w)[:, 0])[0, 1] ** 2
        self.assertAlmostEqual(score(moments(x, y), w), expected)
        self.assertAlmostEqual(score(moments(x, y), w, by_lag=True).sum(), expected)

    def test_shift_matches_direct_rolling(self):
        rng = np.random.default_rng(9)
        y, p = rng.normal(size=(2, 501))
        y[11:51] = np.nan
        ok = np.isfinite(y)
        offsets = np.array([0, 10, 123, 373])
        actual = shifted_r2(shifted_terms(y, p, offsets))
        expected = [np.corrcoef(y[ok], np.roll(p, k)[ok])[0, 1] ** 2 for k in offsets]
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)

    def test_held_out_family_cannot_change_eligibility(self):
        from src.trf_encoding import screen

        rng = np.random.default_rng(93)
        data, ys, offsets = {}, {}, {}
        for k in range(6):
            e = rng.normal(size=600)
            data[k] = (k, np.arange(len(e)), e[:, None])
            ys[k] = (np.roll(e, 4) + 0.05 * rng.normal(size=len(e)))[:, None]
            offsets[k] = np.r_[0, rng.integers(100, 500, 199)]
        cols = {"E": np.zeros(len(LAGS), dtype=int)}
        _, p, q = screen(data, ys, cols, offsets)
        ys[0][:] = np.nan
        _, changed, changed_q = screen(data, ys, cols, offsets)
        self.assertLess(q[0, 0], 0.05)
        self.assertEqual(p[0, 0], changed[0, 0])
        self.assertEqual(q[0, 0], changed_q[0, 0])

    def test_sign_flips_and_adjustment(self):
        self.assertTrue(np.isnan(describe(np.arange(1, 6))["p"]))
        self.assertEqual(describe(np.arange(1, 7))["p"], 2 / 64)
        values = pd.DataFrame({"p": [0.01, 0.03, 0.9, np.nan], "n": [6, 6, 7, 5]})
        result = holm(values, "family")
        np.testing.assert_allclose(result.p_holm, [0.03, 0.06, 0.9, np.nan], equal_nan=True)
        x = pd.DataFrame(1 + np.random.default_rng(2).normal(0, 0.05, (6, 4)), columns=[0, 20, 40, 60])
        _, c = cluster_test({("ALL", "E"): x}, x.columns)
        self.assertEqual(c.p_fwer.iloc[0], 2 / 64)
        self.assertEqual(c.samples.iloc[0], 4)


if __name__ == "__main__":
    unittest.main()
