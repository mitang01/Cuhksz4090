"""A deterministic data-free check of modulation recovery and held-out scoring."""

import numpy as np
from config import HZ, LABEL, SUBBANDS
from src.preprocessing import band_amplitude
from src.trf_encoding import fit, moments, score


def simulate(fs=500):
    """Modulate carriers in the configured band and inject independent recording noise."""
    rng = np.random.default_rng(913)
    t = np.arange(60 * fs) / fs
    envelope = 0.35 * np.sin(2 * np.pi * 0.37 * t) + 0.15 * np.sin(2 * np.pi * 0.19 * t)
    carriers = sum(np.sin(np.pi * (lo + hi) * t + rng.uniform(0, 2 * np.pi)) for lo, hi in SUBBANDS)
    raw = rng.normal(32768, 4, (len(t), 1, 2))
    raw[:, 0, 0] += 260 * np.exp(envelope) * carriers
    samples = np.arange(4 * fs, len(t) - 4 * fs, fs // HZ)
    y = band_amplitude(np.rint(raw).astype("uint16"), fs, samples)[:, 0]
    ok = np.isfinite(y)
    x = np.column_stack([np.ones(ok.sum()), envelope[samples][ok]])
    y = y[ok, None]
    train = np.arange(len(y)) < len(y) // 2
    w = fit(moments(x[train], y[train]), 0.001)
    return score(moments(x[~train], y[~train]), w)


if __name__ == "__main__":
    print(f"Synthetic example | {LABEL} | held-out modulation r² = {simulate():.4f}")
