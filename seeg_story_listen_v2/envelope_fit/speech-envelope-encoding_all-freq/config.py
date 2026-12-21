"""Study constants. Paths may be supplied as environment variables before launch."""

import os
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent


def directory(key, default):
    return Path(os.environ.get(key, default)).expanduser().resolve()


CLUSTER = Path("/share/home/mitan/Cuhksz4090/seeg_story_listen_v2")
HOME = directory("STORY_INPUT", CLUSTER / "envelope_fit")
ROOT = directory("STORY_ROOT", "/share/workspace3/ieeg/seeg/story_listen_v2")
REVIEW = directory("STORY_REVIEW", "/share/home/mitan/story_listen_v2_review")
FEAT = directory("STORY_FEATURES", CLUSTER / "envelope_mel_features_decode")
MODEL_ROOT = directory("STORY_MODELS", "/share/home/mitan/models")
TEXTGRIDS = directory("STORY_TEXTGRIDS", HOME / "annotations")
BRAIN = PROJECT / "assets" / "brain"
BANDS = {
    "delta": ((1, 4),),
    "theta": ((4, 8),),
    "alpha": ((8, 13),),
    "beta": ((13, 30),),
    "gamma": tuple((lo, lo + 10) for lo in range(30, 70, 10)),
}
BAND = os.environ.get("STORY_BAND", "delta")
if BAND not in BANDS:
    raise ValueError(f"Select one of {list(BANDS)} via STORY_BAND")
SUBBANDS = BANDS[BAND]
LABEL = f"{BAND.replace('_', ' ').capitalize()}  {SUBBANDS[0][0]}–{SUBBANDS[-1][1]} Hz"
RESULTS = directory("STORY_OUTPUT", HOME / "results_all_freq") / BAND
V2 = RESULTS / "basis"
V4 = RESULTS / "prediction"
OUT = RESULTS / "report"
CACHE = V4 / "cache"
SUBJECTS = [f"sub{i:03d}" for i in (1, 2, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 17, 18, 19, 20, 21, 23)]
SEED = 1216
HZ = 50
CENTER_DELAY = 0.038
LAGS = np.arange(-5, 26)
LAYERS = ("HuBERT", "wav2vec2")
