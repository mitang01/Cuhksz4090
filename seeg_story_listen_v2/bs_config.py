"""Settings shared by all five Slurm stages. Python 3.10+."""
from pathlib import Path
import os
import numpy as np
import pandas as pd

HOME = Path(__file__).resolve().parent
ROOT = Path(os.getenv("STORY_ROOT", "/share/workspace3/ieeg/seeg/story_listen_v2"))
MODELS = Path(os.getenv("STORY_MODELS", "/share/home/mitan/models"))
PROSODY = [HOME / "prosodic_word_depth",
           Path("/share/home/mitan/seeg_story_listen_v2/prosodic_word_depth")]
OUT = Path(os.getenv("BS_OUT", HOME / "boundary_results"))
CACHE, QC, FIT, FIG = [OUT / s for s in ("cache", "qc", "fits", "figures")]
for path in (CACHE, QC, FIT, FIG):
    path.mkdir(parents=True, exist_ok=True)

SUBJECTS = [f"sub{i:03d}" for i in (1,2,4,5,7,8,9,10,11,12,13,14,17,18,19,20,21,23)]
HZ, LINE, N_PC = 50, 50, 20
LAGS = np.arange(-25, 26)
MS = LAGS * 20
PRIMARY = "Temporal_Sup"
MIN_N = 6
SEED = 202701
CONTROLS = {"story17": "speech_localizer", "story18": "acoustic_control"}
FAMILY = {f"chs_story4_pt8_{i}": "chs_story4" for i in (1,2,3)}
FAMILY.update({f"szdt{i}": "szdt" for i in (1,2,3)})
FAMILY.update({f"story{i:02d}": f"story{i:02d}" for i in (1,3,4,6,8,13)})


def check(ok, message):
    if not ok:
        raise ValueError(message)


def status(stage, state=None):
    """Tie cached stages to a successful audit, including each array element."""
    path = QC / (stage + ".status")
    token = (QC / "run_id").read_text().strip()
    if state is not None:
        path.write_text(f"{token} {state}\n")
    else:
        check(path.exists() and path.read_text().strip() == token + " COMPLETE",
              f"Missing or incomplete {stage} for this audit. Inspect the Slurm log.")


def available(sub=None):
    d = pd.read_csv(QC / "clips.csv")
    return d.iloc[:12] if sub == "sub011" else d


def read_events():
    return pd.read_csv(QC / "events.csv", keep_default_na=False)


def mask(row):
    t = np.arange(row.frames) / HZ
    return (t >= max(.5, row.lead)) & (t < min(row.duration - .5, row.duration - row.tail))


def task_subject():
    return SUBJECTS[int(os.environ["SLURM_ARRAY_TASK_ID"])]
