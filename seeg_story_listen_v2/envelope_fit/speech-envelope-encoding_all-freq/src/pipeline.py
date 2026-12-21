"""Run the study from converted recordings or resume an interrupted stage."""

import argparse
import fcntl
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from config import (
    BAND,
    CACHE,
    FEAT,
    HOME,
    HZ,
    LABEL,
    MODEL_ROOT,
    OUT,
    PROJECT,
    RESULTS,
    REVIEW,
    ROOT,
    SEED,
    SUBBANDS,
    TEXTGRIDS,
    V2,
)

from . import (
    acoustic_features,
    basis,
    preprocessing,
    speech_models,
    statistics,
    trf_encoding,
)


def audit():
    from .coverage_plot import plot

    table = acoustic_features.prepare()
    pairs = preprocessing.audit(table)
    plot(pd.read_csv(V2 / "contacts.csv", keep_default_na=False), pairs, OUT / "anatomical_coverage")


def fingerprints(archive):
    """Record the methods and input locations for this band. Raw data stay in place."""
    files = [PROJECT / "config.py", *sorted((PROJECT / "src").glob("*.py"))]
    files.extend([ROOT / "event_stimuli.csv", FEAT / "clips.csv"])
    files.extend(
        p
        for p in (
            HOME / "recordings.csv",
            HOME / "channel_map.csv",
            HOME / "exclude_contacts.csv",
            HOME / "phones.npz",
            FEAT / "analysis_10hz/natural_stories.npz",
        )
        if p.exists()
    )
    if not (HOME / "phones.npz").is_file():
        files.extend(sorted(TEXTGRIDS.glob("*.TextGrid")))
    if archive:
        files += [archive / f"results_v{v}" / "layer_scores.csv" for v in (2, 4)]
    return {
        "band": BAND,
        "passbands_hz": [list(pair) for pair in SUBBANDS],
        "feature_hz": HZ,
        "seed": SEED,
        "python": sys.version.split()[0],
        "packages": {name: version(name) for name in ["numpy", "pandas", "scipy", "matplotlib", "h5py"]},
        "inputs": dict(
            raw=str(ROOT),
            review=str(REVIEW),
            annotations=str(TEXTGRIDS),
            features=str(FEAT),
            tables=str(HOME),
            models=str(MODEL_ROOT),
            scores=str(archive) if archive else None,
        ),
        "sha256": {
            str(p.relative_to(PROJECT)) if p.is_relative_to(PROJECT) else str(p): speech_models.sha(p)
            for p in files
        },
    }


def run(mode):
    archive = os.environ.get("STORY_SCORES")
    archive = Path(archive).resolve() if archive else None
    if archive and mode == "extract":
        raise ValueError("Unset STORY_SCORES to extract new activations.")
    manifest = RESULTS / "manifest.json"
    current = fingerprints(archive)
    if manifest.exists() and json.loads(manifest.read_text()) != current:
        raise RuntimeError(
            "Program, environment or input locations changed. Choose a fresh STORY_OUTPUT root."
        )
    if not manifest.exists():
        if any(p.name != ".lock" and not p.name.startswith(".") for p in RESULTS.iterdir()):
            raise RuntimeError(
                "The output directory contains unrecognized files. Choose a fresh STORY_OUTPUT."
            )
        manifest.write_text(json.dumps(current, indent=2) + "\n")
    for path in (V2 / "cache", CACHE, OUT):
        path.mkdir(parents=True, exist_ok=True)
    print(LABEL, sys.executable, RESULTS, flush=True)

    def stage(name, fn, force=False):
        status = RESULTS / (name + ".status")
        if not force and status.exists() and status.read_text().strip() == "COMPLETE":
            print("Reusing completed stage", name, flush=True)
            return
        print("Starting", name, flush=True)
        status.write_text("RUNNING\n")
        try:
            fn()
        except BaseException:
            status.write_text("FAILED\n")
            raise
        status.write_text("COMPLETE\n")
        print("COMPLETE", name, flush=True)

    if mode == "figures":
        if (
            not (RESULTS / "statistics.status").is_file()
            or (RESULTS / "statistics.status").read_text().strip() != "COMPLETE"
        ):
            raise RuntimeError("Complete the statistics stage before redrawing figures.")
    else:
        stage("audit", audit)
        if archive:
            stage("scores", lambda: speech_models.reuse_scores(archive))
        if mode == "audit":
            return
        if mode in ("all", "extract") and not archive:
            stage("extract", lambda: speech_models.extract_models(os.getenv("STORY_DEVICE", "cpu")))
            if mode == "extract":
                return
            stage("scores", speech_models.probe_models)
        stage("preprocessing", preprocessing.preprocess)
        stage("basis", basis.main)
        stage("prediction", trf_encoding.neural)
        if mode == "neural":
            return
        stage("statistics", statistics.analyze)
    from . import figures

    stage("report", figures.main, force=mode == "figures")
    n = int(pd.read_csv(OUT / "cohorts.csv").n.iloc[0])
    print(f"COMPLETE {BAND} | {n} prediction listeners | {OUT}", flush=True)
    if n < 2:
        print(
            "Insufficient coverage for group prediction. Only QC, network and available basis results saved."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", nargs="?", choices=["audit", "extract", "neural", "all", "figures"], default="all"
    )
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as ex:
            raise RuntimeError(f"Another job is writing {RESULTS}") from ex
        run(args.mode)


if __name__ == "__main__":
    main()
