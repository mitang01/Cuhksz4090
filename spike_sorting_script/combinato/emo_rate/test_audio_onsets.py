"""Synthetic checks for the emo_rate audio-onset reader."""

import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import audio_onsets
import plot_candidate_sessions


SR = 30000.0
PULSE = 300


def write_triggers(path, pulses, n_time=9000, n_ch=8):
    """pulses: list of (sample, code). Channel 1 is bit 0."""
    path.parent.mkdir(parents=True, exist_ok=True)
    dig = np.zeros((n_ch, n_time), dtype=np.uint16)
    for sample, code in pulses:
        for bit in range(n_ch):
            if code & (1 << bit):
                dig[bit, sample:sample + PULSE] = 1
    with h5py.File(path, "w") as h5:
        h5.create_dataset("board_dig_in_data", data=dig)
        h5.create_dataset(
            "board_dig_in_channel_names",
            data=np.array(
                [f"DIGITAL-IN-{i:02d}" for i in range(1, n_ch + 1)],
                dtype=h5py.string_dtype(encoding="utf-8"),
            ),
        )
        group = h5.create_group("frequency_parameters")
        group.create_dataset("board_dig_in_sample_rate", data=np.array([SR]))


def read_onset_csv(path):
    rows = path.read_text(encoding="utf-8").strip().splitlines()
    header = rows[0].split(",")
    out = []
    for line in rows[1:]:
        item = dict(zip(header, line.split(",")))
        out.append(item)
    return out


def test_default_subjects_skip_sub008():
    assert audio_onsets.SUBJECTS == [
        "sub-005",
        "sub-006",
        "sub-011",
        "sub-013",
    ]
    assert "sub-008" not in audio_onsets.SUBJECTS
    assert plot_candidate_sessions.onsets is audio_onsets


def test_each_subject_writes_its_own_onset_files(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    result_root = tmp_path / "results"
    monkeypatch.setattr(audio_onsets, "DATA_ROOT", data_root)
    monkeypatch.setattr(audio_onsets, "RESULT_ROOT", result_root)
    plans = {
        "sub-005": [(1200, 1), (2400, 3), (3600, 192)],
        "sub-006": [(1500, 2), (2700, 4)],
        "sub-011": [(2100, 7), (3300, 25)],
        "sub-013": [(900, 8), (3000, 9), (4500, 10)],
    }
    for subject, pulses in plans.items():
        write_triggers(data_root / subject / f"{subject}.mat", pulses)
    write_triggers(data_root / "sub-008" / "sub-008.mat", [(1800, 5)])

    assert audio_onsets.main([]) == 0
    assert not (result_root / "sub-008").exists()

    for subject, pulses in plans.items():
        out = result_root / subject
        csv_path = out / f"{subject}_audio_onsets.csv"
        txt_path = out / f"{subject}_audio_onsets.txt"
        assert csv_path.is_file()
        assert txt_path.is_file()
        assert (out / f"{subject}_triggers.png").is_file()
        rows = read_onset_csv(csv_path)
        audio = [(sample, code) for sample, code in pulses if 1 <= code <= 25]
        assert [int(row["code"]) for row in rows] == [code for _sample, code in audio]
        assert [int(row["onset_sample"]) for row in rows] == [sample for sample, _code in audio]
        text = txt_path.read_text(encoding="utf-8")
        assert f"subject: {subject}" in text
        assert f"[WROTE] {csv_path}" in text


def test_one_subject_and_a_missing_file(tmp_path, monkeypatch, capsys):
    data_root = tmp_path / "data"
    result_root = tmp_path / "results"
    monkeypatch.setattr(audio_onsets, "DATA_ROOT", data_root)
    monkeypatch.setattr(audio_onsets, "RESULT_ROOT", result_root)
    write_triggers(data_root / "sub-011" / "sub-011.mat", [(600, 12)])

    assert audio_onsets.main(["sub-011"]) == 0
    assert (result_root / "sub-011" / "sub-011_audio_onsets.csv").is_file()
    assert not (result_root / "sub-005").exists()

    assert audio_onsets.main(["sub-005"]) == 1
    text = capsys.readouterr().out
    assert "[STOP] sub-005:" in text


def test_explicit_mat_path_keeps_the_subject_from_the_filename(tmp_path):
    mat = tmp_path / "sub-006.mat"
    out = tmp_path / "out"
    write_triggers(mat, [(750, 6)])
    assert audio_onsets.main([str(mat), str(out)]) == 0
    rows = read_onset_csv(out / "sub-006_audio_onsets.csv")
    assert rows[0]["code"] == "6"
    assert int(rows[0]["onset_sample"]) == 750
    assert "subject: sub-006" in (out / "sub-006_audio_onsets.txt").read_text(encoding="utf-8")
