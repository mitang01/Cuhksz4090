"""Synthetic checks for word_boun trigger maps."""

import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import trigger_map
from merge_subject_mats import EARLY_SESSIONS, output_path, session_output_path


SR = 30000.0


def write_digital(path, dig, sr=None, time_major=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(dig)
    if time_major:
        data = data.T
    with h5py.File(path, "w") as h5:
        h5.create_dataset("board_dig_in_data", data=data)
        if sr is not None:
            group = h5.create_group("frequency_parameters")
            group.create_dataset("board_dig_in_sample_rate", data=np.array([sr]))


def pulse(dig, channel, start, width, value=1):
    dig[channel, start:start + width] = value


def read_csv(path):
    rows = path.read_text(encoding="utf-8").strip().splitlines()
    header = rows[0].split(",")
    out = []
    for line in rows[1:]:
        out.append(dict(zip(header, line.split(","))))
    return header, out


def test_recordings_follow_session_and_subject_layout():
    early = trigger_map.recordings("early")
    v2 = trigger_map.recordings("v2")
    both = trigger_map.recordings("all")
    assert len(early) == len(EARLY_SESSIONS) == 12
    assert early[0][0] == "sub-004 ses-01"
    assert early[0][3] == session_output_path(
        "sub-004", "ses-01", trigger_map.DATA_ROOT
    )
    assert early[-1][0] == "sub-006 ses-03"
    assert [row[1] for row in v2] == trigger_map.V2_SUBJECTS
    assert v2[0][3] == output_path("sub-007", trigger_map.DATA_ROOT)
    assert v2[-1][2] is None
    assert v2[-1][3] == output_path("sub-013", trigger_map.DATA_ROOT)
    assert len(both) == 19
    assert trigger_map.output_files(Path("/tmp"), "sub-004_ses-01")["csv"].name == (
        "sub-004_ses-01_triggers.csv"
    )
    assert trigger_map.output_files(Path("/tmp"), "sub-007")["png"].name == (
        "sub-007_triggers.png"
    )
    assert trigger_map.result_dir("sub-005", "ses-02") == (
        trigger_map.RESULT_ROOT / "sub-005" / "ses-02"
    )
    assert trigger_map.result_dir("sub-012", None) == trigger_map.RESULT_ROOT / "sub-012"


def test_separate_channel_rises_are_separate_codes(tmp_path):
    dig = np.zeros((8, 9000), dtype=np.uint16)
    pulse(dig, 0, 300, 90)
    pulse(dig, 1, 1200, 60)
    pulse(dig, 3, 2400, 30)
    mat = tmp_path / "sub-007.mat"
    write_digital(mat, dig, sr=SR)
    info = trigger_map.read_digital(mat)
    events = trigger_map.vertical_events(info["lines"], info["sr"])
    assert [event["code"] for event in events] == [1, 2, 8]
    assert [event["sample"] for event in events] == [300, 1200, 2400]
    assert [event["channels"] for event in events] == [[1], [2], [4]]
    assert events[0]["offset"] == 390
    assert events[1]["offset"] == 1260


def test_channels_that_rise_together_are_one_code(tmp_path):
    dig = np.zeros((8, 6000), dtype=np.uint16)
    # Channel 2 rises 10 samples after channel 1, inside the 1 ms window.
    pulse(dig, 0, 500, 40)
    pulse(dig, 1, 510, 40)
    # A rise 2 ms later stays a separate trigger.
    pulse(dig, 2, 500 + 60, 20)
    mat = tmp_path / "together.mat"
    write_digital(mat, dig, sr=SR)
    info = trigger_map.read_digital(mat)
    events = trigger_map.vertical_events(info["lines"], info["sr"])
    assert len(events) == 2
    assert events[0]["code"] == 3
    assert events[0]["channels"] == [1, 2]
    assert events[0]["sample"] == 500
    assert events[0]["offset"] == 550
    assert events[1]["code"] == 4
    assert events[1]["sample"] == 560


def test_time_major_file_and_missing_sample_rate(tmp_path):
    dig = np.zeros((8, 3000), dtype=np.uint16)
    pulse(dig, 0, 100, 10)
    dig[2, 0:20] = 1
    mat = tmp_path / "oriented.mat"
    write_digital(mat, dig, sr=None, time_major=True)
    info = trigger_map.read_digital(mat)
    assert info["sr"] == trigger_map.SR_FALLBACK
    assert info["n_channels"] == 8
    assert info["n_time"] == 3000
    events = trigger_map.vertical_events(info["lines"], info["sr"])
    assert len(events) == 1
    assert events[0]["sample"] == 100
    assert events[0]["code"] == 1


def test_open_pulse_leaves_offset_blank(tmp_path):
    dig = np.zeros((4, 1000), dtype=np.uint16)
    dig[0, 800:] = 1
    mat = tmp_path / "open.mat"
    write_digital(mat, dig, sr=SR)
    out = tmp_path / "out"
    assert trigger_map.main([str(mat), str(out)]) == 0
    header, rows = read_csv(out / "open_triggers.csv")
    assert header == [
        "event",
        "code",
        "onset_s",
        "onset_sample",
        "offset_s",
        "offset_sample",
        "width_s",
        "channels",
    ]
    assert rows[0]["code"] == "1"
    assert rows[0]["onset_sample"] == "800"
    assert rows[0]["offset_s"] == ""
    assert rows[0]["width_s"] == ""
    assert (out / "open_triggers.png").is_file()
    assert (out / "open_triggers.png").stat().st_size > 0


def test_each_recording_writes_its_own_csv_and_png(tmp_path):
    data_root = tmp_path / "data"
    result_root = tmp_path / "results"
    early = np.zeros((8, 4000), dtype=np.uint16)
    pulse(early, 0, 200, 50)
    pulse(early, 1, 800, 50)
    write_digital(
        session_output_path("sub-004", "ses-01", data_root),
        early,
        sr=SR,
    )
    later = np.zeros((8, 4000), dtype=np.uint16)
    pulse(later, 2, 150, 40)
    write_digital(output_path("sub-013", data_root), later, sr=SR)

    assert trigger_map.main(["sub-004", "ses-01"], data_root, result_root) == 0
    assert trigger_map.main(["sub-013"], data_root, result_root) == 0
    assert trigger_map.main(["sub-005", "ses-01"], data_root, result_root) == 1

    early_csv = result_root / "sub-004" / "ses-01" / "sub-004_ses-01_triggers.csv"
    early_png = result_root / "sub-004" / "ses-01" / "sub-004_ses-01_triggers.png"
    later_csv = result_root / "sub-013" / "sub-013_triggers.csv"
    later_png = result_root / "sub-013" / "sub-013_triggers.png"
    _header, early_rows = read_csv(early_csv)
    _header, later_rows = read_csv(later_csv)
    assert [row["code"] for row in early_rows] == ["1", "2"]
    assert early_rows[0]["onset_sample"] == "200"
    assert early_rows[0]["channels"] == "1"
    assert [row["code"] for row in later_rows] == ["4"]
    assert later_rows[0]["onset_s"] == f"{150 / SR:.6f}"
    assert early_png.is_file() and later_png.is_file()
    assert not (result_root / "sub-007").exists()


def test_many_triggers_still_write_the_map(tmp_path):
    dig = np.zeros((8, 20000), dtype=np.uint16)
    for index in range(50):
        pulse(dig, index % 3, 100 + index * 300, 40)
    mat = tmp_path / "sub-008.mat"
    write_digital(mat, dig, sr=SR)
    out = tmp_path / "many"
    assert trigger_map.main([str(mat), str(out)]) == 0
    _header, rows = read_csv(out / "sub-008_triggers.csv")
    assert len(rows) == 50
    assert (out / "sub-008_triggers.png").stat().st_size > 0


def test_packed_channel_is_read_bit_by_bit(tmp_path):
    dig = np.zeros((2, 2000), dtype=np.uint16)
    dig[0, 100:140] = 5
    dig[0, 400:430] = 2
    mat = tmp_path / "packed.mat"
    write_digital(mat, dig, sr=SR)
    info = trigger_map.read_digital(mat)
    assert info["kinds"][0] == "bitfield"
    events = trigger_map.vertical_events(info["lines"], info["sr"])
    assert [event["code"] for event in events] == [5, 2]
    assert events[0]["sample"] == 100
    assert events[1]["sample"] == 400
