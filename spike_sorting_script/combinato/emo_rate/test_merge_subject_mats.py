"""Synthetic checks for the sub-005 and sub-006 emo_rate merge."""

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import combinato_step1
import merge_subject_mats as merge


def write_hdf5(path, amp, names=None, dig=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        h5.create_dataset("amplifier_data", data=np.asarray(amp))
        if names:
            group = h5.create_group("amplifier_channels")
            ref_dtype = h5py.special_dtype(ref=h5py.Reference)
            refs = []
            for i, name in enumerate(names):
                ds = h5.create_dataset(
                    f"_names/{i}",
                    data=np.array([ord(c) for c in name], dtype=np.uint16),
                )
                refs.append(ds.ref)
            group.create_dataset(
                "native_channel_name",
                data=np.array(refs, dtype=ref_dtype).reshape(len(names), 1),
            )
        if dig is not None:
            h5.create_dataset("board_dig_in_data", data=np.asarray(dig))


def read_merged(path):
    with h5py.File(path, "r") as h5:
        amp = np.asarray(h5["amplifier_data"])
        numbers = [int(x) for x in np.asarray(h5["channel_number"]).ravel()]
        regions = []
        for item in np.asarray(h5["brain_region"]).ravel():
            regions.append(item.decode() if isinstance(item, bytes) else str(item))
        sources = []
        for item in np.asarray(h5["source_files"]).ravel():
            sources.append(item.decode() if isinstance(item, bytes) else str(item))
        dig = np.asarray(h5["board_dig_in_data"]) if "board_dig_in_data" in h5 else None
    return amp, numbers, regions, sources, dig


def test_session_paths_are_the_confirmed_recordings():
    got = {subject: [str(path) for path in paths] for subject, paths in merge.SESSIONS}
    assert got == {
        "sub-005": [
            "/share/workspace2/tangmi/20260120-20260123/0121/3/Temp_260121_100822/Temp_260121_100822.mat",
            "/share/workspace2/tangmi/20260120-20260123/0121/3/Temp_260121_100822/Temp_260121_101822.mat",
        ],
        "sub-006": [
            "/share/workspace2/tangmi/20260120-20260123/0123/3/Temp_260123_113330/Temp_260123_113330.mat",
            "/share/workspace2/tangmi/20260120-20260123/0123/3/Temp_260123_113330/Temp_260123_114331.mat",
        ],
    }
    assert merge.subject_output("sub-005") == (
        merge.DATA_ROOT / "sub-005" / "sub-005.mat"
    )
    assert merge.subject_output("sub-006") == (
        merge.DATA_ROOT / "sub-006" / "sub-006.mat"
    )
    assert merge.DATA_ROOT.name == "audio_emotion_rating_pcm_1"
    assert merge.FOLDER_SESSIONS == [
        ("sub-013", Path("/share/workspace3/ieeg/micro/gzw/1124/Temp_261124_141831")),
    ]
    assert merge.subject_output("sub-013") == merge.DATA_ROOT / "sub-013" / "sub-013.mat"
    assert combinato_step1.SUBJECTS == ["sub-005", "sub-006", "sub-011", "sub-013"]
    assert combinato_step1.N_JOBS == 64
    assert combinato_step1.EXPECTED_CHANNELS == 512


def test_vanished_channel_is_removed_from_the_whole_session(tmp_path, capsys):
    full = [f"A-{i:03d}" for i in range(1, 129)]
    short = [name for name in full if name != "A-008"]
    first = tmp_path / "Temp_260121_100822.mat"
    second = tmp_path / "Temp_260121_101822.mat"

    def write_labeled(path, names, n_time, marker):
        amp = np.zeros((len(names), n_time), dtype=np.int16)
        for row, name in enumerate(names):
            amp[row, :] = int(name.split("-")[1])
        dig = np.full((2, n_time), marker, dtype=np.uint16)
        write_hdf5(path, amp, names, dig)

    write_labeled(first, full, 4, 11)
    write_labeled(second, short, 5, 22)
    out = tmp_path / "out" / "sub-005.mat"
    fig = tmp_path / "out" / "sub-005_dig_in_edges.png"
    assert merge.merge_paths("sub-005", [first, second], out, fig)
    text = capsys.readouterr().out
    assert (
        "[MISSING] sub-005: recording Temp_260121_101822.mat is missing channel A-008"
    ) in text
    assert (
        "[DROP] sub-005: removed A-008 from every chunk in this session"
    ) in text
    assert "Temp_260121_100822.mat is missing channel A-008" not in text
    assert first.is_file() and second.is_file()

    amp, numbers, regions, sources, dig = read_merged(out)
    assert numbers == [int(name.split("-")[1]) for name in short]
    assert 8 not in numbers
    assert amp.shape == (127, 9)
    assert not np.any(amp == 8)
    a009 = numbers.index(9)
    assert np.all(amp[a009, :4] == 9)
    assert np.all(amp[a009, 4:] == 9)
    assert regions[numbers.index(1)] == ""
    assert regions[numbers.index(65)] == "ATL"
    assert regions[numbers.index(113)] == "Amygdala"
    assert sources == ["Temp_260121_100822.mat", "Temp_260121_101822.mat"]
    assert dig.shape == (2, 9)
    assert np.all(dig[0, :4] == 11) and np.all(dig[0, 4:] == 22)
    assert fig.is_file()


def test_matching_channels_stay_in_order(tmp_path, capsys):
    names = [f"A-{i:03d}" for i in range(1, 9)]
    first = tmp_path / "Temp_260123_113330.mat"
    second = tmp_path / "Temp_260123_114331.mat"
    for path, n_time, marker in ((first, 3, 1), (second, 4, 2)):
        amp = np.zeros((len(names), n_time), dtype=np.int16)
        for row, name in enumerate(names):
            amp[row, :] = int(name.split("-")[1]) * 10 + marker
        write_hdf5(path, amp, names, np.full((1, n_time), marker, dtype=np.uint16))
    out = tmp_path / "sub-006.mat"
    assert merge.merge_paths("sub-006", [first, second], out, tmp_path / "fig.png")
    text = capsys.readouterr().out
    assert "[CHECK] sub-006: every chunk has the same amplifier channel names" in text
    assert "[DROP]" not in text
    amp, numbers, regions, _sources, dig = read_merged(out)
    assert numbers == list(range(1, 9))
    assert amp.shape == (8, 7)
    assert np.all(amp[0, :3] == 11) and np.all(amp[0, 3:] == 12)
    assert regions == [""] * 8
    assert dig.shape == (1, 7)


def test_count_mismatch_without_names_writes_nothing(tmp_path):
    wide = tmp_path / "wide.mat"
    narrow = tmp_path / "narrow.mat"
    write_hdf5(wide, np.zeros((128, 20), dtype=np.int16), dig=np.zeros((2, 20), dtype=np.uint16))
    write_hdf5(narrow, np.zeros((127, 20), dtype=np.int16), dig=np.zeros((2, 20), dtype=np.uint16))
    out = tmp_path / "sub-005.mat"
    assert not merge.merge_paths("sub-005", [wide, narrow], out, tmp_path / "fig.png")
    assert not out.exists()
    assert not out.with_suffix(".mat.partial").exists()


def test_reordered_names_are_not_treated_as_vanished(tmp_path):
    names = [f"A-{i:03d}" for i in range(1, 9)]
    swapped = names.copy()
    swapped[2], swapped[3] = swapped[3], swapped[2]
    first = tmp_path / "a.mat"
    second = tmp_path / "b.mat"
    write_hdf5(first, np.zeros((8, 6), dtype=np.int16), names)
    write_hdf5(second, np.zeros((8, 6), dtype=np.int16), swapped)
    out = tmp_path / "sub-006.mat"
    assert not merge.merge_paths("sub-006", [first, second], out, tmp_path / "fig.png")
    assert not out.exists()


def test_folder_merge_orders_every_mat_and_drops_a_vanished_channel(tmp_path, capsys):
    folder = tmp_path / "Temp_261124_141831"
    nested = folder / "more"
    names = [f"A-{i:03d}" for i in range(1, 5)]
    short = [name for name in names if name != "A-002"]

    def write_labeled(path, channel_names, marker):
        amp = np.zeros((len(channel_names), 3), dtype=np.int16)
        for row, name in enumerate(channel_names):
            amp[row, :] = int(name.split("-")[1]) * 10 + marker
        write_hdf5(path, amp, channel_names, np.full((1, 3), marker, dtype=np.uint16))

    write_labeled(folder / "Temp_261124_143831.mat", short, 2)
    write_labeled(nested / "Temp_261124_142831.mat", names, 1)
    (folder / "notes.txt").write_text("skip", encoding="utf-8")
    (folder / "Temp_261124_141831.mat.partial").write_bytes(b"skip")
    found = merge.mats_in_folder(folder)
    assert [path.name for path in found] == [
        "Temp_261124_142831.mat",
        "Temp_261124_143831.mat",
    ]
    out = tmp_path / "sub-013.mat"
    assert merge.merge_paths("sub-013", found, out, tmp_path / "fig.png")
    text = capsys.readouterr().out
    assert "[MISSING] sub-013: recording Temp_261124_143831.mat is missing channel A-002" in text
    assert "[DROP] sub-013: removed A-002 from every chunk in this session" in text
    _amp, numbers, regions, sources, _dig = read_merged(out)
    assert numbers == [1, 3, 4]
    assert regions == ["", "", ""]
    assert sources == ["Temp_261124_142831.mat", "Temp_261124_143831.mat"]
    assert merge.mats_in_folder(tmp_path / "missing") is None


def test_sorter_uses_the_channels_left_in_the_merged_file(tmp_path):
    numbers = [i for i in range(1, 129) if i != 8]
    text = h5py.string_dtype(encoding="utf-8")
    for subject, count in (("sub-005", numbers), ("sub-006", list(range(1, 129)))):
        path = tmp_path / subject / f"{subject}.mat"
        path.parent.mkdir(parents=True)
        regions = [("ATL" if 65 <= number <= 80 else "") for number in count]
        with h5py.File(path, "w") as h5:
            h5.create_dataset(
                "amplifier_data",
                data=np.zeros((len(count), 4), dtype=np.int16),
            )
            h5.create_dataset("channel_number", data=np.asarray(count, dtype=np.int32))
            h5.create_dataset("brain_region", data=np.asarray(regions, dtype=text))
    tasks = combinato_step1.collect_tasks(tmp_path)
    by_subject = {}
    for subject, number, _region, _merged, _axis, _index in tasks:
        by_subject.setdefault(subject, []).append(number)
    assert by_subject["sub-005"] == numbers
    assert 8 not in by_subject["sub-005"]
    assert by_subject["sub-006"] == list(range(1, 129))
    assert len(tasks) == 127 + 128
    covered = []
    for job in range(1, combinato_step1.N_JOBS + 1):
        covered.extend(combinato_step1.slice_tasks(tasks, job, combinato_step1.N_JOBS))
    assert covered == tasks
