"""Synthetic checks for the word_boun combinato setup, including sub-013."""

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import combinato_step1
import merge_subject_mats as merge
from merge_subject_mats import (
    EARLY_SESSIONS,
    channel_indices,
    merge_listed,
    session_output_path,
    wanted,
    write_name_refs,
)


def write_hdf5(path, amp, names=None, dig=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        h5.create_dataset("amplifier_data", data=np.asarray(amp))
        if names:
            write_name_refs(h5, "amplifier_channels", names)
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


def chunk(n_ch, n_time, file_id):
    amp = np.zeros((n_ch, n_time), dtype=np.int16)
    for ch in range(n_ch):
        amp[ch, :] = file_id * 1000 + ch
    dig = np.full((2, n_time), file_id, dtype=np.uint16)
    return amp, dig


def test_session_inventory_matches_the_raw_paths():
    expected = {
        ("sub-004", "ses-01"): [
            "/share/workspace3/ieeg/micro/word_boun_perce_v1/sub-004/1/Temp_251230_130425.mat",
            "/share/workspace3/ieeg/micro/word_boun_perce_v1/sub-004/1/Temp_251230_131425.mat",
        ],
        ("sub-004", "ses-02"): [
            "/share/workspace3/ieeg/micro/word_boun_perce_v1/sub-004/2/Temp_251230_131937.mat",
            "/share/workspace3/ieeg/micro/word_boun_perce_v1/sub-004/2/Temp_251230_132937.mat",
        ],
        ("sub-004", "ses-03"): [
            "/share/workspace3/ieeg/micro/word_boun_perce_v1/sub-004/3/Temp_251230_144706.mat",
            "/share/workspace3/ieeg/micro/word_boun_perce_v1/sub-004/3/Temp_251230_145706.mat",
        ],
        ("sub-005", "ses-01"): [
            "/share/workspace2/tangmi/20260120-20260123/0121/bistable_sub5/Temp_260121_095012/Temp_260121_095012.mat",
            "/share/workspace2/tangmi/20260120-20260123/0121/bistable_sub5/Temp_260121_095012/Temp_260121_100012.mat",
        ],
        ("sub-005", "ses-02"): [
            "/share/workspace2/tangmi/20260120-20260123/0121/bistable_sub5/Temp_260121_103639/Temp_260121_103639.mat",
            "/share/workspace2/tangmi/20260120-20260123/0121/bistable_sub5/Temp_260121_103639/Temp_260121_104639.mat",
        ],
        ("sub-005", "ses-03"): [
            "/share/workspace2/tangmi/20260120-20260123/0121/bistable_sub5/Temp_260121_104824/Temp_260121_104824.mat",
            "/share/workspace2/tangmi/20260120-20260123/0121/bistable_sub5/Temp_260121_104824/Temp_260121_105825.mat",
        ],
        ("sub-005", "ses-04"): [
            "/share/workspace2/tangmi/20260120-20260123/0121/bistable_sub5/Temp_260121_105933/Temp_260121_105933.mat",
            "/share/workspace2/tangmi/20260120-20260123/0121/bistable_sub5/Temp_260121_105933/Temp_260121_110933.mat",
        ],
        ("sub-005", "ses-05"): [
            "/share/workspace2/tangmi/20260120-20260123/0121/bistable_sub5/Temp_260121_125018/Temp_260121_125018.mat",
            "/share/workspace2/tangmi/20260120-20260123/0121/bistable_sub5/Temp_260121_125018/Temp_260121_130018.mat",
        ],
        ("sub-005", "ses-06"): [
            "/share/workspace2/tangmi/20260120-20260123/0121/bistable_sub5/Temp_260121_130023/Temp_260121_130023.mat",
        ],
        ("sub-006", "ses-01"): [
            "/share/workspace2/tangmi/20260120-20260123/0123/bistable_sub6_1/Temp_260123_115236/Temp_260123_115236.mat",
            "/share/workspace2/tangmi/20260120-20260123/0123/bistable_sub6_1/Temp_260123_115236/Temp_260123_120236.mat",
        ],
        ("sub-006", "ses-02"): [
            "/share/workspace2/tangmi/20260120-20260123/0123/bistable_sub6_2/Temp_260123_120327/Temp_260123_120327.mat",
            "/share/workspace2/tangmi/20260120-20260123/0123/bistable_sub6_2/Temp_260123_120327/Temp_260123_121328.mat",
        ],
        ("sub-006", "ses-03"): [
            "/share/workspace2/tangmi/20260120-20260123/0123/bistable_sub6_3/Temp_260123_121427/Temp_260123_121427.mat",
        ],
    }
    got = {(subject, session): [str(path) for path in paths] for subject, session, paths in EARLY_SESSIONS}
    assert got == expected
    flat = [path for paths in got.values() for path in paths]
    assert len(flat) == len(set(flat)) == 22


def test_region_maps_follow_the_amplifier_labels():
    numbers, regions = wanted("sub-004")
    assert numbers == list(range(0, 64))
    assert regions[:16] == ["Amygdala"] * 16
    assert regions[16:32] == ["HG"] * 16
    assert regions[32:48] == ["ATL"] * 16
    assert regions[48:] == ["VmPFC"] * 16

    numbers, regions = wanted("sub-005")
    assert numbers == list(range(65, 129))
    assert regions[:16] == ["ATL"] * 16
    assert regions[16:32] == ["HG"] * 16
    assert regions[32:48] == ["VmPFC"] * 16
    assert regions[48:] == ["Amygdala"] * 16

    numbers, regions = wanted("sub-006")
    assert numbers == list(range(65, 129))
    assert regions[32:48] == ["Amygdala"] * 16
    assert regions[48:] == ["VmPFC"] * 16

    info = {"amp_names": [f"A-{i:03d}" for i in range(80)], "n_amp": 80}
    indices, how = channel_indices(info, wanted("sub-004")[0])
    assert how == "name"
    assert indices == list(range(64))

    info = {"amp_names": [f"A-{i:03d}" for i in range(1, 129)], "n_amp": 128}
    indices, how = channel_indices(info, wanted("sub-005")[0])
    assert how == "name"
    assert indices[0] == 64
    assert indices[-1] == 127

    info = {"amp_names": [], "n_amp": 80}
    indices, how = channel_indices(info, wanted("sub-004")[0])
    assert how == "position" and indices == list(range(64))

    info = {"amp_names": [], "n_amp": 128}
    indices, how = channel_indices(info, wanted("sub-007")[0])
    assert how == "position"
    assert indices[0] == 16


def test_two_files_merge_in_listed_order_and_keep_named_channels(tmp_path):
    names = [f"A-{i:03d}" for i in range(80)]
    first = tmp_path / "raw" / "Temp_zzz.mat"
    second = tmp_path / "raw" / "Temp_aaa.mat"
    amp1, dig1 = chunk(80, 5, 1)
    amp2, dig2 = chunk(80, 7, 2)
    amp1[70, :] = 9001
    amp2[70, :] = 9002
    write_hdf5(first, amp1, names, dig1)
    write_hdf5(second, amp2, names, dig2)
    out = session_output_path("sub-004", "ses-01", tmp_path / "out")
    assert merge_listed("sub-004", "ses-01", [first, second], out)
    amp, numbers, regions, sources, dig = read_merged(out)
    assert numbers == list(range(80))
    assert regions[0] == "Amygdala" and regions[48] == "VmPFC"
    assert regions[70] == ""
    assert sources == ["Temp_zzz.mat", "Temp_aaa.mat"]
    assert amp.shape == (80, 12)
    assert np.all(amp[0, :5] == 1000)
    assert np.all(amp[0, 5:] == 2000)
    assert np.all(amp[63, :5] == 1063)
    assert np.all(amp[63, 5:] == 2063)
    assert np.all(amp[70, :5] == 9001) and np.all(amp[70, 5:] == 9002)
    assert dig.shape == (2, 12)
    assert np.all(dig[0, :5] == 1) and np.all(dig[0, 5:] == 2)
    other = session_output_path("sub-004", "ses-02", tmp_path / "out")
    assert not other.exists()


def test_one_file_session_does_not_concatenate_a_sibling(tmp_path):
    names = [f"A-{i:03d}" for i in range(1, 129)]
    folder = tmp_path / "Temp_260123_121427"
    src = folder / "Temp_260123_121427.mat"
    extra = folder / "Temp_260123_999999.mat"
    amp, dig = chunk(128, 6, 3)
    extra_amp, extra_dig = chunk(128, 9, 9)
    write_hdf5(src, amp, names, dig)
    write_hdf5(extra, extra_amp, names, extra_dig)
    out = session_output_path("sub-006", "ses-03", tmp_path / "out")
    assert merge_listed("sub-006", "ses-03", [src], out)
    amp_out, numbers, regions, sources, dig_out = read_merged(out)
    assert numbers[0] == 1 and numbers[64] == 65 and numbers[-1] == 128
    assert regions[0] == "" and regions[64] == "ATL" and regions[-1] == "VmPFC"
    assert sources == ["Temp_260123_121427.mat"]
    assert amp_out.shape == (128, 6)
    assert np.all(amp_out[64] == 3064)
    assert np.all(dig_out[0] == 3)
    assert not np.any(amp_out == 9000)


def test_legacy_pair_uses_position_and_leaves_no_scratch(tmp_path):
    scipy_io = pytest.importorskip("scipy.io")
    first = tmp_path / "raw" / "Temp_first.mat"
    second = tmp_path / "raw" / "Temp_second.mat"
    first.parent.mkdir()
    # More samples than channels, so a file with no channel names is not
    # mistaken for a short recording stored the other way around.
    amp1, dig1 = chunk(128, 130, 4)
    amp2, dig2 = chunk(128, 140, 5)
    scipy_io.savemat(str(first), {"amplifier_data": amp1, "board_dig_in_data": dig1})
    scipy_io.savemat(str(second), {"amplifier_data": amp2, "board_dig_in_data": dig2})
    out = session_output_path("sub-005", "ses-06", tmp_path / "out")
    assert merge_listed("sub-005", "ses-06", [first, second], out)
    amp, numbers, regions, sources, dig = read_merged(out)
    assert numbers == list(range(1, 129))
    assert regions[0] == "" and regions[64] == "ATL" and regions[-1] == "Amygdala"
    assert sources == ["Temp_first.mat", "Temp_second.mat"]
    assert amp.shape == (128, 270)
    assert np.all(amp[64, :130] == 4064)
    assert np.all(amp[64, 130:] == 5064)
    assert np.all(dig[1, :130] == 4) and np.all(dig[1, 130:] == 5)
    assert list(out.parent.glob(".*")) == []
    assert not h5py.is_hdf5(str(first))
    assert h5py.is_hdf5(str(out))


def test_mismatch_or_missing_channel_writes_nothing(tmp_path):
    # More samples than channels, so the 128-vs-127 difference is a channel
    # count. Without names the vanished row cannot be identified.
    wide = tmp_path / "wide.mat"
    narrow = tmp_path / "narrow.mat"
    write_hdf5(wide, chunk(128, 200, 1)[0])
    write_hdf5(narrow, chunk(127, 200, 1)[0])
    out2 = session_output_path("sub-006", "ses-01", tmp_path / "out")
    assert not merge_listed("sub-006", "ses-01", [wide, narrow], out2)
    assert not out2.exists()
    assert not out2.with_suffix(".mat.partial").exists()

    missing = tmp_path / "gone.mat"
    assert not merge_listed("sub-004", "ses-03", [missing], session_output_path("sub-004", "ses-03", tmp_path / "out"))


def test_named_file_keeps_its_own_labels(tmp_path):
    names = [f"A-{i:03d}" for i in range(1, 81)]
    src = tmp_path / "Temp_a.mat"
    write_hdf5(src, chunk(80, 3, 1)[0], names)
    out = session_output_path("sub-004", "ses-01", tmp_path / "out")
    assert merge_listed("sub-004", "ses-01", [src], out)
    _amp, numbers, _regions, _sources, _dig = read_merged(out)
    assert numbers == list(range(1, 81))
    assert 0 not in numbers


def test_vanished_channel_is_removed_from_the_whole_session(tmp_path, capsys):
    full = [f"A-{i:03d}" for i in range(1, 129)]
    short = [name for name in full if name != "A-008"]
    first = tmp_path / "raw" / "Temp_260121_095012.mat"
    second = tmp_path / "raw" / "Temp_260121_100012.mat"

    def value(name):
        return int(name.split("-")[1])

    def write_labeled(path, names, n_time):
        amp = np.zeros((len(names), n_time), dtype=np.int16)
        for row, name in enumerate(names):
            amp[row, :] = value(name)
        dig = np.full((2, n_time), n_time, dtype=np.uint16)
        write_hdf5(path, amp, names, dig)

    write_labeled(first, full, 4)
    write_labeled(second, short, 5)
    out = session_output_path("sub-005", "ses-01", tmp_path / "out")
    assert merge_listed("sub-005", "ses-01", [first, second], out)
    text = capsys.readouterr().out
    assert (
        "[MISSING] sub-005 ses-01: recording Temp_260121_100012.mat "
        "is missing channel A-008"
    ) in text
    assert (
        "[DROP] sub-005 ses-01: removed A-008 from every recording in this session"
    ) in text
    assert "Temp_260121_095012.mat is missing channel A-008" not in text

    amp, numbers, regions, sources, dig = read_merged(out)
    assert numbers == [value(name) for name in short]
    assert 8 not in numbers
    assert amp.shape == (127, 9)
    assert not np.any(amp == 8)
    a009 = numbers.index(9)
    assert np.all(amp[a009] == 9)
    assert regions[numbers.index(65)] == "ATL"
    assert regions[numbers.index(128)] == "Amygdala"
    assert sources == ["Temp_260121_095012.mat", "Temp_260121_100012.mat"]
    assert dig.shape == (2, 9)

    tasks = [
        task for task in combinato_step1.collect_tasks(tmp_path / "out", "early")
        if task[0] == "sub-005/ses-01"
    ]
    assert [task[1] for task in tasks] == list(range(65, 129))
    assert all(task[2] for task in tasks)


def test_directory_merge_reports_the_same_missing_channel(tmp_path, capsys):
    folder = tmp_path / "sub-005" / "ses-01"
    full = [f"A-{i:03d}" for i in range(1, 129)]
    short = [name for name in full if name != "A-008"]
    first = folder / "Temp_a.mat"
    second = folder / "Temp_b.mat"

    def write_labeled(path, names):
        amp = np.zeros((len(names), 6), dtype=np.int16)
        for row, name in enumerate(names):
            amp[row, :] = int(name.split("-")[1])
        write_hdf5(path, amp, names)

    write_labeled(first, full)
    write_labeled(second, short)
    assert merge.merge_subject("sub-005", "ses-01", tmp_path)
    text = capsys.readouterr().out
    assert (
        "[MISSING] sub-005 ses-01: recording Temp_b.mat is missing channel A-008"
    ) in text
    _amp, numbers, _regions, _sources, _dig = read_merged(tmp_path / "sub-005" / "sub-005.mat")
    assert len(numbers) == 127 and 8 not in numbers


def test_reordered_channels_are_not_treated_as_vanished(tmp_path):
    names = [f"A-{i:03d}" for i in range(1, 9)]
    swapped = names.copy()
    swapped[2], swapped[3] = swapped[3], swapped[2]
    first = tmp_path / "a.mat"
    second = tmp_path / "b.mat"
    write_hdf5(first, chunk(8, 6, 1)[0], names)
    write_hdf5(second, chunk(8, 6, 2)[0], swapped)
    out = session_output_path("sub-005", "ses-02", tmp_path / "out")
    assert not merge_listed("sub-005", "ses-02", [first, second], out)
    assert not out.exists()


def write_stub(path, subject):
    numbers, regions = wanted(subject)
    text = h5py.string_dtype(encoding="utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        h5.create_dataset("amplifier_data", data=np.zeros((len(numbers), 4), dtype=np.int16))
        h5.create_dataset("channel_number", data=np.asarray(numbers, dtype=np.int32))
        h5.create_dataset("brain_region", data=np.asarray(regions, dtype=text))


def test_early_jobs_are_eight_channels_inside_one_session(tmp_path):
    for subject, session, _paths in EARLY_SESSIONS:
        write_stub(session_output_path(subject, session, tmp_path), subject)
    write_stub(tmp_path / "sub-007" / "sub-007.mat", "sub-007")

    early = combinato_step1.collect_tasks(tmp_path, "early")
    v2 = combinato_step1.collect_tasks(tmp_path, "v2")
    assert len(early) == combinato_step1.EARLY_CHANNELS == 768
    assert combinato_step1.EARLY_JOBS == 96
    assert len(v2) == 64
    assert {task[0] for task in v2} == {"sub-007"}
    assert all(task[0] != "sub-007" for task in early)

    seen = []
    for job in range(1, 97):
        chosen = combinato_step1.slice_tasks(early, job, 96)
        assert len(chosen) == 8
        assert len({task[0] for task in chosen}) == 1
        seen.extend((task[0], task[1]) for task in chosen)
    assert len(seen) == len(set(seen)) == 768
    assert seen[0] == ("sub-004/ses-01", 0)
    assert seen[8 * 23][0] == "sub-004/ses-03"
    assert seen[8 * 24][0] == "sub-005/ses-01"
    assert seen[-1] == ("sub-006/ses-03", 128)

    calls = []

    def boom(cmd, cwd):
        calls.append(cmd)

    result = tmp_path / "results"
    for number in range(8):
        overview = result / "sub-004" / "ses-01" / f"A-{number:03d}" / "overview"
        overview.mkdir(parents=True)
        (overview / "done.png").write_bytes(b"png")
    combinato_step1.main(
        ["combinato_step1.py", "1", "96", "early"],
        data_root=tmp_path,
        result_root=result,
        run_cmd=boom,
    )
    assert calls == []
    assert combinato_step1.parse_job(["combinato_step1.py", "4", "38"]) == (4, 38, "v2")
    assert combinato_step1.parse_job(["combinato_step1.py"]) == (1, 1, "v2")
    with pytest.raises(SystemExit):
        combinato_step1.parse_job(["combinato_step1.py", "1", "96", "later"])


class _Counting:
    """Count __getitem__ calls. HDF5 still decompresses a whole chunk when
    the slice is only part of that chunk, so the slice itself has to cover
    the chunk."""

    def __init__(self, dataset):
        self.dataset = dataset
        self.keys = []

    def __getitem__(self, key):
        self.keys.append(key)
        return self.dataset[key]

    def iter_chunks(self):
        return self.dataset.iter_chunks()

    @property
    def chunks(self):
        return self.dataset.chunks

    @property
    def shape(self):
        return self.dataset.shape

    @property
    def dtype(self):
        return self.dataset.dtype


def _covered(key, axis, length):
    sel = key[axis]
    if isinstance(sel, slice):
        start, stop, _step = sel.indices(length)
        return stop - start
    return 1


def test_channel_chunks_are_read_once_and_skipped_when_dropped(tmp_path):
    # Longer than the old 200_000-sample slice, one compressed chunk per
    # channel. The old copy touched every channel on every slice.
    n_ch, n_time = 4, 400_000
    old_slice = 200_000
    amp = np.arange(n_ch * n_time, dtype=np.int16).reshape(n_ch, n_time)
    path = tmp_path / "chunked.mat"
    with h5py.File(path, "w") as h5:
        h5.create_dataset(
            "amplifier_data",
            data=amp,
            chunks=(1, n_time),
            compression="gzip",
            compression_opts=1,
        )
    out_path = tmp_path / "out.h5"
    with h5py.File(path, "r") as src, h5py.File(out_path, "w") as out:
        dataset = src["amplifier_data"]
        assert dataset.chunks[1] > old_slice
        wrapped = _Counting(dataset)
        dest = out.create_dataset("amplifier_data", shape=(2, n_time), dtype=amp.dtype)
        merge.copy_dataset(wrapped, 1, [0, 2], dest, 0, label="chunked")
        # Channels 1 and 3 are not selected, so their chunks are not read.
        # Each selected chunk is requested whole, not as 200_000-sample slices.
        assert [key[0].start for key in wrapped.keys] == [0, 2]
        assert all(_covered(key, 1, n_time) == n_time for key in wrapped.keys)
        got = np.asarray(out["amplifier_data"][:])
    with h5py.File(path, "r") as src, h5py.File(tmp_path / "all.h5", "w") as out:
        wrapped = _Counting(src["amplifier_data"])
        dest = out.create_dataset("amplifier_data", shape=amp.shape, dtype=amp.dtype)
        merge.copy_dataset(wrapped, 1, list(range(n_ch)), dest, 0, label="all")
        # The old loop issued one read per 200_000-sample slice (2 reads
        # here), and every one of those reads touched every channel chunk.
        assert len(wrapped.keys) == n_ch
        assert len(wrapped.keys) > int(np.ceil(n_time / old_slice))
        assert all(_covered(key, 1, n_time) == n_time for key in wrapped.keys)
    assert got.shape == (2, n_time)
    assert np.array_equal(got[0], amp[0])
    assert np.array_equal(got[1], amp[2])


def test_chunked_sessions_keep_their_real_size(tmp_path, capsys):
    names = [f"A-{i:03d}" for i in range(4)]
    n1, n2 = 300, 500
    first = tmp_path / "raw" / "Temp_a.mat"
    second = tmp_path / "raw" / "Temp_b.mat"
    amp1, dig1 = chunk(4, n1, 1)
    amp2, dig2 = chunk(4, n2, 2)
    for path, amp, dig in ((first, amp1, dig1), (second, amp2, dig2)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as h5:
            h5.create_dataset(
                "amplifier_data", data=amp, chunks=(1, amp.shape[1]), compression="gzip"
            )
            h5.create_dataset(
                "board_dig_in_data", data=dig, chunks=(1, dig.shape[1]), compression="gzip"
            )
            write_name_refs(h5, "amplifier_channels", names)
    out = session_output_path("sub-004", "ses-01", tmp_path / "out")
    assert merge_listed("sub-004", "ses-01", [first, second], out)
    text = capsys.readouterr().out
    amp_bytes = 4 * (n1 + n2) * 2
    assert (
        f"[SIZE] amplifier 4 x {n1 + n2} int16 = {merge.format_bytes(amp_bytes)}"
    ) in text
    amp, numbers, _regions, sources, dig = read_merged(out)
    assert numbers == [0, 1, 2, 3]
    assert sources == ["Temp_a.mat", "Temp_b.mat"]
    assert amp.shape == (4, n1 + n2)
    assert np.all(amp[1, :n1] == 1001)
    assert np.all(amp[1, n1:] == 2001)
    assert np.all(dig[0, :n1] == 1) and np.all(dig[0, n1:] == 2)
    # The merged file is the array plus a small HDF5 header, not a
    # stretched copy of an hour-long recording.
    assert out.stat().st_size < amp_bytes + dig.nbytes + 1024 * 1024


def test_time_major_chunks_copy_one_channel(tmp_path):
    n_ch, n_time = 3, 1000
    amp = np.arange(n_time * n_ch, dtype=np.int16).reshape(n_time, n_ch)
    path = tmp_path / "time_major.mat"
    with h5py.File(path, "w") as h5:
        h5.create_dataset("amplifier_data", data=amp, chunks=(n_time, 1))
    out_path = tmp_path / "out.h5"
    with h5py.File(path, "r") as src, h5py.File(out_path, "w") as out:
        wrapped = _Counting(src["amplifier_data"])
        dest = out.create_dataset(
            "amplifier_data", shape=(n_time, 2), dtype=amp.dtype
        )
        merge.copy_dataset(wrapped, 0, [2, 0], dest, 0, label="time")
        assert len(wrapped.keys) == 2
        got = np.asarray(out["amplifier_data"][:])
    assert np.array_equal(got[:, 0], amp[:, 2])
    assert np.array_equal(got[:, 1], amp[:, 0])


def test_refuses_an_array_larger_than_the_raw_files():
    merge.assert_output_fits("amplifier_data", 1000, 1000, 800)
    with pytest.raises(RuntimeError, match="source arrays"):
        merge.assert_output_fits("amplifier_data", 2000, 1000, 800)
    gib = 1024 ** 3
    with pytest.raises(RuntimeError, match="raw files"):
        merge.assert_output_fits("amplifier_data", 10 * gib, 10 * gib, gib)


def test_write_continuous_reads_a_channel_chunk_once(tmp_path):
    n_time = 5000
    amp = np.zeros((2, n_time), dtype=np.int16)
    amp[0, :] = 1000
    amp[1, :] = -2000
    path = tmp_path / "merged.mat"
    with h5py.File(path, "w") as h5:
        h5.create_dataset(
            "amplifier_data", data=amp, chunks=(1, n_time), compression="gzip"
        )
    with h5py.File(path, "r") as h5:
        wrapped = _Counting(h5["amplifier_data"])
        pieces = []
        merge.visit_channel(wrapped, 1, 1, lambda pos, piece: pieces.append((pos, piece.copy())))
        assert len(wrapped.keys) == 1
        assert _covered(wrapped.keys[0], 1, n_time) == n_time
        assert pieces[0][0] == 0
        assert np.all(pieces[0][1] == -2000)
    out = tmp_path / "continuous.h5"
    combinato_step1.write_continuous(path, 0, 1, out)
    with h5py.File(out, "r") as h5:
        data = np.asarray(h5["data"])
        sr = float(np.asarray(h5["sr"]).ravel()[0])
    assert sr == 30000.0
    assert data.shape == (n_time,)
    assert np.allclose(data, np.float32(1000) * combinato_step1.SCALE_TO_UV)


def test_early_merge_jobs_are_one_session_each():
    assert merge.EARLY_MERGE_JOBS == len(EARLY_SESSIONS) == 12
    seen = []
    for job in range(1, 13):
        chosen = merge.early_slice(job, 12)
        assert len(chosen) == 1
        seen.append((chosen[0][0], chosen[0][1]))
    assert seen[0] == ("sub-004", "ses-01")
    assert seen[3] == ("sub-005", "ses-01")
    assert seen[-1] == ("sub-006", "ses-03")
    assert len(seen) == len(set(seen)) == 12
    assert merge.parse_args(["merge_subject_mats.py", "early", "4", "12"]) == ("early", 4, 12)
    assert merge.parse_args(["merge_subject_mats.py", "early"]) == ("early", None, None)
    with pytest.raises(SystemExit):
        merge.parse_args(["merge_subject_mats.py", "early", "13", "12"])
    with pytest.raises(SystemExit):
        merge.parse_args(["merge_subject_mats.py", "early", "1"])


def test_finished_session_is_skipped(tmp_path, capsys):
    names = [f"A-{i:03d}" for i in range(80)]
    src = tmp_path / "raw" / "Temp_a.mat"
    amp, dig = chunk(80, 4, 1)
    write_hdf5(src, amp, names, dig)
    root = tmp_path / "out"
    sessions = [("sub-004", "ses-01", [src])]
    assert merge.merge_early(root, sessions)
    out = session_output_path("sub-004", "ses-01", root)
    assert "[WROTE]" in capsys.readouterr().out
    assert merge.early_output_ready(out, ["Temp_a.mat"], "sub-004")
    assert not merge.early_output_ready(out, ["other.mat"], "sub-004")
    mtime = out.stat().st_mtime_ns
    assert merge.merge_early(root, sessions, job=1, n_jobs=12)
    text = capsys.readouterr().out
    assert f"[SKIP] {out} is already the merged file" in text
    assert "[JOB] 1/12 sessions=1" in text
    assert out.stat().st_mtime_ns == mtime


def test_sbatch_arrays_stay_separate():
    folder = Path(__file__).resolve().parent
    early = (folder / "combinato_step1_sub004_006.sbatch").read_text()
    current = (folder / "combinato_step1.sbatch").read_text()
    assert "#SBATCH --array=1-96%8" in early
    assert 'python combinato_step1.py "${SLURM_ARRAY_TASK_ID}" 96 early' in early
    assert "#SBATCH --time=08:00:00" in early
    assert "#SBATCH --partition=gpu3node" in early
    assert "#SBATCH --nodelist=gpu05" in early
    assert "#SBATCH --array=1-38%8" in current
    assert 'python combinato_step1.py "${SLURM_ARRAY_TASK_ID}" 38' in current
    assert "early" not in current
    merge_job = (folder / "merge_early_sub004_006.sbatch").read_text()
    assert "#SBATCH --array=1-12%1" in merge_job
    assert "#SBATCH --cpus-per-task=1" in merge_job
    assert "#SBATCH --mem=8G" in merge_job
    assert "#SBATCH --time=04:00:00" in merge_job
    assert 'python merge_subject_mats.py early "${SLURM_ARRAY_TASK_ID}" 12' in merge_job
    assert "sbatch merge_early_sub004_006.sbatch" in early
    assert "sub013" not in early
    assert "sub013" not in current
    assert "sub013" not in merge_job


def test_sub013_map_is_one_based_and_keeps_the_four_banks():
    numbers, regions = wanted("sub-013")
    assert numbers == list(range(1, 65))
    assert regions[:16] == ["ATL"] * 16
    assert regions[16:32] == ["HG"] * 16
    assert regions[32:48] == ["VmPFC"] * 16
    assert regions[48:] == ["Amygdala"] * 16
    assert merge.SUB013_RAW == Path(
        "/share/workspace3/ieeg/micro/gzw/1123/Temp_261123_160534"
    )
    assert merge.parse_args(["merge_subject_mats.py", "sub013"]) == ("sub013", None, None)
    assert merge.parse_args(["merge_subject_mats.py", "sub-013"]) == ("sub013", None, None)
    assert merge.parse_args(["merge_subject_mats.py"]) == ("all", None, None)
    assert merge.parse_args(["merge_subject_mats.py", "early"]) == ("early", None, None)
    with pytest.raises(SystemExit):
        merge.parse_args(["merge_subject_mats.py", "sub013", "1", "8"])


def test_sub013_mats_follow_the_temp_timestamp(tmp_path):
    folder = tmp_path / "Temp_261123_160534"
    later = folder / "Temp_261123_161534.mat"
    earlier = folder / "nested" / "Temp_261123_160534.mat"
    loose = folder / "extra.mat"
    partial = folder / "Temp_261123_162534.mat.partial"
    for path in (later, earlier, loose, partial):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"mat")
    found = merge.mats_in_folder(folder)
    assert [path.name for path in found] == [
        "Temp_261123_160534.mat",
        "Temp_261123_161534.mat",
        "extra.mat",
    ]
    assert merge.mats_in_folder(tmp_path / "missing") is None


def test_sub013_merge_writes_its_own_file_and_skips_a_rerun(tmp_path, capsys):
    names = [f"A-{i:03d}" for i in range(1, 81)]
    folder = tmp_path / "raw"
    first = folder / "Temp_261123_161534.mat"
    second = folder / "nested" / "Temp_261123_160534.mat"
    amp1, dig1 = chunk(80, 5, 1)
    amp2, dig2 = chunk(80, 7, 2)
    write_hdf5(first, amp1, names, dig1)
    write_hdf5(second, amp2, names, dig2)
    root = tmp_path / "out"
    assert merge.merge_sub013(root, folder)
    out = root / "sub-013" / "sub-013.mat"
    amp, numbers, regions, sources, dig = read_merged(out)
    assert sources == ["Temp_261123_160534.mat", "Temp_261123_161534.mat"]
    assert numbers == list(range(1, 81))
    assert regions[0] == "ATL" and regions[16] == "HG"
    assert regions[32] == "VmPFC" and regions[48] == "Amygdala"
    assert regions[64] == ""
    assert amp.shape == (80, 12)
    assert np.all(amp[0, :7] == 2000)
    assert np.all(amp[0, 7:] == 1000)
    assert dig.shape == (2, 12)
    assert not (root / "sub-004").exists()
    text = capsys.readouterr().out
    assert "\nsub-013\n" in text
    assert "sub-013 None" not in text
    mtime = out.stat().st_mtime_ns
    assert merge.merge_sub013(root, folder)
    skipped = capsys.readouterr().out
    assert f"[SKIP] {out} is already the merged file" in skipped
    assert out.stat().st_mtime_ns == mtime


def test_sub013_one_file_is_converted_and_a_vanished_wire_is_dropped(tmp_path, capsys):
    names = [f"A-{i:03d}" for i in range(1, 65)]
    folder = tmp_path / "one"
    src = folder / "Temp_261123_160534.mat"
    write_hdf5(src, chunk(64, 4, 3)[0], names)
    root = tmp_path / "out"
    assert merge.merge_sub013(root, folder)
    amp, numbers, regions, sources, _dig = read_merged(root / "sub-013" / "sub-013.mat")
    assert sources == ["Temp_261123_160534.mat"]
    assert numbers == list(range(1, 65))
    assert regions[0] == "ATL" and regions[-1] == "Amygdala"
    assert amp.shape == (64, 4)

    full = names
    short = [name for name in full if name != "A-008"]
    pair = tmp_path / "pair"
    first = pair / "Temp_261123_160534.mat"
    second = pair / "Temp_261123_161534.mat"
    write_hdf5(first, chunk(64, 4, 1)[0], full)
    write_hdf5(second, chunk(63, 5, 2)[0], short)
    assert merge.merge_sub013(tmp_path / "dropped", pair)
    text = capsys.readouterr().out
    assert "recording Temp_261123_161534.mat is missing channel A-008" in text
    _amp, numbers, regions, _sources, _dig = read_merged(
        tmp_path / "dropped" / "sub-013" / "sub-013.mat"
    )
    assert 8 not in numbers
    assert len(numbers) == 63
    assert regions[numbers.index(1)] == "ATL"


def test_sub013_step1_sorts_eight_channels_per_job(tmp_path):
    write_stub(tmp_path / "sub-013" / "sub-013.mat", "sub-013")
    write_stub(tmp_path / "sub-007" / "sub-007.mat", "sub-007")
    write_stub(session_output_path("sub-004", "ses-01", tmp_path), "sub-004")
    tasks = combinato_step1.collect_tasks(tmp_path, "sub013")
    assert len(tasks) == combinato_step1.SUB013_CHANNELS == 64
    assert combinato_step1.SUB013_JOBS == 8
    assert {task[0] for task in tasks} == {"sub-013"}
    assert [task[1] for task in tasks] == list(range(1, 65))
    assert all(task[0] != "sub-013" for task in combinato_step1.collect_tasks(tmp_path, "v2"))
    assert all(task[0] != "sub-013" for task in combinato_step1.collect_tasks(tmp_path, "early"))

    seen = []
    for job in range(1, 9):
        chosen = combinato_step1.slice_tasks(tasks, job, 8)
        assert len(chosen) == 8
        seen.extend(task[1] for task in chosen)
    assert seen == list(range(1, 65))

    calls = []

    def boom(cmd, cwd):
        calls.append(cmd)

    result = tmp_path / "results"
    for number in range(1, 9):
        overview = result / "sub-013" / f"A-{number:03d}" / "overview"
        overview.mkdir(parents=True)
        (overview / "done.png").write_bytes(b"png")
    combinato_step1.main(
        ["combinato_step1.py", "1", "8", "sub013"],
        data_root=tmp_path,
        result_root=result,
        run_cmd=boom,
    )
    assert calls == []
    assert combinato_step1.parse_job(["combinato_step1.py", "3", "8", "sub013"]) == (
        3,
        8,
        "sub013",
    )
    with pytest.raises(SystemExit):
        combinato_step1.parse_job(["combinato_step1.py", "1", "8", "later"])


def test_sub013_sbatch_files_run_only_that_subject():
    folder = Path(__file__).resolve().parent
    merge_job = (folder / "merge_sub013.sbatch").read_text()
    step = (folder / "combinato_step1_sub013.sbatch").read_text()
    assert "#SBATCH --job-name=word-boun-merge-013" in merge_job
    assert "#SBATCH --cpus-per-task=1" in merge_job
    assert "#SBATCH --mem=8G" in merge_job
    assert "#SBATCH --time=04:00:00" in merge_job
    assert "#SBATCH --partition=gpu3node" in merge_job
    assert "#SBATCH --nodelist=gpu05" in merge_job
    assert "python merge_subject_mats.py sub013" in merge_job
    assert "early" not in merge_job
    assert "merge_sub013_%j" in merge_job
    assert "#SBATCH --job-name=word-boun-step1-013" in step
    assert "#SBATCH --array=1-8%8" in step
    assert "#SBATCH --cpus-per-task=8" in step
    assert "#SBATCH --mem=8G" in step
    assert "#SBATCH --time=08:00:00" in step
    assert 'python combinato_step1.py "${SLURM_ARRAY_TASK_ID}" 8 sub013' in step
    assert "sbatch merge_sub013.sbatch" in step
    assert "sub013_%A_%a" in step
    assert "early" not in step

