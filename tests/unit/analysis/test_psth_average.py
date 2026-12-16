from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from guppy.analysis.psth_average import (
    average_psth_for_group,
    psth_shape_check,
    read_Df_area_peak,
)
from guppy.analysis.psth_utils import (
    create_Df_for_cross_correlation,
    create_Df_for_psth,
)


def test_psth_shape_check_all_same_length_returns_unchanged():
    arrays = [np.ones(10), np.ones(10) * 2, np.ones(10) * 3]
    result = psth_shape_check(arrays)
    np.testing.assert_array_equal(result[0], np.ones(10))
    np.testing.assert_array_equal(result[1], np.ones(10) * 2)
    np.testing.assert_array_equal(result[2], np.ones(10) * 3)


def test_psth_shape_check_shorter_arrays_padded_with_nan():
    # First array (length 8) padded to match last element (length 10);
    # original 8 values are preserved; padding slots are NaN
    arrays = [np.ones(8), np.ones(10)]
    result = psth_shape_check(arrays)
    np.testing.assert_array_equal(result[0][:8], np.ones(8))
    assert np.all(np.isnan(result[0][8:]))
    np.testing.assert_array_equal(result[1], np.ones(10))


def test_psth_shape_check_longer_arrays_truncated():
    # First array (length 15) truncated to match last element (length 10)
    arrays = [np.ones(15), np.ones(10)]
    result = psth_shape_check(arrays)
    np.testing.assert_array_equal(result[0], np.ones(10))
    np.testing.assert_array_equal(result[1], np.ones(10))


def test_psth_shape_check_uses_last_element_length_not_maximum():
    # Lengths [10, 8, 12] → canonical length is 12 (the last element, not the max)
    # First array padded by 2, second padded by 4, third unchanged
    arrays = [np.ones(10), np.ones(8), np.ones(12)]
    result = psth_shape_check(arrays)
    np.testing.assert_array_equal(result[0][:10], np.ones(10))
    assert np.all(np.isnan(result[0][10:]))
    np.testing.assert_array_equal(result[1][:8], np.ones(8))
    assert np.all(np.isnan(result[1][8:]))
    np.testing.assert_array_equal(result[2], np.ones(12))


def test_psth_shape_check_last_element_shorter_truncates_longer_earlier_arrays():
    # Lengths [12, 10, 8] → canonical length is 8 (the last element)
    arrays = [np.ones(12), np.ones(10), np.ones(8)]
    result = psth_shape_check(arrays)
    np.testing.assert_array_equal(result[0], np.ones(8))
    np.testing.assert_array_equal(result[1], np.ones(8))
    np.testing.assert_array_equal(result[2], np.ones(8))


def test_psth_shape_check_single_element_returned_unchanged():
    arrays = [np.array([1.0, 2.0, 3.0])]
    result = psth_shape_check(arrays)
    np.testing.assert_array_equal(result[0], np.array([1.0, 2.0, 3.0]))


def test_psth_shape_check_preserves_values_of_unchanged_arrays():
    data = np.arange(10, dtype=float)
    arrays = [data.copy(), np.ones(10)]
    result = psth_shape_check(arrays)
    np.testing.assert_array_equal(result[0], data)


# ── read_Df_area_peak ─────────────────────────────────────────────────────────


def test_read_df_area_peak_returns_dataframe_with_expected_values(tmp_path):
    # Write a peak_AUC file and verify read_Df_area_peak returns it correctly
    name = "event_lever_z_score_dms"
    data = np.array([[1.0, 2.0], [3.0, 4.0]])
    df_written = pd.DataFrame(data, index=["session1", "session2"], columns=["peak", "area"])
    df_written.to_hdf(tmp_path / f"peak_AUC_{name}.h5", key="df", mode="w")

    result = read_Df_area_peak(str(tmp_path), name)

    np.testing.assert_allclose(result["peak"].values, np.array([1.0, 3.0]))
    np.testing.assert_allclose(result["area"].values, np.array([2.0, 4.0]))


# ── average_psth_for_group ────────────────────────────────────────────────────


@pytest.fixture
def group_folder(tmp_path):
    folder = tmp_path / "saline_group"
    folder.mkdir()
    return folder


def test_average_psth_for_group_averages_the_members_means(tmp_path, group_folder):
    session1 = tmp_path / "session1" / "output_1"
    session2 = tmp_path / "session2" / "output_1"
    session1.mkdir(parents=True)
    session2.mkdir(parents=True)

    # Stub HDF5 files so the recording-site glob finds them
    (session1 / "z_score_dms.hdf5").touch()
    (session2 / "z_score_dms.hdf5").touch()

    # One trial row + timestamps row, 3 timepoints. create_Df_for_psth derives each
    # session's "mean" column from its single trial, so the members' means are the
    # trial rows themselves: [1, 2, 3] and [3, 4, 5].
    columns = ["trial1", "timestamps"]
    create_Df_for_psth(
        str(session1), "event_lever_dms", "z_score_dms", np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 2.0]]), columns=columns
    )
    create_Df_for_psth(
        str(session2), "event_lever_dms", "z_score_dms", np.array([[3.0, 4.0, 5.0], [0.0, 1.0, 2.0]]), columns=columns
    )

    input_parameters = {"selectForComputePsth": "z_score", "output_root_folder": str(tmp_path)}
    wrote_psth = average_psth_for_group(
        member_run_folders=[str(session1), str(session2)],
        member_units={folder: Path(folder).parent.name for folder in [str(session1), str(session2)]},
        event="event_lever",
        group_folder=str(group_folder),
        inputParameters=input_parameters,
    )

    assert wrote_psth is True
    result = pd.read_hdf(group_folder / "event_lever_dms_z_score_dms.h5", key="df", mode="r")
    np.testing.assert_allclose(result["session1"].values, np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(result["session2"].values, np.array([3.0, 4.0, 5.0]))
    # Group mean is the across-session mean; err is the SEM over the 2 sessions:
    # mean = [2, 3, 4], std (population, ddof=0) = 1.0 → 1.0 / sqrt(2) ≈ 0.7071068
    np.testing.assert_allclose(result["mean"].values, np.array([2.0, 3.0, 4.0]), atol=1e-6)
    np.testing.assert_allclose(result["err"].values, np.full(3, 0.7071068), atol=1e-6)
    np.testing.assert_allclose(result["timestamps"].values, np.array([0.0, 1.0, 2.0]))


def test_average_psth_for_group_binned_trial_error_is_the_standard_error_across_members(tmp_path, group_folder):
    # Each member holds two binned-trial columns, each constant over 2 timepoints. Across the
    # three members, bin (0-5) takes the values 1, 2, 3 and bin (5-10) takes 2, 4, 6.
    member_bins = [(1.0, 2.0), (2.0, 4.0), (3.0, 6.0)]
    member_run_folders = []
    for index, (first_bin, second_bin) in enumerate(member_bins, start=1):
        member = tmp_path / f"session{index}" / "output_1"
        member.mkdir(parents=True)
        (member / "z_score_dms.hdf5").touch()
        psth = pd.DataFrame(
            {
                "trial1": [first_bin, first_bin],
                "bin_(0-5)": [first_bin, first_bin],
                "bin_(5-10)": [second_bin, second_bin],
                "timestamps": [0.0, 1.0],
                "mean": [first_bin, first_bin],
                "err": [0.0, 0.0],
            }
        )
        psth.to_hdf(member / "event_lever_dms_z_score_dms.h5", key="df", mode="w")
        member_run_folders.append(str(member))

    average_psth_for_group(
        member_run_folders=member_run_folders,
        event="event_lever",
        group_folder=str(group_folder),
        inputParameters={"selectForComputePsth": "z_score", "output_root_folder": str(tmp_path)},
        member_units={folder: Path(folder).parent.name for folder in member_run_folders},
    )

    result = pd.read_hdf(group_folder / "event_lever_dms_z_score_dms.h5", key="df", mode="r")
    np.testing.assert_allclose(result["bin_(0-5)"].values, [2.0, 2.0])
    np.testing.assert_allclose(result["bin_(5-10)"].values, [4.0, 4.0])
    # Sample standard deviations 1 and 2, over the square root of the 3 members.
    np.testing.assert_allclose(result["bin_err_(0-5)"].values, [0.5773503, 0.5773503], atol=1e-6)
    np.testing.assert_allclose(result["bin_err_(5-10)"].values, [1.1547005, 1.1547005], atol=1e-6)


def test_average_psth_for_group_writes_into_the_given_group_folder(tmp_path, group_folder):
    session = tmp_path / "session1" / "output_1"
    session.mkdir(parents=True)
    (session / "z_score_dms.hdf5").touch()
    create_Df_for_psth(
        str(session),
        "event_lever_dms",
        "z_score_dms",
        np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 2.0]]),
        columns=["trial1", "timestamps"],
    )

    average_psth_for_group(
        member_run_folders=[str(session)],
        member_units={folder: Path(folder).parent.name for folder in [str(session)]},
        event="event_lever",
        group_folder=str(group_folder),
        inputParameters={"selectForComputePsth": "z_score", "output_root_folder": str(tmp_path)},
    )

    assert (group_folder / "event_lever_dms_z_score_dms.h5").exists()
    # Nothing is written to an "average" directory beside the members any more.
    assert not (tmp_path / "average").exists()


def test_average_psth_for_group_reports_false_when_no_member_has_the_event(tmp_path, group_folder):
    session = tmp_path / "session1" / "output_1"
    session.mkdir(parents=True)
    (session / "z_score_dms.hdf5").touch()

    wrote_psth = average_psth_for_group(
        member_run_folders=[str(session)],
        member_units={folder: Path(folder).parent.name for folder in [str(session)]},
        event="event_never_recorded",
        group_folder=str(group_folder),
        inputParameters={"selectForComputePsth": "z_score", "output_root_folder": str(tmp_path)},
    )

    assert wrote_psth is False
    assert not (group_folder / "event_never_recorded_dms_z_score_dms.h5").exists()


def test_average_psth_for_group_dff_mode_averages_the_dff_files(tmp_path, group_folder):
    session1 = tmp_path / "session1" / "output_1"
    session2 = tmp_path / "session2" / "output_1"
    session1.mkdir(parents=True)
    session2.mkdir(parents=True)

    # A z-score trace is present but must be ignored in dff mode.
    for session in (session1, session2):
        (session / "z_score_dms.hdf5").touch()
        (session / "dff_dms.hdf5").touch()

    columns = ["trial1", "timestamps"]
    create_Df_for_psth(
        str(session1), "event_lever_dms", "dff_dms", np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 2.0]]), columns=columns
    )
    create_Df_for_psth(
        str(session2), "event_lever_dms", "dff_dms", np.array([[3.0, 4.0, 5.0], [0.0, 1.0, 2.0]]), columns=columns
    )

    wrote_psth = average_psth_for_group(
        member_run_folders=[str(session1), str(session2)],
        member_units={folder: Path(folder).parent.name for folder in [str(session1), str(session2)]},
        event="event_lever",
        group_folder=str(group_folder),
        inputParameters={"selectForComputePsth": "dff", "output_root_folder": str(tmp_path)},
    )

    assert wrote_psth is True
    assert not (group_folder / "event_lever_dms_z_score_dms.h5").exists()
    result = pd.read_hdf(group_folder / "event_lever_dms_dff_dms.h5", key="df", mode="r")
    np.testing.assert_allclose(result["mean"].values, np.array([2.0, 3.0, 4.0]), atol=1e-6)


def test_average_psth_for_group_both_modes_averages_z_score_and_dff(tmp_path, group_folder):
    session = tmp_path / "session1" / "output_1"
    session.mkdir(parents=True)
    (session / "z_score_dms.hdf5").touch()
    (session / "dff_dms.hdf5").touch()

    columns = ["trial1", "timestamps"]
    create_Df_for_psth(
        str(session), "event_lever_dms", "z_score_dms", np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 2.0]]), columns=columns
    )
    create_Df_for_psth(
        str(session), "event_lever_dms", "dff_dms", np.array([[7.0, 8.0, 9.0], [0.0, 1.0, 2.0]]), columns=columns
    )

    wrote_psth = average_psth_for_group(
        member_run_folders=[str(session)],
        member_units={folder: Path(folder).parent.name for folder in [str(session)]},
        event="event_lever",
        group_folder=str(group_folder),
        inputParameters={"selectForComputePsth": "both", "output_root_folder": str(tmp_path)},
    )

    assert wrote_psth is True
    z_score_result = pd.read_hdf(group_folder / "event_lever_dms_z_score_dms.h5", key="df", mode="r")
    dff_result = pd.read_hdf(group_folder / "event_lever_dms_dff_dms.h5", key="df", mode="r")
    np.testing.assert_allclose(z_score_result["mean"].values, np.array([1.0, 2.0, 3.0]), atol=1e-6)
    np.testing.assert_allclose(dff_result["mean"].values, np.array([7.0, 8.0, 9.0]), atol=1e-6)


def test_average_psth_for_group_averages_the_members_cross_correlations(tmp_path, group_folder):
    """Two recording sites give one correlated pair, whose per-member results are averaged."""
    session1 = tmp_path / "session1" / "output_1"
    session2 = tmp_path / "session2" / "output_1"
    session1.mkdir(parents=True)
    session2.mkdir(parents=True)

    for session, first_lag_values in ((session1, [1.0, 2.0, 3.0]), (session2, [3.0, 4.0, 5.0])):
        (session / "z_score_dms.hdf5").touch()
        (session / "z_score_nac.hdf5").touch()
        correlation_folder = session / "cross_correlation_output"
        correlation_folder.mkdir()
        create_Df_for_cross_correlation(
            str(correlation_folder),
            "corr_event_lever",
            "z_score_dms_nac",
            np.array([first_lag_values, [0.0, 1.0, 2.0]]),
            columns=["trial1", "timestamps"],
        )

    average_psth_for_group(
        member_run_folders=[str(session1), str(session2)],
        member_units={folder: Path(folder).parent.name for folder in [str(session1), str(session2)]},
        event="event_lever",
        group_folder=str(group_folder),
        inputParameters={"selectForComputePsth": "z_score", "output_root_folder": str(tmp_path)},
    )

    averaged = pd.read_hdf(
        group_folder / "cross_correlation_output" / "corr_event_lever_z_score_dms_nac.h5", key="df", mode="r"
    )
    np.testing.assert_allclose(averaged["session1"].values, np.array([1.0, 2.0, 3.0]), atol=1e-6)
    np.testing.assert_allclose(averaged["session2"].values, np.array([3.0, 4.0, 5.0]), atol=1e-6)
    # Across-member mean, and the SEM over the 2 members: std (ddof=0) = 1.0 -> 1.0 / sqrt(2)
    np.testing.assert_allclose(averaged["mean"].values, np.array([2.0, 3.0, 4.0]), atol=1e-6)
    np.testing.assert_allclose(averaged["err"].values, np.full(3, 0.7071068), atol=1e-6)
    np.testing.assert_allclose(averaged["timestamps"].values, np.array([0.0, 1.0, 2.0]))


def test_average_psth_for_group_averages_each_correlated_pair_into_its_own_file(tmp_path, group_folder):
    """Three recording sites give three correlated pairs, each averaged across members on its own."""
    session1 = tmp_path / "session1" / "output_1"
    session2 = tmp_path / "session2" / "output_1"
    # Pairs (a, b), (b, c) and the wrap-around (c, a); session2 holds each value plus 2.
    pair_values = {"a_b": 1.0, "b_c": 2.0, "c_a": 3.0}
    for session, offset in ((session1, 0.0), (session2, 2.0)):
        session.mkdir(parents=True)
        for site in ["a", "b", "c"]:
            (session / f"z_score_{site}.hdf5").touch()
        correlation_folder = session / "cross_correlation_output"
        correlation_folder.mkdir()
        for pair, value in pair_values.items():
            create_Df_for_cross_correlation(
                str(correlation_folder),
                "corr_event_lever",
                "z_score_" + pair,
                np.array([np.full(3, value + offset), [0.0, 1.0, 2.0]]),
                columns=["trial1", "timestamps"],
            )

    average_psth_for_group(
        member_run_folders=[str(session1), str(session2)],
        member_units={folder: Path(folder).parent.name for folder in [str(session1), str(session2)]},
        event="event_lever",
        group_folder=str(group_folder),
        inputParameters={"selectForComputePsth": "z_score", "output_root_folder": str(tmp_path)},
    )

    assert sorted(path.name for path in (group_folder / "cross_correlation_output").iterdir()) == [
        "corr_event_lever_z_score_a_b.h5",
        "corr_event_lever_z_score_b_c.h5",
        "corr_event_lever_z_score_c_a.h5",
    ]
    for pair, expected_mean in [("a_b", 2.0), ("b_c", 3.0), ("c_a", 4.0)]:
        averaged = pd.read_hdf(
            group_folder / "cross_correlation_output" / f"corr_event_lever_z_score_{pair}.h5", key="df", mode="r"
        )
        assert list(averaged.columns) == ["session1", "session2", "timestamps", "mean", "err"]
        np.testing.assert_allclose(averaged["mean"].values, np.full(3, expected_mean), atol=1e-6)


def test_average_psth_for_group_handles_non_overlapping_stores_without_indexerror(tmp_path, group_folder):
    """Sessions with entirely non-overlapping store_ids must not raise IndexError.

    Regression test for issue #274 — previously ``new_path`` was sized by the
    largest per-session file count, which could be smaller than the number of
    unique basenames and caused ``list index out of range`` at
    ``new_path[idx].append(path[i])``.
    """
    session1 = tmp_path / "session1" / "output_1"
    session2 = tmp_path / "session2" / "output_1"
    session1.mkdir(parents=True)
    session2.mkdir(parents=True)

    # Non-overlapping recording-site labels across sessions
    (session1 / "z_score_regionA.hdf5").touch()
    (session2 / "z_score_regionB.hdf5").touch()

    psth = np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 2.0]])
    columns = ["trial1", "timestamps"]
    create_Df_for_psth(str(session1), "event_lever_regionA", "z_score_regionA", psth, columns=columns)
    create_Df_for_psth(str(session2), "event_lever_regionB", "z_score_regionB", psth, columns=columns)

    average_psth_for_group(
        member_run_folders=[str(session1), str(session2)],
        member_units={folder: Path(folder).parent.name for folder in [str(session1), str(session2)]},
        event="event_lever",
        group_folder=str(group_folder),
        inputParameters={"selectForComputePsth": "z_score", "output_root_folder": str(tmp_path)},
    )

    assert (group_folder / "event_lever_regionA_z_score_regionA.h5").exists()
    assert (group_folder / "event_lever_regionB_z_score_regionB.h5").exists()


@pytest.fixture
def two_subject_sessions(tmp_path):
    """Three runs: two from subject m1 and one from subject m2, each with two binned-trial columns."""
    member_means = {"session1": [1.0, 2.0, 3.0], "session2": [3.0, 4.0, 5.0], "session3": [10.0, 10.0, 10.0]}
    member_bins = {"session1": 1.0, "session2": 3.0, "session3": 8.0}
    run_folders = []
    for session_name, mean in member_means.items():
        run_folder = tmp_path / session_name / "output_1"
        run_folder.mkdir(parents=True)
        (run_folder / "z_score_dms.hdf5").touch()
        # One trial, so the run's mean is that trial; the bin columns hold the run's binned-trial
        # means, the second bin twice the first.
        bin_value = member_bins[session_name]
        create_Df_for_psth(
            str(run_folder),
            "event_lever_dms",
            "z_score_dms",
            np.array([mean, [bin_value] * 3, [2 * bin_value] * 3, [0.0, 1.0, 2.0]]),
            columns=["trial1", "bin_(0-1)", "bin_(1-2)", "timestamps"],
        )
        run_folders.append(str(run_folder))
    member_units = dict(zip(run_folders, ["m1", "m1", "m2"], strict=False))
    return run_folders, member_units


def test_average_psth_for_group_averages_runs_within_subjects_first(tmp_path, group_folder, two_subject_sessions):
    run_folders, member_units = two_subject_sessions

    average_psth_for_group(
        member_run_folders=run_folders,
        member_units=member_units,
        event="event_lever",
        group_folder=str(group_folder),
        inputParameters={"selectForComputePsth": "z_score", "output_root_folder": str(tmp_path)},
    )

    result = pd.read_hdf(group_folder / "event_lever_dms_z_score_dms.h5", key="df", mode="r")
    assert list(result.columns) == [
        "m1",
        "m2",
        "bin_(0-1)",
        "bin_(1-2)",
        "bin_err_(0-1)",
        "bin_err_(1-2)",
        "timestamps",
        "mean",
        "err",
    ]
    np.testing.assert_allclose(result["m1"].values, np.array([2.0, 3.0, 4.0]))
    np.testing.assert_allclose(result["m2"].values, np.array([10.0, 10.0, 10.0]))
    # Mean and SEM over the 2 subjects, not the 3 runs: (2, 10) -> mean 6, std (ddof=0) 4 -> 4 / sqrt(2)
    np.testing.assert_allclose(result["mean"].values, np.array([6.0, 6.5, 7.0]), atol=1e-6)
    np.testing.assert_allclose(result["err"].values, np.array([2.8284271, 2.4748737, 2.1213203]), atol=1e-6)
    # Binned trials: subjects m1 = mean(1, 3) = 2 and m2 = 8 -> mean 5, sample std 4.2426 / sqrt(2) = 3
    np.testing.assert_allclose(result["bin_(0-1)"].values, np.full(3, 5.0), atol=1e-6)
    np.testing.assert_allclose(result["bin_err_(0-1)"].values, np.full(3, 3.0), atol=1e-6)
    # Second bin: m1 = mean(2, 6) = 4 and m2 = 16 -> mean 10, sample std 8.4853 / sqrt(2) = 6
    np.testing.assert_allclose(result["bin_(1-2)"].values, np.full(3, 10.0), atol=1e-6)
    np.testing.assert_allclose(result["bin_err_(1-2)"].values, np.full(3, 6.0), atol=1e-6)


def test_average_psth_for_group_binned_error_is_per_bin_across_members(tmp_path, group_folder, two_subject_sessions):
    run_folders, _ = two_subject_sessions

    average_psth_for_group(
        member_run_folders=run_folders,
        member_units={folder: Path(folder).parent.name for folder in run_folders},
        event="event_lever",
        group_folder=str(group_folder),
        inputParameters={"selectForComputePsth": "z_score", "output_root_folder": str(tmp_path)},
    )

    result = pd.read_hdf(group_folder / "event_lever_dms_z_score_dms.h5", key="df", mode="r")
    # Three runs (1, 3, 8): mean 4, sample std 3.6056, sem 3.6056 / sqrt(3) = 2.0817
    np.testing.assert_allclose(result["bin_(0-1)"].values, np.full(3, 4.0), atol=1e-6)
    np.testing.assert_allclose(result["bin_err_(0-1)"].values, np.full(3, 2.0816660), atol=1e-6)
    # Second bin (2, 6, 16): mean 8, sample std 7.2111, sem over its 3 runs 7.2111 / sqrt(3) = 4.1633
    np.testing.assert_allclose(result["bin_(1-2)"].values, np.full(3, 8.0), atol=1e-6)
    np.testing.assert_allclose(result["bin_err_(1-2)"].values, np.full(3, 4.1633320), atol=1e-6)


def test_average_psth_for_group_averages_cross_correlations_within_subjects(tmp_path, group_folder):
    run_folders = []
    for session_name, first_lag_values in (
        ("session1", [1.0, 2.0, 3.0]),
        ("session2", [3.0, 4.0, 5.0]),
        ("session3", [9.0, 9.0, 9.0]),
    ):
        run_folder = tmp_path / session_name / "output_1"
        run_folder.mkdir(parents=True)
        (run_folder / "z_score_dms.hdf5").touch()
        (run_folder / "z_score_nac.hdf5").touch()
        correlation_folder = run_folder / "cross_correlation_output"
        correlation_folder.mkdir()
        create_Df_for_cross_correlation(
            str(correlation_folder),
            "corr_event_lever",
            "z_score_dms_nac",
            np.array([first_lag_values, [0.0, 1.0, 2.0]]),
            columns=["trial1", "timestamps"],
        )
        run_folders.append(str(run_folder))

    average_psth_for_group(
        member_run_folders=run_folders,
        member_units=dict(zip(run_folders, ["m1", "m1", "m2"], strict=False)),
        event="event_lever",
        group_folder=str(group_folder),
        inputParameters={"selectForComputePsth": "z_score", "output_root_folder": str(tmp_path)},
    )

    averaged = pd.read_hdf(
        group_folder / "cross_correlation_output" / "corr_event_lever_z_score_dms_nac.h5", key="df", mode="r"
    )
    np.testing.assert_allclose(averaged["m1"].values, np.array([2.0, 3.0, 4.0]), atol=1e-6)
    np.testing.assert_allclose(averaged["m2"].values, np.array([9.0, 9.0, 9.0]), atol=1e-6)
    # Over the 2 subjects: (2, 9) -> mean 5.5, std (ddof=0) 3.5 -> 3.5 / sqrt(2)
    np.testing.assert_allclose(averaged["mean"].values, np.array([5.5, 6.0, 6.5]), atol=1e-6)
    np.testing.assert_allclose(averaged["err"].values, np.array([2.4748737, 2.1213203, 1.7677670]), atol=1e-6)
