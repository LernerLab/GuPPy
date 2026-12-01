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
from guppy.utils.utils import GroupMember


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
        members=[GroupMember(run_folder=str(session1)), GroupMember(run_folder=str(session2))],
        event="event_lever",
        group_folder=str(group_folder),
        inputParameters=input_parameters,
    )

    assert wrote_psth is True
    result = pd.read_hdf(group_folder / "event_lever_dms_z_score_dms.h5", key="df", mode="r")
    np.testing.assert_allclose(result["session1/output_1"].values, np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(result["session2/output_1"].values, np.array([3.0, 4.0, 5.0]))
    # Group mean is the across-session mean; err is the SEM over the 2 sessions:
    # mean = [2, 3, 4], std (population, ddof=0) = 1.0 → 1.0 / sqrt(2) ≈ 0.7071068
    np.testing.assert_allclose(result["mean"].values, np.array([2.0, 3.0, 4.0]), atol=1e-6)
    np.testing.assert_allclose(result["err"].values, np.full(3, 0.7071068), atol=1e-6)
    np.testing.assert_allclose(result["timestamps"].values, np.array([0.0, 1.0, 2.0]))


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
        members=[GroupMember(run_folder=str(session))],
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
        members=[GroupMember(run_folder=str(session))],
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
        members=[GroupMember(run_folder=str(session1)), GroupMember(run_folder=str(session2))],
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
        members=[GroupMember(run_folder=str(session))],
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
        members=[GroupMember(run_folder=str(session1)), GroupMember(run_folder=str(session2))],
        event="event_lever",
        group_folder=str(group_folder),
        inputParameters={"selectForComputePsth": "z_score", "output_root_folder": str(tmp_path)},
    )

    averaged = pd.read_hdf(
        group_folder / "cross_correlation_output" / "corr_event_lever_z_score_dms_nac.h5", key="df", mode="r"
    )
    np.testing.assert_allclose(averaged["session1/output_1"].values, np.array([1.0, 2.0, 3.0]), atol=1e-6)
    np.testing.assert_allclose(averaged["session2/output_1"].values, np.array([3.0, 4.0, 5.0]), atol=1e-6)
    # Across-member mean, and the SEM over the 2 members: std (ddof=0) = 1.0 -> 1.0 / sqrt(2)
    np.testing.assert_allclose(averaged["mean"].values, np.array([2.0, 3.0, 4.0]), atol=1e-6)
    np.testing.assert_allclose(averaged["err"].values, np.full(3, 0.7071068), atol=1e-6)
    np.testing.assert_allclose(averaged["timestamps"].values, np.array([0.0, 1.0, 2.0]))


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
        members=[GroupMember(run_folder=str(session1)), GroupMember(run_folder=str(session2))],
        event="event_lever",
        group_folder=str(group_folder),
        inputParameters={"selectForComputePsth": "z_score", "output_root_folder": str(tmp_path)},
    )

    assert (group_folder / "event_lever_regionA_z_score_regionA.h5").exists()
    assert (group_folder / "event_lever_regionB_z_score_regionB.h5").exists()


def test_average_psth_for_group_pools_two_animals_of_one_run_with_another_runs_site(tmp_path, group_folder):
    """Each animal of a two-animal run is its own member, averaged with a single-animal run's site."""
    pair = tmp_path / "pair" / "output_1"
    single = tmp_path / "single" / "output_1"
    pair.mkdir(parents=True)
    single.mkdir(parents=True)
    (pair / "z_score_dms_a.hdf5").touch()
    (pair / "z_score_dms_b.hdf5").touch()
    (single / "z_score_dms.hdf5").touch()

    columns = ["trial1", "timestamps"]
    timestamps = [0.0, 1.0, 2.0]
    create_Df_for_psth(
        str(pair), "event_lever_dms_a", "z_score_dms_a", np.array([[1.0, 1.0, 1.0], timestamps]), columns=columns
    )
    create_Df_for_psth(
        str(pair), "event_lever_dms_b", "z_score_dms_b", np.array([[2.0, 2.0, 2.0], timestamps]), columns=columns
    )
    create_Df_for_psth(
        str(single), "event_lever_dms", "z_score_dms", np.array([[6.0, 6.0, 6.0], timestamps]), columns=columns
    )

    wrote_psth = average_psth_for_group(
        members=[
            GroupMember(run_folder=str(pair), recording_sites={"dms_a": "dms"}),
            GroupMember(run_folder=str(pair), recording_sites={"dms_b": "dms"}),
            GroupMember(run_folder=str(single)),
        ],
        event="event_lever",
        group_folder=str(group_folder),
        inputParameters={"selectForComputePsth": "z_score", "output_root_folder": str(tmp_path)},
    )

    assert wrote_psth is True
    assert sorted(path.name for path in group_folder.iterdir()) == ["event_lever_dms_z_score_dms.h5"]
    result = pd.read_hdf(group_folder / "event_lever_dms_z_score_dms.h5", key="df", mode="r")
    np.testing.assert_allclose(result["pair/output_1 (dms_a)"].values, np.array([1.0, 1.0, 1.0]))
    np.testing.assert_allclose(result["pair/output_1 (dms_b)"].values, np.array([2.0, 2.0, 2.0]))
    np.testing.assert_allclose(result["single/output_1"].values, np.array([6.0, 6.0, 6.0]))
    # Three members, not two runs: mean of [1, 2, 6] = 3
    np.testing.assert_allclose(result["mean"].values, np.full(3, 3.0), atol=1e-6)


def test_average_psth_for_group_correlates_only_sites_of_one_animal(tmp_path, group_folder):
    """A two-animal run's cross-animal correlation is left out; each animal's own pair is renamed."""
    pair = tmp_path / "pair" / "output_1"
    pair.mkdir(parents=True)
    correlation_folder = pair / "cross_correlation_output"
    correlation_folder.mkdir()
    for site in ["dms_a", "dms_b", "nac_a"]:
        (pair / f"z_score_{site}.hdf5").touch()
    # Three sites give the circular pairs (dms_a, dms_b), (dms_b, nac_a) and (nac_a, dms_a).
    for name, value in [("dms_a_dms_b", 1.0), ("dms_b_nac_a", 2.0), ("nac_a_dms_a", 3.0)]:
        create_Df_for_cross_correlation(
            str(correlation_folder),
            "corr_event_lever",
            "z_score_" + name,
            np.array([[value, value, value], [0.0, 1.0, 2.0]]),
            columns=["trial1", "timestamps"],
        )

    average_psth_for_group(
        members=[GroupMember(run_folder=str(pair), recording_sites={"nac_a": "nac", "dms_a": "dms"})],
        event="event_lever",
        group_folder=str(group_folder),
        inputParameters={"selectForComputePsth": "z_score", "output_root_folder": str(tmp_path)},
    )

    assert sorted(path.name for path in (group_folder / "cross_correlation_output").iterdir()) == [
        "corr_event_lever_z_score_nac_dms.h5"
    ]
    averaged = pd.read_hdf(
        group_folder / "cross_correlation_output" / "corr_event_lever_z_score_nac_dms.h5", key="df", mode="r"
    )
    np.testing.assert_allclose(averaged["mean"].values, np.full(3, 3.0), atol=1e-6)


def test_average_psth_for_group_keeps_each_correlated_pair_in_its_own_file(tmp_path, group_folder):
    """With three recording sites, each correlated pair is averaged into a file of its own."""
    session = tmp_path / "session1" / "output_1"
    session.mkdir(parents=True)
    correlation_folder = session / "cross_correlation_output"
    correlation_folder.mkdir()
    for site in ["a", "b", "c"]:
        (session / f"z_score_{site}.hdf5").touch()
    for name, value in [("a_b", 1.0), ("b_c", 2.0), ("c_a", 3.0)]:
        create_Df_for_cross_correlation(
            str(correlation_folder),
            "corr_event_lever",
            "z_score_" + name,
            np.array([[value, value, value], [0.0, 1.0, 2.0]]),
            columns=["trial1", "timestamps"],
        )

    average_psth_for_group(
        members=[GroupMember(run_folder=str(session))],
        event="event_lever",
        group_folder=str(group_folder),
        inputParameters={"selectForComputePsth": "z_score", "output_root_folder": str(tmp_path)},
    )

    for name, value in [("a_b", 1.0), ("b_c", 2.0), ("c_a", 3.0)]:
        averaged = pd.read_hdf(
            group_folder / "cross_correlation_output" / f"corr_event_lever_z_score_{name}.h5", key="df", mode="r"
        )
        np.testing.assert_allclose(averaged["session1/output_1"].values, np.full(3, value), atol=1e-6)
