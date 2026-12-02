import numpy as np
import pytest

from guppy.analysis.standard_io import (
    read_freq_and_amp_from_hdf5,
    write_freq_and_amp_to_hdf5,
)
from guppy.analysis.transients_average import average_transients_for_group
from guppy.utils.utils import GroupMember

# ── average_transients_for_group ──────────────────────────────────────────────


@pytest.fixture
def group_folder(tmp_path):
    folder = tmp_path / "saline_group"
    folder.mkdir()
    return folder


def test_average_transients_for_group_stacks_the_members_freq_and_amp(tmp_path, group_folder):
    session1 = tmp_path / "session1" / "output_1"
    session2 = tmp_path / "session2" / "output_1"
    session1.mkdir(parents=True)
    session2.mkdir(parents=True)

    # Stub files so glob("z_score_*") finds them
    (session1 / "z_score_dms.hdf5").touch()
    (session2 / "z_score_dms.hdf5").touch()

    # Write per-session freq/amp HDF5 files
    # session1: freq=2.0, amp=1.5; session2: freq=3.0, amp=2.5
    write_freq_and_amp_to_hdf5(
        str(session1),
        np.array([[2.0, 1.5]]),
        "z_score_dms",
        index=["session1"],
        columns=["freq (events/min)", "amplitude"],
    )
    write_freq_and_amp_to_hdf5(
        str(session2),
        np.array([[3.0, 2.5]]),
        "z_score_dms",
        index=["session2"],
        columns=["freq (events/min)", "amplitude"],
    )

    input_parameters = {"selectForTransientsComputation": "z_score", "output_root_folder": str(tmp_path)}
    average_transients_for_group(
        members=[GroupMember(run_folder=str(session1)), GroupMember(run_folder=str(session2))],
        group_folder=str(group_folder),
        inputParameters=input_parameters,
    )

    assert (group_folder / "freqAndAmp_z_score_dms.h5").exists()
    assert (group_folder / "freqAndAmp_z_score_dms.csv").exists()
    # Nothing is written to an "average" directory beside the members any more.
    assert not (tmp_path / "average").exists()

    df = read_freq_and_amp_from_hdf5(str(group_folder), "z_score_dms")
    np.testing.assert_allclose(df["freq (events/min)"].values, np.array([2.0, 3.0]))
    np.testing.assert_allclose(df["amplitude"].values, np.array([1.5, 2.5]))


def test_average_transients_for_group_dff_mode_reads_the_dff_results(tmp_path, group_folder):
    session1 = tmp_path / "session1" / "output_1"
    session2 = tmp_path / "session2" / "output_1"
    session1.mkdir(parents=True)
    session2.mkdir(parents=True)

    # A z-score trace is present but must be ignored in dff mode.
    for session, values in ((session1, [[2.0, 1.5]]), (session2, [[3.0, 2.5]])):
        (session / "z_score_dms.hdf5").touch()
        (session / "dff_dms.hdf5").touch()
        write_freq_and_amp_to_hdf5(
            str(session),
            np.array(values),
            "dff_dms",
            index=[session.name],
            columns=["freq (events/min)", "amplitude"],
        )

    average_transients_for_group(
        members=[GroupMember(run_folder=str(session1)), GroupMember(run_folder=str(session2))],
        group_folder=str(group_folder),
        inputParameters={"selectForTransientsComputation": "dff", "output_root_folder": str(tmp_path)},
    )

    assert not (group_folder / "freqAndAmp_z_score_dms.h5").exists()
    df = read_freq_and_amp_from_hdf5(str(group_folder), "dff_dms")
    np.testing.assert_allclose(df["freq (events/min)"].values, np.array([2.0, 3.0]))
    np.testing.assert_allclose(df["amplitude"].values, np.array([1.5, 2.5]))


def test_average_transients_for_group_both_modes_reads_z_score_and_dff(tmp_path, group_folder):
    session = tmp_path / "session1" / "output_1"
    session.mkdir(parents=True)
    (session / "z_score_dms.hdf5").touch()
    (session / "dff_dms.hdf5").touch()

    write_freq_and_amp_to_hdf5(
        str(session),
        np.array([[2.0, 1.5]]),
        "z_score_dms",
        index=["session1"],
        columns=["freq (events/min)", "amplitude"],
    )
    write_freq_and_amp_to_hdf5(
        str(session),
        np.array([[8.0, 6.5]]),
        "dff_dms",
        index=["session1"],
        columns=["freq (events/min)", "amplitude"],
    )

    average_transients_for_group(
        members=[GroupMember(run_folder=str(session))],
        group_folder=str(group_folder),
        inputParameters={"selectForTransientsComputation": "both", "output_root_folder": str(tmp_path)},
    )

    z_score_df = read_freq_and_amp_from_hdf5(str(group_folder), "z_score_dms")
    dff_df = read_freq_and_amp_from_hdf5(str(group_folder), "dff_dms")
    np.testing.assert_allclose(z_score_df["freq (events/min)"].values, np.array([2.0]))
    np.testing.assert_allclose(dff_df["freq (events/min)"].values, np.array([8.0]))


def test_average_transients_for_group_skips_a_member_with_no_freq_and_amp_results(tmp_path, group_folder):
    """A member whose transients were never computed is left out rather than failing the group."""
    session1 = tmp_path / "session1" / "output_1"
    session2 = tmp_path / "session2" / "output_1"
    session1.mkdir(parents=True)
    session2.mkdir(parents=True)

    (session1 / "z_score_dms.hdf5").touch()
    (session2 / "z_score_dms.hdf5").touch()

    # Only session1 has freqAndAmp results; session2's were never written.
    write_freq_and_amp_to_hdf5(
        str(session1),
        np.array([[2.0, 1.5]]),
        "z_score_dms",
        index=["session1"],
        columns=["freq (events/min)", "amplitude"],
    )

    average_transients_for_group(
        members=[GroupMember(run_folder=str(session1)), GroupMember(run_folder=str(session2))],
        group_folder=str(group_folder),
        inputParameters={"selectForTransientsComputation": "z_score", "output_root_folder": str(tmp_path)},
    )

    df = read_freq_and_amp_from_hdf5(str(group_folder), "z_score_dms")
    assert list(df.index) == ["session1/output_1"]
    np.testing.assert_allclose(df["freq (events/min)"].values, np.array([2.0]))
    np.testing.assert_allclose(df["amplitude"].values, np.array([1.5]))


def test_average_transients_for_group_handles_non_overlapping_stores_without_indexerror(tmp_path, group_folder):
    """Non-overlapping store_ids across sessions must not cause an IndexError.

    Regression test for issue #274.
    """
    session1 = tmp_path / "session1" / "output_1"
    session2 = tmp_path / "session2" / "output_1"
    session1.mkdir(parents=True)
    session2.mkdir(parents=True)

    (session1 / "z_score_regionA.hdf5").touch()
    (session2 / "z_score_regionB.hdf5").touch()

    write_freq_and_amp_to_hdf5(
        str(session1),
        np.array([[2.0, 1.5]]),
        "z_score_regionA",
        index=["session1"],
        columns=["freq (events/min)", "amplitude"],
    )
    write_freq_and_amp_to_hdf5(
        str(session2),
        np.array([[3.0, 2.5]]),
        "z_score_regionB",
        index=["session2"],
        columns=["freq (events/min)", "amplitude"],
    )

    # Must not raise IndexError
    average_transients_for_group(
        members=[GroupMember(run_folder=str(session1)), GroupMember(run_folder=str(session2))],
        group_folder=str(group_folder),
        inputParameters={"selectForTransientsComputation": "z_score", "output_root_folder": str(tmp_path)},
    )

    assert (group_folder / "freqAndAmp_z_score_regionA.h5").exists()
    assert (group_folder / "freqAndAmp_z_score_regionB.h5").exists()


def test_average_transients_for_group_pools_two_animals_of_one_run(tmp_path, group_folder):
    pair = tmp_path / "pair" / "output_1"
    pair.mkdir(parents=True)
    for site, values in [("dms_a", [[2.0, 1.5]]), ("dms_b", [[4.0, 3.5]])]:
        (pair / f"z_score_{site}.hdf5").touch()
        write_freq_and_amp_to_hdf5(
            str(pair), np.array(values), f"z_score_{site}", index=["pair"], columns=["freq (events/min)", "amplitude"]
        )

    average_transients_for_group(
        members=[
            GroupMember(run_folder=str(pair), recording_sites={"dms_a": "dms"}),
            GroupMember(run_folder=str(pair), recording_sites={"dms_b": "dms"}),
        ],
        group_folder=str(group_folder),
        inputParameters={"selectForTransientsComputation": "z_score", "output_root_folder": str(tmp_path)},
    )

    assert sorted(path.name for path in group_folder.iterdir()) == [
        "freqAndAmp_z_score_dms.csv",
        "freqAndAmp_z_score_dms.h5",
    ]
    df = read_freq_and_amp_from_hdf5(str(group_folder), "z_score_dms")
    assert list(df.index) == ["pair/output_1 (dms_a)", "pair/output_1 (dms_b)"]
    np.testing.assert_allclose(df["freq (events/min)"].values, np.array([2.0, 4.0]))
    np.testing.assert_allclose(df["amplitude"].values, np.array([1.5, 3.5]))
