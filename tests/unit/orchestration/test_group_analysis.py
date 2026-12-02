import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from guppy.analysis.standard_io import (
    write_covariate_correlations_to_hdf5,
    write_tonic_to_hdf5,
)
from guppy.orchestration.group_analysis import (
    _clear_group_results,
    _filter_stores_list_to_averaged_events,
    _group_event_labels,
    _member_sites_with_results,
    _merge_group_stores_list,
    _validate_covariate_correlations_consistent_for_group,
    _validate_group_member_recording_sites,
    _validate_tonic_epochs_consistent_for_group,
)
from guppy.utils.utils import GROUP_MEMBERS_FILENAME, GroupMember


@pytest.fixture
def write_stores_list():
    """Return a helper writing a minimal storesList.csv into a run folder."""

    def _write(run_folder, store_ids):
        run_folder.mkdir(parents=True, exist_ok=True)
        raw_labels = [f"raw{i}" for i in range(len(store_ids))]
        (run_folder / "storesList.csv").write_text(",".join(raw_labels) + "\n" + ",".join(store_ids) + "\n")
        return str(run_folder)

    return _write


class TestValidateGroupMemberRecordingSites:
    def test_allows_same_recording_site_with_different_events(self, tmp_path, write_stores_list):
        # Issue #368: runs from the same fiber recording site (DMS) but under different
        # behavioral conditions must be allowed to average together.
        member_1 = write_stores_list(
            tmp_path / "session1" / "session1_output_1", ["control_DMS", "signal_DMS", "novelobject"]
        )
        member_2 = write_stores_list(
            tmp_path / "session2" / "session2_output_1", ["control_DMS", "signal_DMS", "novelfemale1"]
        )

        _validate_group_member_recording_sites(
            members=[GroupMember(run_folder=member_1), GroupMember(run_folder=member_2)]
        )

    def test_allows_one_animal_with_an_extra_site(self, tmp_path, write_stores_list):
        member_1 = write_stores_list(
            tmp_path / "session1" / "session1_output_1", ["control_DMS", "signal_DMS", "control_NAc", "signal_NAc"]
        )
        member_2 = write_stores_list(tmp_path / "session2" / "session2_output_1", ["control_DMS", "signal_DMS"])

        _validate_group_member_recording_sites(
            members=[GroupMember(run_folder=member_1), GroupMember(run_folder=member_2)]
        )

    def test_allows_two_animals_from_one_run(self, tmp_path, write_stores_list):
        shared = write_stores_list(
            tmp_path / "pair" / "pair_output_1", ["control_DMS_A", "signal_DMS_A", "control_DMS_B", "signal_DMS_B"]
        )

        _validate_group_member_recording_sites(
            members=[
                GroupMember(run_folder=shared, recording_sites={"DMS_A": "DMS"}),
                GroupMember(run_folder=shared, recording_sites={"DMS_B": "DMS"}),
            ]
        )

    def test_raises_when_a_member_names_a_site_its_run_lacks(self, tmp_path, write_stores_list):
        shared = write_stores_list(tmp_path / "pair" / "pair_output_1", ["control_DMS_A", "signal_DMS_A"])

        with pytest.raises(ValueError, match=r"covers recording sites \['DMS_C'\] of pair"):
            _validate_group_member_recording_sites(
                members=[GroupMember(run_folder=shared, recording_sites={"DMS_C": "DMS"})]
            )

    def test_raises_when_two_members_cover_one_site(self, tmp_path, write_stores_list):
        shared = write_stores_list(
            tmp_path / "pair" / "pair_output_1", ["control_DMS_A", "signal_DMS_A", "control_DMS_B", "signal_DMS_B"]
        )

        with pytest.raises(ValueError, match="Recording site 'DMS_A' of pair belongs to two members"):
            _validate_group_member_recording_sites(
                members=[
                    GroupMember(run_folder=shared, recording_sites={"DMS_A": "DMS"}),
                    GroupMember(run_folder=shared),
                ]
            )

    def test_raises_when_one_member_gives_two_sites_one_name(self, tmp_path, write_stores_list):
        shared = write_stores_list(
            tmp_path / "pair" / "pair_output_1", ["control_DMS_A", "signal_DMS_A", "control_DMS_B", "signal_DMS_B"]
        )

        with pytest.raises(ValueError, match="gives two of its recording sites the same name"):
            _validate_group_member_recording_sites(
                members=[GroupMember(run_folder=shared, recording_sites={"DMS_A": "DMS", "DMS_B": "DMS"})]
            )

    def test_raises_when_a_member_covers_no_site(self, tmp_path, write_stores_list):
        member = write_stores_list(tmp_path / "session1" / "session1_output_1", ["port_entries"])

        with pytest.raises(ValueError, match="from session1 covers no recording site"):
            _validate_group_member_recording_sites(members=[GroupMember(run_folder=member)])


class TestMergeGroupStoresList:
    def test_unions_and_deduplicates_member_stores(self, tmp_path, write_stores_list):
        member_1 = write_stores_list(tmp_path / "s1" / "s1_output_1", ["control_dms", "signal_dms", "rewarded"])
        member_2 = write_stores_list(tmp_path / "s2" / "s2_output_1", ["control_dms", "signal_dms", "unrewarded"])

        store_array = _merge_group_stores_list(
            members=[GroupMember(run_folder=member_1), GroupMember(run_folder=member_2)]
        )

        assert sorted(store_array[1, :].tolist()) == [
            "control_dms",
            "rewarded",
            "signal_dms",
            "unrewarded",
        ]

    def test_renames_and_restricts_a_split_members_sites(self, tmp_path, write_stores_list):
        shared = write_stores_list(
            tmp_path / "pair" / "pair_output_1",
            ["control_DMS_A", "signal_DMS_A", "control_DMS_B", "signal_DMS_B", "rewarded"],
        )

        store_array = _merge_group_stores_list(
            members=[GroupMember(run_folder=shared, recording_sites={"DMS_A": "DMS"})]
        )

        np.testing.assert_array_equal(
            store_array, np.array([["raw0", "raw1", "raw4"], ["control_DMS", "signal_DMS", "rewarded"]])
        )


class TestGroupEventLabels:
    def test_drops_continuous_streams(self):
        store_array = np.array(
            [["raw0", "raw1", "raw2"], ["control_dms", "signal_dms", "rewarded"]],
        )
        parameters = {"useTransientsAsEvents": False, "selectForTransientsComputation": "z_score"}

        assert _group_event_labels(store_array=store_array, inputParameters=parameters) == ["rewarded"]


class TestClearGroupResults:
    def test_removes_results_but_keeps_the_definition(self, tmp_path):
        group_folder = tmp_path / "saline_group"
        group_folder.mkdir()
        (group_folder / GROUP_MEMBERS_FILENAME).write_text('{"member_run_folders": []}')
        (group_folder / "dropped_member_leftover.h5").touch()
        (group_folder / "storesList.csv").touch()
        nested = group_folder / "cross_correlation_output"
        nested.mkdir()
        (nested / "corr_event_z_score_a_b.h5").touch()

        _clear_group_results(group_folder=str(group_folder))

        assert [entry.name for entry in group_folder.iterdir()] == [GROUP_MEMBERS_FILENAME]

    def test_is_a_no_op_for_a_definition_only_group(self, tmp_path):
        group_folder = tmp_path / "saline_group"
        group_folder.mkdir()
        (group_folder / GROUP_MEMBERS_FILENAME).write_text('{"member_run_folders": []}')

        _clear_group_results(group_folder=str(group_folder))

        assert [entry.name for entry in group_folder.iterdir()] == [GROUP_MEMBERS_FILENAME]


class TestFilterStoresListToAveragedEvents:
    def test_keeps_continuous_streams_and_averaged_events_only(self):
        store_array = np.array(
            [
                ["raw0", "raw1", "raw2", "raw3"],
                ["control_dms", "signal_dms", "rewarded", "unrewarded"],
            ]
        )

        result = _filter_stores_list_to_averaged_events(store_array=store_array, averaged_events=["rewarded"])

        np.testing.assert_array_equal(
            result, np.array([["raw0", "raw1", "raw2"], ["control_dms", "signal_dms", "rewarded"]])
        )

    def test_drops_every_event_when_none_were_averaged(self):
        store_array = np.array([["raw0", "raw1"], ["signal_dms", "rewarded"]])

        result = _filter_stores_list_to_averaged_events(store_array=store_array, averaged_events=[])

        np.testing.assert_array_equal(result, np.array([["raw0"], ["signal_dms"]]))


@pytest.fixture
def member_run_folders(tmp_path, write_stores_list):
    """Two member run folders, each recording DMS and NAc."""
    return [
        write_stores_list(
            tmp_path / session / f"{session}_output_1", ["control_DMS", "signal_DMS", "control_NAc", "signal_NAc"]
        )
        for session in ["session1", "session2"]
    ]


@pytest.fixture
def members(member_run_folders):
    return [GroupMember(run_folder=run_folder) for run_folder in member_run_folders]


def write_tonic(run_folder, site, epochs):
    tonic = pd.DataFrame(
        {"mean_zscore": np.zeros(len(epochs)), "mean_dff": np.zeros(len(epochs))},
        index=pd.Index(epochs, name="epoch"),
    )
    write_tonic_to_hdf5(run_folder, tonic, site)


def write_covariate_correlations(run_folder, site, covariates, bin_width):
    correlations = pd.DataFrame(
        {
            "metric": ["mean_zscore"] * len(covariates),
            "covariate": covariates,
            "pearson_r": np.zeros(len(covariates)),
            "spearman_rho": np.zeros(len(covariates)),
            "n_bins": np.full(len(covariates), 10),
        }
    )
    write_covariate_correlations_to_hdf5(filepath=run_folder, correlations=correlations, recording_site=site)
    (Path(run_folder) / "GuPPyParamtersUsed.json").write_text(json.dumps({"binnedMetricsWidth": bin_width}))


class TestMemberSitesWithResults:
    def test_no_member_holds_the_result(self, members):
        assert _member_sites_with_results(members=members, prefix="tonic_") == {}

    def test_every_member_holds_the_result(self, members):
        for member in members:
            write_tonic(member.run_folder, "DMS", ["baseline"])
            write_tonic(member.run_folder, "NAc", ["baseline"])

        sites = _member_sites_with_results(members=members, prefix="tonic_")

        assert sites == {
            "DMS": [(members[0], "DMS"), (members[1], "DMS")],
            "NAc": [(members[0], "NAc"), (members[1], "NAc")],
        }

    def test_raises_when_only_some_members_hold_the_result(self, members):
        write_tonic(members[0].run_folder, "DMS", ["baseline"])

        with pytest.raises(
            ValueError, match=r"tonic_DMS.h5 in some member runs recording 'DMS' but not in:\n  - session2"
        ):
            _member_sites_with_results(members=members, prefix="tonic_")

    def test_a_site_only_some_members_record_is_summarized_over_them(self, tmp_path, write_stores_list):
        with_extra_site = write_stores_list(
            tmp_path / "session1" / "session1_output_1", ["control_DMS", "signal_DMS", "control_NAc", "signal_NAc"]
        )
        without = write_stores_list(tmp_path / "session2" / "session2_output_1", ["control_DMS", "signal_DMS"])
        members = [GroupMember(run_folder=with_extra_site), GroupMember(run_folder=without)]
        write_tonic(with_extra_site, "DMS", ["baseline"])
        write_tonic(with_extra_site, "NAc", ["baseline"])
        write_tonic(without, "DMS", ["baseline"])

        sites = _member_sites_with_results(members=members, prefix="tonic_")

        assert sites == {"DMS": [(members[0], "DMS"), (members[1], "DMS")], "NAc": [(members[0], "NAc")]}

    def test_maps_a_split_members_sites(self, tmp_path, write_stores_list):
        shared = write_stores_list(
            tmp_path / "pair" / "pair_output_1", ["control_DMS_A", "signal_DMS_A", "control_DMS_B", "signal_DMS_B"]
        )
        members = [
            GroupMember(run_folder=shared, recording_sites={"DMS_A": "DMS"}),
            GroupMember(run_folder=shared, recording_sites={"DMS_B": "DMS"}),
        ]
        write_tonic(shared, "DMS_A", ["baseline"])
        write_tonic(shared, "DMS_B", ["baseline"])

        sites = _member_sites_with_results(members=members, prefix="tonic_")

        assert sites == {"DMS": [(members[0], "DMS_A"), (members[1], "DMS_B")]}

    def test_tonic_epoch_definitions_are_not_results(self, members):
        (Path(members[0].run_folder) / "tonic_epochs_DMS.csv").write_text("label,start,end\n")

        assert _member_sites_with_results(members=members, prefix="tonic_") == {}


class TestValidateTonicEpochsConsistentForGroup:
    def test_passes_for_reordered_epochs(self, members):
        write_tonic(members[0].run_folder, "DMS", ["baseline", "drug"])
        write_tonic(members[1].run_folder, "DMS", ["drug", "baseline"])

        _validate_tonic_epochs_consistent_for_group(tonic_sites={"DMS": [(members[0], "DMS"), (members[1], "DMS")]})

    def test_raises_for_mismatched_epochs(self, members):
        write_tonic(members[0].run_folder, "DMS", ["baseline", "drug"])
        write_tonic(members[1].run_folder, "DMS", ["baseline", "saline"])

        with pytest.raises(ValueError, match="disagree for recording site 'DMS'"):
            _validate_tonic_epochs_consistent_for_group(tonic_sites={"DMS": [(members[0], "DMS"), (members[1], "DMS")]})


class TestValidateCovariateCorrelationsConsistentForGroup:
    def test_passes_for_matching_members(self, members):
        for member in members:
            write_covariate_correlations(member.run_folder, "DMS", ["akinesia", "grooming"], 50)

        _validate_covariate_correlations_consistent_for_group(
            covariate_sites={"DMS": [(members[0], "DMS"), (members[1], "DMS")]}
        )

    def test_raises_for_mismatched_bin_width(self, members):
        write_covariate_correlations(members[0].run_folder, "DMS", ["akinesia"], 50)
        write_covariate_correlations(members[1].run_folder, "DMS", ["akinesia"], 60)

        with pytest.raises(ValueError, match="binnedMetricsWidth, but the members differ"):
            _validate_covariate_correlations_consistent_for_group(
                covariate_sites={"DMS": [(members[0], "DMS"), (members[1], "DMS")]}
            )

    def test_raises_for_mismatched_covariates(self, members):
        write_covariate_correlations(members[0].run_folder, "DMS", ["akinesia", "grooming"], 50)
        write_covariate_correlations(members[1].run_folder, "DMS", ["akinesia"], 50)

        with pytest.raises(ValueError, match="covariates akinesia, grooming"):
            _validate_covariate_correlations_consistent_for_group(
                covariate_sites={"DMS": [(members[0], "DMS"), (members[1], "DMS")]}
            )
