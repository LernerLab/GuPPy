import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from guppy.analysis.standard_io import read_psth_significance_from_hdf5
from guppy.orchestration.group_comparison import (
    compare_groups,
    compare_two_groups,
    group_pairs,
    plan_group_comparison,
)
from guppy.utils.progress import StepProgress, _current_step

TIMESTAMPS = np.array([-1.0, 0.0, 1.0, 2.0])


def write_group(group_folder: Path, *, events: dict[str, dict[str, float]], timestamps=TIMESTAMPS) -> str:
    """Write a filled group directory: a storesList and one z-score PSTH per event on site dms.

    ``events`` maps each event to its units' values, each held constant over the window.
    """
    group_folder.mkdir()
    store_labels = ["control_dms", "signal_dms", *events]
    np.savetxt(
        group_folder / "storesList.csv",
        np.asarray([[f"S{index}" for index in range(len(store_labels))], store_labels]),
        delimiter=",",
        fmt="%s",
    )
    for event, units in events.items():
        columns = {unit: np.full(len(timestamps), value) for unit, value in units.items()}
        frame = pd.DataFrame({**columns, "timestamps": timestamps})
        frame["mean"] = frame[list(units)].mean(axis=1)
        frame["err"] = 0.0
        frame.to_hdf(group_folder / f"{event}_dms_z_score_dms.h5", key="df", mode="w")
    return str(group_folder)


@pytest.fixture
def comparison_parameters(base_input_parameters):
    base_input_parameters["computePsthSignificance"] = True
    base_input_parameters["selectForComputePsth"] = "z_score"
    base_input_parameters["psthBootstrapResamples"] = 1000
    base_input_parameters["psthSignificanceAlpha"] = 0.05
    base_input_parameters["filter_window"] = 0
    base_input_parameters["numberOfCores"] = 1
    return base_input_parameters


@pytest.fixture
def bound_step():
    """Bind a StepProgress for the duration of one test, as ``home.py`` does per step run."""
    step = StepProgress()
    token = _current_step.set(step)
    yield step
    _current_step.reset(token)


@pytest.fixture
def drug_and_saline(tmp_path):
    """Two groups holding the same three mice, the drug response 2.0, 2.5 and 1.5 above saline."""
    drug = write_group(tmp_path / "drug_group", events={"reward": {"mouse1": 3.0, "mouse2": 12.5, "mouse3": 22.5}})
    saline = write_group(tmp_path / "saline_group", events={"reward": {"mouse1": 1.0, "mouse2": 10.0, "mouse3": 21.0}})
    return drug, saline


class TestGroupPairs:
    def test_pairs_every_group_once_in_selection_order(self):
        assert group_pairs(["a_group", "b_group", "c_group"]) == [
            ("a_group", "b_group"),
            ("a_group", "c_group"),
            ("b_group", "c_group"),
        ]

    def test_pairs_only_groups_of_the_same_column(self):
        group_folders = [
            "groups/treatment/drug_group",
            "groups/treatment/saline_group",
            "groups/subject/m1_group",
            "groups/subject/m2_group",
        ]

        assert group_pairs(group_folders) == [
            ("groups/treatment/drug_group", "groups/treatment/saline_group"),
            ("groups/subject/m1_group", "groups/subject/m2_group"),
        ]


class TestPlanGroupComparison:
    def test_plans_only_the_events_both_groups_hold(self, tmp_path, comparison_parameters):
        group_a = write_group(tmp_path / "a_group", events={"reward": {"m1": 1.0}, "lever": {"m1": 1.0}})
        group_b = write_group(tmp_path / "b_group", events={"reward": {"m2": 1.0}, "tone": {"m2": 1.0}})

        planned = plan_group_comparison(
            group_folder_a=group_a, group_folder_b=group_b, inputParameters=comparison_parameters
        )

        assert planned == [("reward", "dms", "z_score_dms")]


class TestCompareTwoGroups:
    def test_writes_the_manifest_and_a_paired_result(self, drug_and_saline, comparison_parameters, bound_step):
        drug, saline = drug_and_saline

        comparison_folder = compare_two_groups(
            group_folder_a=drug, group_folder_b=saline, inputParameters=comparison_parameters
        )

        assert Path(comparison_folder) == Path(drug).parent / "drug_vs_saline_comparison"
        with (Path(comparison_folder) / "group_comparison.json").open() as manifest_file:
            assert json.load(manifest_file) == {"group_a": drug, "group_b": saline}
        result = read_psth_significance_from_hdf5(filepath=comparison_folder, name="reward_dms_z_score_dms")
        np.testing.assert_allclose(result["mean_a"], np.full(4, 38.0 / 3))
        np.testing.assert_allclose(result["mean_b"], np.full(4, 32.0 / 3))
        np.testing.assert_allclose(result["estimate"], np.full(4, 2.0))
        np.testing.assert_array_equal(result["paired"], np.ones(4))
        np.testing.assert_array_equal(result["n"], np.full(4, 3))
        assert (Path(comparison_folder) / "significance_reward_dms_z_score_dms.csv").exists()
        assert bound_step.warnings == []

    def test_rerunning_clears_results_the_groups_no_longer_share(self, tmp_path, comparison_parameters):
        group_a = write_group(tmp_path / "a_group", events={"reward": {"m1": 1.0}})
        group_b = write_group(tmp_path / "b_group", events={"reward": {"m2": 1.0}})
        stale = tmp_path / "a_vs_b_comparison"
        stale.mkdir()
        (stale / "significance_lever_dms_z_score_dms.h5").write_text("stale")

        compare_two_groups(group_folder_a=group_a, group_folder_b=group_b, inputParameters=comparison_parameters)

        assert sorted(path.name for path in stale.iterdir()) == [
            "group_comparison.json",
            "significance_reward_dms_z_score_dms.csv",
            "significance_reward_dms_z_score_dms.h5",
        ]

    def test_warns_about_units_left_out_of_a_paired_comparison(self, tmp_path, comparison_parameters, bound_step):
        group_a = write_group(tmp_path / "a_group", events={"reward": {"m1": 1.0, "m2": 2.0, "m3": 3.0, "m4": 4.0}})
        group_b = write_group(tmp_path / "b_group", events={"reward": {"m1": 0.0, "m2": 0.0, "m3": 1.0, "m5": 9.0}})

        compare_two_groups(group_folder_a=group_a, group_folder_b=group_b, inputParameters=comparison_parameters)

        assert bound_step.warnings == [
            "a_vs_b_comparison compares the same units in both groups, so it is paired. These units are in only one "
            "of the two groups and were left out of the comparison: m4, m5."
        ]

    def test_too_few_units_still_writes_the_groups_untested(self, tmp_path, comparison_parameters, bound_step):
        group_a = write_group(tmp_path / "a_group", events={"reward": {"m1": 1.0, "m2": 2.0}})
        group_b = write_group(tmp_path / "b_group", events={"reward": {"m3": 0.0, "m4": 0.0, "m5": 0.0}})

        comparison_folder = compare_two_groups(
            group_folder_a=group_a, group_folder_b=group_b, inputParameters=comparison_parameters
        )

        result = read_psth_significance_from_hdf5(filepath=comparison_folder, name="reward_dms_z_score_dms")
        np.testing.assert_allclose(result["mean_a"], np.full(4, 1.5))
        assert result["ci_lower"].isna().all()
        assert bound_step.warnings == [
            "a_vs_b_comparison has no significance test for 1 of 1 PSTH(s): the bootstrap needs at least 3 units in "
            "each group to resample. The two groups are still drawn together. Untested: reward_dms_z_score_dms "
            "(found 2)."
        ]

    def test_without_significance_no_interval_is_computed(self, drug_and_saline, comparison_parameters, bound_step):
        comparison_parameters["computePsthSignificance"] = False
        drug, saline = drug_and_saline

        comparison_folder = compare_two_groups(
            group_folder_a=drug, group_folder_b=saline, inputParameters=comparison_parameters
        )

        result = read_psth_significance_from_hdf5(filepath=comparison_folder, name="reward_dms_z_score_dms")
        np.testing.assert_allclose(result["estimate"], np.full(4, 2.0))
        assert result["ci_lower"].isna().all()
        assert bound_step.warnings == []

    def test_different_time_axes_are_refused(self, tmp_path, comparison_parameters):
        group_a = write_group(tmp_path / "a_group", events={"reward": {"m1": 1.0}})
        group_b = write_group(
            tmp_path / "b_group", events={"reward": {"m2": 1.0}}, timestamps=np.array([-2.0, 0.0, 2.0, 4.0])
        )

        with pytest.raises(ValueError, match="Groups 'a' and 'b' have different PSTH time axes for reward at dms"):
            compare_two_groups(group_folder_a=group_a, group_folder_b=group_b, inputParameters=comparison_parameters)


class TestCompareGroups:
    def test_writes_one_comparison_per_pair(self, tmp_path, comparison_parameters, bound_step):
        groups = [write_group(tmp_path / f"{name}_group", events={"reward": {name: 1.0}}) for name in ("a", "b", "c")]

        compare_groups(group_folders=groups, inputParameters=comparison_parameters)

        assert sorted(path.name for path in tmp_path.glob("*_comparison")) == [
            "a_vs_b_comparison",
            "a_vs_c_comparison",
            "b_vs_c_comparison",
        ]
