import numpy as np
import pandas as pd
import pytest

from guppy.analysis.group_comparison import (
    compare_group_psths,
    comparison_design,
    unpaired_units,
)
from guppy.analysis.psth_significance import BOOTSTRAP_SEED

NUM_TIMEPOINTS = 4
TIMESTAMPS = np.array([-1.0, 0.0, 1.0, 2.0])


def constant_units(values: dict[str, float]) -> pd.DataFrame:
    """One column per unit, each holding its value at every timepoint."""
    return pd.DataFrame({unit: np.full(NUM_TIMEPOINTS, value) for unit, value in values.items()})


@pytest.fixture
def comparison_options():
    return dict(
        timestamps=TIMESTAMPS,
        minimum_consecutive_samples=0,
        significance_level=0.05,
        num_resamples=1000,
        rng=np.random.default_rng(BOOTSTRAP_SEED),
    )


class TestComparisonDesign:
    def test_groups_sharing_a_unit_are_paired(self):
        assert comparison_design(units_a=["mouse1", "mouse2"], units_b=["mouse2", "mouse3"]) == "paired"

    def test_groups_with_no_unit_in_common_are_unpaired(self):
        assert comparison_design(units_a=["mouse1", "mouse2"], units_b=["mouse3", "mouse4"]) == "unpaired"


class TestUnpairedUnits:
    def test_names_the_units_only_one_group_holds(self):
        units = unpaired_units(units_a=["mouse1", "mouse2", "mouse3"], units_b=["mouse4", "mouse2", "mouse3"])

        assert units == ["mouse1", "mouse4"]

    def test_is_empty_for_an_unpaired_comparison(self):
        assert unpaired_units(units_a=["mouse1"], units_b=["mouse2"]) == []


class TestCompareGroupPsths:
    # Five animals whose baselines differ by far more than the effect: each one's response is
    # about 1 higher in condition a than in condition b.
    BASELINES = {"mouse1": 0.0, "mouse2": 10.0, "mouse3": 20.0, "mouse4": 30.0, "mouse5": 40.0}
    EFFECTS = {"mouse1": 1.0, "mouse2": 1.1, "mouse3": 0.9, "mouse4": 1.0, "mouse5": 1.2}

    def test_unpaired_without_an_interval_reports_each_group_mean_and_error(self, comparison_options):
        psth_a = constant_units({"mouse1": 1.0, "mouse2": 2.0, "mouse3": 3.0})
        psth_b = constant_units({"mouse4": 0.0, "mouse5": 0.0})

        result = compare_group_psths(psth_a=psth_a, psth_b=psth_b, compute_interval=False, **comparison_options)

        # std([1, 2, 3]) = sqrt(2/3) = 0.8165, over sqrt(3) units = 0.4714.
        np.testing.assert_allclose(result["mean_a"], np.full(NUM_TIMEPOINTS, 2.0))
        np.testing.assert_allclose(result["err_a"], np.full(NUM_TIMEPOINTS, 0.471405), atol=1e-6)
        np.testing.assert_allclose(result["mean_b"], np.zeros(NUM_TIMEPOINTS))
        np.testing.assert_allclose(result["err_b"], np.zeros(NUM_TIMEPOINTS))
        np.testing.assert_allclose(result["estimate"], np.full(NUM_TIMEPOINTS, 2.0))
        assert result["ci_lower"].isna().all() and result["ci_upper"].isna().all()
        np.testing.assert_array_equal(result["significant"], np.zeros(NUM_TIMEPOINTS))
        np.testing.assert_array_equal(result["n"], np.full(NUM_TIMEPOINTS, 3))
        np.testing.assert_array_equal(result["n_b"], np.full(NUM_TIMEPOINTS, 2))
        np.testing.assert_array_equal(result["paired"], np.zeros(NUM_TIMEPOINTS))

    def test_paired_groups_detect_a_consistent_within_animal_effect(self, comparison_options):
        psth_a = constant_units({unit: self.BASELINES[unit] + self.EFFECTS[unit] for unit in self.BASELINES})
        psth_b = constant_units(self.BASELINES)

        result = compare_group_psths(psth_a=psth_a, psth_b=psth_b, compute_interval=True, **comparison_options)

        # Mean of the differences [1.0, 1.1, 0.9, 1.0, 1.2] is 1.04. A bootstrap mean cannot
        # leave the range of the differences, so the interval sits inside [0.9, 1.2].
        np.testing.assert_allclose(result["estimate"], np.full(NUM_TIMEPOINTS, 1.04))
        assert (result["ci_lower"] >= 0.9).all() and (result["ci_upper"] <= 1.2).all()
        np.testing.assert_array_equal(result["significant"], np.ones(NUM_TIMEPOINTS))
        np.testing.assert_array_equal(result["paired"], np.ones(NUM_TIMEPOINTS))
        np.testing.assert_array_equal(result["n"], np.full(NUM_TIMEPOINTS, 5))

    def test_the_same_values_in_different_animals_show_no_effect(self, comparison_options):
        # Identical numbers to the paired test, but condition b's animals are other animals, so
        # the between-animal spread swamps the difference of 1.04.
        psth_a = constant_units({unit: self.BASELINES[unit] + self.EFFECTS[unit] for unit in self.BASELINES})
        psth_b = constant_units({f"other_{unit}": value for unit, value in self.BASELINES.items()})

        result = compare_group_psths(psth_a=psth_a, psth_b=psth_b, compute_interval=True, **comparison_options)

        np.testing.assert_allclose(result["estimate"], np.full(NUM_TIMEPOINTS, 1.04))
        assert (result["ci_lower"] < 0).all() and (result["ci_upper"] > 0).all()
        np.testing.assert_array_equal(result["significant"], np.zeros(NUM_TIMEPOINTS))
        np.testing.assert_array_equal(result["paired"], np.zeros(NUM_TIMEPOINTS))

    def test_a_paired_comparison_uses_only_the_shared_units(self, comparison_options):
        psth_a = constant_units({"mouse1": 100.0, "mouse2": 2.0, "mouse3": 4.0})
        psth_b = constant_units({"mouse2": 1.0, "mouse3": 1.0, "mouse4": -100.0})

        result = compare_group_psths(psth_a=psth_a, psth_b=psth_b, compute_interval=False, **comparison_options)

        # Only mouse2 and mouse3: a = [2, 4], b = [1, 1], differences [1, 3].
        np.testing.assert_allclose(result["mean_a"], np.full(NUM_TIMEPOINTS, 3.0))
        np.testing.assert_allclose(result["mean_b"], np.full(NUM_TIMEPOINTS, 1.0))
        np.testing.assert_allclose(result["estimate"], np.full(NUM_TIMEPOINTS, 2.0))
        np.testing.assert_array_equal(result["n"], np.full(NUM_TIMEPOINTS, 2))
        np.testing.assert_array_equal(result["n_b"], np.full(NUM_TIMEPOINTS, 2))

    def test_a_paired_difference_skips_a_unit_where_either_side_is_missing(self, comparison_options):
        psth_a = pd.DataFrame({"mouse1": [1.0, 1.0, 1.0, 1.0], "mouse2": [np.nan, 5.0, 5.0, 5.0]})
        psth_b = pd.DataFrame({"mouse1": [0.0, 0.0, 0.0, 0.0], "mouse2": [3.0, 3.0, 3.0, 3.0]})

        result = compare_group_psths(psth_a=psth_a, psth_b=psth_b, compute_interval=False, **comparison_options)

        # At the first timepoint only mouse1 has both sides (difference 1); afterwards the
        # differences are [1, 2].
        np.testing.assert_allclose(result["estimate"], np.array([1.0, 1.5, 1.5, 1.5]))
