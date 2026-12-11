import numpy as np
import pandas as pd
import pytest

from guppy.analysis.psth_comparison import (
    compare_sides,
    compare_to_baseline,
    side_units,
)


@pytest.fixture
def trials_by_run():
    """Three runs over two timepoints: two of subject s1 and one of subject s2."""
    return {
        "run_a": pd.DataFrame({"10.0": [1.0, 2.0], "20.0": [3.0, 4.0]}),
        "run_b": pd.DataFrame({"10.0": [5.0, 6.0]}),
        "run_c": pd.DataFrame({"10.0": [10.0, 10.0], "30.0": [20.0, 30.0]}),
    }


@pytest.fixture
def session_by_run():
    return {"run_a": "s1/day1", "run_b": "s1/day2", "run_c": "s2/day1"}


@pytest.fixture
def bootstrap_arguments():
    return {
        "minimum_consecutive_samples": 0,
        "significance_level": 0.05,
        "num_resamples": 200,
        "rng": np.random.default_rng(0),
    }


class TestSideUnits:
    def test_trial_units_name_each_trial_by_session_event_and_time(self, trials_by_run, session_by_run):
        units = side_units(trials_by_run=trials_by_run, session_by_run=session_by_run, unit_by_run=None, event="cue")

        assert list(units.columns) == [
            "s1/day1 cue 10.0",
            "s1/day1 cue 20.0",
            "s1/day2 cue 10.0",
            "s2/day1 cue 10.0",
            "s2/day1 cue 30.0",
        ]
        np.testing.assert_array_equal(units.to_numpy(), [[1.0, 3.0, 5.0, 10.0, 20.0], [2.0, 4.0, 6.0, 10.0, 30.0]])

    def test_session_units_average_each_runs_trials(self, trials_by_run, session_by_run):
        units = side_units(
            trials_by_run=trials_by_run, session_by_run=session_by_run, unit_by_run=session_by_run, event="cue"
        )

        assert list(units.columns) == ["s1/day1", "s1/day2", "s2/day1"]
        np.testing.assert_array_equal(units.to_numpy(), [[2.0, 5.0, 15.0], [3.0, 6.0, 20.0]])

    def test_column_units_average_runs_then_runs_into_the_unit(self, trials_by_run, session_by_run):
        subject_by_run = {"run_a": "s1", "run_b": "s1", "run_c": "s2"}

        units = side_units(
            trials_by_run=trials_by_run, session_by_run=session_by_run, unit_by_run=subject_by_run, event="cue"
        )

        # s1 averages its runs' means (2, 5) and (3, 6), so run_a's two trials count no more than run_b's one.
        assert list(units.columns) == ["s1", "s2"]
        np.testing.assert_array_equal(units.to_numpy(), [[3.5, 15.0], [4.5, 20.0]])


class TestCompareToBaseline:
    def test_reports_the_mean_and_its_standard_error_across_units(self, bootstrap_arguments):
        units = pd.DataFrame({"a": [1.0, 0.0], "b": [3.0, 0.0], "c": [5.0, 0.0]})

        result = compare_to_baseline(units=units, timestamps=np.array([0.0, 1.0]), **bootstrap_arguments)

        np.testing.assert_allclose(result["estimate"], [3.0, 0.0])
        # Population standard deviation sqrt(8/3) over sqrt(3) units.
        np.testing.assert_allclose(result["err"], [np.sqrt(8 / 3) / np.sqrt(3), 0.0])
        assert result["n"].iloc[0] == 3

    def test_marks_a_response_far_from_zero_significant(self, bootstrap_arguments):
        units = pd.DataFrame(
            {
                unit: [10.0 + offset, offset]
                for unit, offset in zip("abcdef", [0.1, -0.1, 0.2, -0.2, 0.3, -0.3], strict=False)
            }
        )

        result = compare_to_baseline(units=units, timestamps=np.array([0.0, 1.0]), **bootstrap_arguments)

        np.testing.assert_array_equal(result["significant"], [1, 0])


class TestCompareSides:
    def test_sides_sharing_units_are_compared_paired(self, bootstrap_arguments):
        units_a = pd.DataFrame({"s1": [3.0], "s2": [5.0], "s3": [7.0]})
        units_b = pd.DataFrame({"s1": [1.0], "s2": [4.0], "s3": [4.0]})

        result = compare_sides(units_a=units_a, units_b=units_b, timestamps=np.array([0.0]), **bootstrap_arguments)

        assert result["paired"].iloc[0] == 1
        np.testing.assert_allclose(result["estimate"], [2.0])

    def test_sides_sharing_no_unit_are_compared_unpaired(self, bootstrap_arguments):
        units_a = pd.DataFrame({"s1": [3.0], "s2": [5.0], "s3": [7.0]})
        units_b = pd.DataFrame({"s4": [1.0], "s5": [4.0], "s6": [4.0], "s7": [3.0]})

        result = compare_sides(units_a=units_a, units_b=units_b, timestamps=np.array([0.0]), **bootstrap_arguments)

        assert result["paired"].iloc[0] == 0
        assert (result["n"].iloc[0], result["n_b"].iloc[0]) == (3, 4)
        np.testing.assert_allclose(result["estimate"], [2.0])
