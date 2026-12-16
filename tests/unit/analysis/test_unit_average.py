import numpy as np
import pandas as pd

from guppy.analysis.unit_average import average_by_unit


class TestAverageByUnit:
    def test_one_member_per_unit_keeps_its_values(self):
        member_values = pd.DataFrame({"run_a": [1.0, 2.0], "run_b": [3.0, 4.0]})

        units = average_by_unit(member_values=member_values, member_units={"run_a": "session_a", "run_b": "session_b"})

        assert list(units.columns) == ["session_a", "session_b"]
        np.testing.assert_array_equal(units.to_numpy(), [[1.0, 3.0], [2.0, 4.0]])

    def test_averages_runs_within_each_subject(self):
        member_values = pd.DataFrame({"run_a1": [1.0, 2.0], "run_a2": [3.0, 6.0], "run_b1": [10.0, 20.0]})
        member_units = {"run_a1": "m1", "run_a2": "m1", "run_b1": "m2"}

        units = average_by_unit(member_values=member_values, member_units=member_units)

        assert list(units.columns) == ["m1", "m2"]
        np.testing.assert_array_equal(units["m1"].to_numpy(), [2.0, 4.0])
        np.testing.assert_array_equal(units["m2"].to_numpy(), [10.0, 20.0])

    def test_nan_runs_are_left_out_of_their_unit(self):
        member_values = pd.DataFrame({"s1": [1.0, np.nan], "s2": [np.nan, np.nan], "s3": [4.0, 6.0]})
        member_units = {"s1": "m1", "s2": "m1", "s3": "m2"}

        units = average_by_unit(member_values=member_values, member_units=member_units)

        np.testing.assert_array_equal(units["m1"].to_numpy(), [1.0, np.nan])
        np.testing.assert_array_equal(units["m2"].to_numpy(), [4.0, 6.0])

    def test_units_keep_their_first_appearance_order(self):
        member_values = pd.DataFrame({"s1": [1.0], "s2": [2.0], "s3": [3.0]})
        member_units = {"s1": "zeta", "s2": "alpha", "s3": "zeta"}

        units = average_by_unit(member_values=member_values, member_units=member_units)

        assert list(units.columns) == ["zeta", "alpha"]
        np.testing.assert_array_equal(units.to_numpy(), [[2.0, 2.0]])

    def test_keeps_the_row_index(self):
        member_values = pd.DataFrame(
            {"s1": [1.0, 2.0], "s2": [3.0, 4.0]}, index=pd.Index(["baseline", "drug"], name="epoch")
        )

        units = average_by_unit(member_values=member_values, member_units={"s1": "m1", "s2": "m1"})

        assert list(units.index) == ["baseline", "drug"]
        np.testing.assert_array_equal(units["m1"].to_numpy(), [2.0, 3.0])
