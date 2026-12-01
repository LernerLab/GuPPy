import numpy as np
import pandas as pd

from guppy.analysis.nested_average import average_within_units


class TestAverageWithinUnits:
    def test_empty_keys_keep_one_column_per_member(self):
        member_values = pd.DataFrame({"run_a": [1.0, 2.0], "run_b": [3.0, 4.0]})

        units = average_within_units(member_values=member_values, member_keys={"run_a": (), "run_b": ()})

        assert list(units.columns) == ["run_a", "run_b"]
        np.testing.assert_array_equal(units.to_numpy(), [[1.0, 3.0], [2.0, 4.0]])

    def test_averages_runs_within_each_subject(self):
        member_values = pd.DataFrame({"run_a1": [1.0, 2.0], "run_a2": [3.0, 6.0], "run_b1": [10.0, 20.0]})
        member_keys = {"run_a1": ("m1",), "run_a2": ("m1",), "run_b1": ("m2",)}

        units = average_within_units(member_values=member_values, member_keys=member_keys)

        assert list(units.columns) == ["m1", "m2"]
        np.testing.assert_array_equal(units["m1"].to_numpy(), [2.0, 4.0])
        np.testing.assert_array_equal(units["m2"].to_numpy(), [10.0, 20.0])

    def test_inner_levels_are_averaged_first_so_each_counts_equally(self):
        # m1 has two sessions on d1 (0 and 2, mean 1) and one on d2 (5): m1 = mean(1, 5) = 3,
        # not the flat mean of its three sessions, 7/3.
        member_values = pd.DataFrame({"s1": [0.0], "s2": [2.0], "s3": [5.0], "s4": [10.0]})
        member_keys = {"s1": ("m1", "d1"), "s2": ("m1", "d1"), "s3": ("m1", "d2"), "s4": ("m2", "d1")}

        units = average_within_units(member_values=member_values, member_keys=member_keys)

        assert list(units.columns) == ["m1", "m2"]
        np.testing.assert_array_equal(units.to_numpy(), [[3.0, 10.0]])

    def test_same_inner_value_under_different_units_stays_separate(self):
        # Both subjects have a "d1"; the day is nested inside the subject, so the two never mix.
        member_values = pd.DataFrame({"s1": [1.0], "s2": [9.0]})
        member_keys = {"s1": ("m1", "d1"), "s2": ("m2", "d1")}

        units = average_within_units(member_values=member_values, member_keys=member_keys)

        np.testing.assert_array_equal(units.to_numpy(), [[1.0, 9.0]])

    def test_nan_runs_are_left_out_of_their_unit(self):
        member_values = pd.DataFrame({"s1": [1.0, np.nan], "s2": [np.nan, np.nan], "s3": [4.0, 6.0]})
        member_keys = {"s1": ("m1",), "s2": ("m1",), "s3": ("m2",)}

        units = average_within_units(member_values=member_values, member_keys=member_keys)

        np.testing.assert_array_equal(units["m1"].to_numpy(), [1.0, np.nan])
        np.testing.assert_array_equal(units["m2"].to_numpy(), [4.0, 6.0])

    def test_units_keep_their_first_appearance_order(self):
        member_values = pd.DataFrame({"s1": [1.0], "s2": [2.0], "s3": [3.0]})
        member_keys = {"s1": ("zeta",), "s2": ("alpha",), "s3": ("zeta",)}

        units = average_within_units(member_values=member_values, member_keys=member_keys)

        assert list(units.columns) == ["zeta", "alpha"]
        np.testing.assert_array_equal(units.to_numpy(), [[2.0, 2.0]])

    def test_keeps_the_row_index(self):
        member_values = pd.DataFrame(
            {"s1": [1.0, 2.0], "s2": [3.0, 4.0]}, index=pd.Index(["baseline", "drug"], name="epoch")
        )

        units = average_within_units(member_values=member_values, member_keys={"s1": ("m1",), "s2": ("m1",)})

        assert list(units.index) == ["baseline", "drug"]
        np.testing.assert_array_equal(units["m1"].to_numpy(), [2.0, 3.0])
