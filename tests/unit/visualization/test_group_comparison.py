import holoviews as hv
import numpy as np
import pytest

from guppy.visualization.group_comparison import build_group_overlay, build_unit_traces
from guppy.visualization.palette import BLUE, GREEN


class TestBuildGroupOverlay:
    def test_draws_a_band_and_curve_per_group_in_palette_order(self):
        timestamps = np.array([0.0, 1.0, 2.0])

        overlay = build_group_overlay(
            timestamps=timestamps,
            means={"drug": np.array([1.0, 2.0, 3.0]), "saline": np.array([0.0, 0.5, 1.0])},
            errors={"drug": np.array([0.1, 0.1, 0.1]), "saline": np.array([0.2, 0.2, 0.2])},
            value_label="Z-Score",
            title="reward_dms_z_score_dms",
            significant=np.array([0, 1, 1]),
            significance_level=0.05,
        )

        band_drug, curve_drug, band_saline, curve_saline, zero_line, bar = overlay
        assert isinstance(band_drug, hv.Spread) and isinstance(zero_line, hv.HLine)
        assert (curve_drug.label, curve_saline.label) == ("drug", "saline")
        np.testing.assert_array_equal(curve_saline.dimension_values("Z-Score"), np.array([0.0, 0.5, 1.0]))
        np.testing.assert_array_equal(band_saline.dimension_values("err"), np.array([0.2, 0.2, 0.2]))
        assert curve_drug.opts.get().kwargs["color"] == GREEN
        assert curve_saline.opts.get().kwargs["color"] == BLUE

    def test_marks_where_the_difference_is_significant(self):
        overlay = build_group_overlay(
            timestamps=np.array([0.0, 1.0, 2.0, 3.0]),
            means={"drug": np.array([0.0, 2.0, 2.0, 0.0]), "saline": np.array([0.0, 0.0, 0.0, 0.0])},
            errors={"drug": np.array([0.0, 0.0, 0.0, 0.0]), "saline": np.array([0.0, 0.0, 0.0, 0.0])},
            value_label="Z-Score",
            title="reward_dms_z_score_dms",
            significant=np.array([0, 1, 1, 0]),
            significance_level=0.05,
        )

        bar = overlay.get(5)
        assert isinstance(bar, hv.Rectangles)
        assert bar.label == "Significant (alpha = 0.05)"
        # One stretch, spanning the two significant timepoints.
        assert len(bar.data) == 1


class TestBuildUnitTraces:
    @pytest.fixture
    def overlay(self):
        return build_unit_traces(
            timestamps=np.array([0.0, 1.0, 2.0]),
            traces={
                "drug": np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]]),
                "saline": np.array([[0.0, 0.5, 1.0]]),
            },
            value_label="Z-Score",
            title="One Trace per Subject",
            significant=np.array([0, 1, 1]),
            significance_level=0.05,
        )

    def test_draws_each_units_trace_and_the_mean_per_group_in_palette_order(self, overlay):
        units_drug, mean_drug, units_saline, mean_saline, zero_line, bar = overlay
        assert isinstance(units_drug, hv.Path) and isinstance(zero_line, hv.HLine)
        assert (mean_drug.label, mean_saline.label) == ("drug", "saline")
        assert [path[:, 1].tolist() for path in units_drug.split(datatype="array")] == [
            [1.0, 2.0, 3.0],
            [3.0, 4.0, 5.0],
        ]
        np.testing.assert_array_equal(mean_drug.dimension_values("Z-Score"), np.array([2.0, 3.0, 4.0]))
        np.testing.assert_array_equal(mean_saline.dimension_values("Z-Score"), np.array([0.0, 0.5, 1.0]))
        assert units_drug.opts.get().kwargs["color"] == mean_drug.opts.get().kwargs["color"] == GREEN
        assert units_saline.opts.get().kwargs["color"] == BLUE
        assert overlay.opts.get().kwargs["title"] == "One Trace per Subject"

    def test_marks_where_the_difference_is_significant_above_the_traces(self, overlay):
        bar = overlay.get(5)

        # The traces span 0 to 5; 8% headroom puts the top at 5.4 and the 4% bar 0.216 below it.
        assert isinstance(bar, hv.Rectangles)
        assert bar.label == "Significant (alpha = 0.05)"
        np.testing.assert_allclose(bar.array(), np.array([[1.0, 5.184, 2.0, 5.4]]))
        np.testing.assert_allclose(overlay.opts.get().kwargs["ylim"], (0.0, 5.4))

    def test_spans_exactly_the_psth_window(self, overlay):
        assert overlay.opts.get().kwargs["xlim"] == (0.0, 2.0)
