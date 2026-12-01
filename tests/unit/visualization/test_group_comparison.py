import holoviews as hv
import numpy as np

from guppy.visualization.group_comparison import build_group_overlay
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
        )

        band_drug, curve_drug, band_saline, curve_saline, zero_line = overlay
        assert isinstance(band_drug, hv.Spread) and isinstance(zero_line, hv.HLine)
        assert (curve_drug.label, curve_saline.label) == ("drug", "saline")
        np.testing.assert_array_equal(curve_saline.dimension_values("Z-Score"), np.array([0.0, 0.5, 1.0]))
        np.testing.assert_array_equal(band_saline.dimension_values("err"), np.array([0.2, 0.2, 0.2]))
        assert curve_drug.opts.get().kwargs["color"] == GREEN
        assert curve_saline.opts.get().kwargs["color"] == BLUE
