import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest

from guppy.testing.api import default_output_root_folder, save_parameters_snapshot


@pytest.fixture(scope="function")
def default_parameters():
    return {
        "combine_data": False,
        "isosbestic_control": True,
        "control_fit_method": "IRWLS",
        "controlFitWindowMode": "full trace",
        "controlFitWindowStart": 0,
        "controlFitWindowEnd": 0,
        "photobleaching_detrend": False,
        "timeForLightsTurnOn": 1,
        "filter_window": 100,
        "removeArtifacts": False,
        "artifactsRemovalMethod": "replace with NaN",
        "zscore_method": "standard z-score",
        "baselineWindowStart": 0,
        "baselineWindowEnd": 0,
        "nSecPrev": -10,
        "nSecPost": 20,
        "computeCorr": False,
        "useTransientsAsEvents": False,
        "timeInterval": 2,
        "bin_psth_trials": 0,
        "use_time_or_trials": "Time (min)",
        "baselineCorrectionStart": -5,
        "baselineCorrectionEnd": 0,
        "peak_startPoint": [-5.0, 0.0, 5.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        "peak_endPoint": [0.0, 3.0, 10.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        "auc_units": "samples",
        "selectForComputePsth": "z_score",
        "selectForTransientsComputation": "z_score",
        "moving_window": 15,
        "highAmpFilt": 2,
        "transientsThresh": 3,
        "transient_detection_method": "MAD threshold",
        "transient_minimum_rise": 2.0,
        "computeBinnedMetrics": False,
        "binnedMetricsWidth": 120,
        "group_by": [],
        "unit_of_analysis": "Session",
    }


def test_save_parameters(tmp_path, default_parameters):
    # Arrange: base directory with two sessions under the same parent
    session_names = ["session1", "session2"]
    base_name = "input_root_folder"
    base_dir = tmp_path / base_name
    base_dir.mkdir(parents=True, exist_ok=True)
    sessions = []
    for name in session_names:
        path = base_dir / name
        path.mkdir(parents=True, exist_ok=True)
        sessions.append(str(path))
    base_dir = str(base_dir)

    # Act: write the parameter snapshot via the API helper (headless)
    save_parameters_snapshot(base_dir=base_dir, selected_folders=sessions)

    # Assert: with no run folders created yet, the snapshot lands in each session's own
    # mirrored directory — the directory its run folders will be created in.
    output_base = Path(default_output_root_folder(base_dir=base_dir))
    for session in sessions:
        out_fp = output_base / Path(session).name / "GuPPyParamtersUsed.json"
        assert Path(out_fp).exists(), f"Missing file: {out_fp}"
        assert not (Path(session) / "GuPPyParamtersUsed.json").exists(), f"Wrote into the session {session}"

    out_fp = output_base / Path(sessions[0]).name / "GuPPyParamtersUsed.json"
    with Path(out_fp).open() as f:
        data = json.load(f)

    assert data["guppy_version"] == version("guppy-neuro")

    # Check that JSON data matches default parameters
    for key, expected_value in default_parameters.items():
        if isinstance(expected_value, np.ndarray):
            np.testing.assert_array_equal(data[key], expected_value)
        elif isinstance(expected_value, list) and any(isinstance(x, float) and np.isnan(x) for x in expected_value):
            # Handle lists with NaN values
            actual = data[key]
            assert len(actual) == len(expected_value)
            for i, (a, e) in enumerate(zip(actual, expected_value, strict=True)):
                if np.isnan(e):
                    assert np.isnan(a) or a is None, f"Mismatch at index {i}: expected NaN, got {a}"
                else:
                    assert a == e, f"Mismatch at index {i}: expected {e}, got {a}"
        else:
            assert data[key] == expected_value, f"Mismatch for {key}: expected {expected_value}, got {data[key]}"
