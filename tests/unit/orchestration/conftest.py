import pytest


@pytest.fixture
def base_input_parameters(tmp_path) -> dict[str, object]:
    """Fully-populated inputParameters dict with all keys needed by preprocess and psth tests.

    Both roots point at ``tmp_path``, which is where these tests put their sessions, so each
    session mirrors onto itself and its run folders sit inside it.
    """
    return {
        "session_folders": [],
        "input_root_folder": str(tmp_path),
        "output_root_folder": str(tmp_path),
        "step": 0,
        "numberOfCores": 1,
        "noChannels": 2,
        "isosbestic_control": True,
        "control_fit_method": "IRWLS",
        "pair_timestamps_channel": "signal",
        "controlFitWindowMode": "full trace",
        "controlFitWindowStart": 0,
        "controlFitWindowEnd": 0,
        "photobleaching_detrend": False,
        "timeForLightsTurnOn": 5.0,
        "combine_data": False,
        "removeArtifacts": False,
        "artifactsRemovalMethod": "replace with NaN",
        "filter_window": 100,
        "zscore_method": "standard z-score",
        "baselineWindowStart": 0.0,
        "baselineWindowEnd": 2.0,
        "selectForComputePsth": "z_score",
        "nSecPrev": 5.0,
        "nSecPost": 10.0,
        "bin_psth_trials": 0,
        "use_time_or_trials": "trials",
        "baselineCorrectionStart": -2.0,
        "baselineCorrectionEnd": 0.0,
        "timeInterval": 0.1,
        "computeCorr": False,
        "computePsthSignificance": False,
        "psthComparisonsA": [],
        "psthComparisonsB": [],
        "psthSignificanceAlpha": 0.05,
        "psthBootstrapResamples": 1000,
        "useTransientsAsEvents": False,
        "peak_startPoint": 0.0,
        "peak_endPoint": 5.0,
        "auc_units": "samples",
        "store_id_to_store_label": {},
        "selectForTransientsComputation": "z_score",
        "moving_window": 15,
        "highAmpFilt": 3.0,
        "transientsThresh": 2.0,
        "transient_detection_method": "MAD threshold",
        "transient_minimum_rise": 2.0,
        "computeBinnedMetrics": False,
        "binnedMetricsWidth": 120,
        "group_by": [],
        "unit_of_analysis": "Session",
    }
