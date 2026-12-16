"""Contract tests for orchestrate_read_raw_data error enrichment."""

import shutil
import time
from pathlib import Path

import pytest

from guppy.extractors.base_recording_extractor import BaseRecordingExtractor
from guppy.orchestration.read_raw_data import orchestrate_read_raw_data
from guppy.utils.completed_steps import read_completed_steps
from guppy.utils.progress import StepProgress, _current_step
from guppy.utils.session_failures import SessionFailureError
from guppy_test_data import STUBBED_TESTING_DATA

# orchestrate_read_raw_data writes the parameter snapshot (save_parameters) into each
# selected output dir before reading, so it needs the full analysis-parameter set.
DEFAULT_ANALYSIS_PARAMETERS = {
    "combine_data": False,
    "isosbestic_control": True,
    "control_fit_method": "IRWLS",
    "pair_timestamps_channel": "signal",
    "controlFitWindowMode": "full trace",
    "controlFitWindowStart": 0,
    "controlFitWindowEnd": 0,
    "photobleaching_detrend": False,
    "timeForLightsTurnOn": 1,
    "filter_window": 100,
    "removeArtifacts": False,
    "artifactsRemovalMethod": "concatenate",
    "noChannels": 2,
    "zscore_method": "standard z-score",
    "baselineWindowStart": 0,
    "baselineWindowEnd": 0,
    "nSecPrev": -10,
    "nSecPost": 20,
    "computeCorr": False,
    "computePsthSignificance": False,
    "psthComparisonsA": [],
    "psthComparisonsB": [],
    "psthSignificanceAlpha": 0.05,
    "psthBootstrapResamples": 1000,
    "useTransientsAsEvents": False,
    "timeInterval": 2,
    "bin_psth_trials": 0,
    "use_time_or_trials": "Time (min)",
    "baselineCorrectionStart": -5,
    "baselineCorrectionEnd": 0,
    "peak_startPoint": [-5.0, 0.0, 5.0],
    "peak_endPoint": [0.0, 3.0, 10.0],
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
    "averageForGroup": False,
}


class TestOrchestrateReadRawDataErrorEnrichment:
    """Missing-event error must list the events the extractor did discover (issue #270)."""

    @pytest.fixture
    def session_with_bogus_event(self, tmp_path):
        """Copy a real stubbed Doric session and add a bogus event to storesList.csv."""
        source_folder = STUBBED_TESTING_DATA / "doric" / "sample_doric_1"
        session_folder = tmp_path / "sample_doric_1"
        shutil.copytree(source_folder, session_folder)

        run_folder = session_folder / "output_1"
        run_folder.mkdir()
        stores_list_path = run_folder / "storesList.csv"
        stores_list_path.write_text("NotARealEvent\nsignal_DMS\n")

        return str(session_folder)

    def test_missing_event_error_lists_available_events(self, session_with_bogus_event):
        input_parameters = {
            **DEFAULT_ANALYSIS_PARAMETERS,
            "session_folders": [session_with_bogus_event],
            "numberOfCores": 1,
            "noChannels": 2,
            "selected_runs": {session_with_bogus_event: ["1"]},
            "input_root_folder": str(Path(session_with_bogus_event).parent),
            "output_root_folder": str(Path(session_with_bogus_event).parent),
        }
        with pytest.raises(ValueError) as exception_info:
            orchestrate_read_raw_data(input_parameters)

        message = str(exception_info.value)
        assert "'NotARealEvent'" in message
        assert "not found in any extractor" in message
        assert "Available events:" in message
        assert "AIn-1 - Raw" in message
        assert "AIn-2 - Raw" in message
        assert "DI--O-1" in message


@pytest.fixture
def bound_step():
    """Bind a StepProgress for the duration of one test, as ``home.py`` does per step run."""
    step = StepProgress()
    token = _current_step.set(step)
    yield step
    _current_step.reset(token)


class TestProgressAccountingEndToEnd:
    """A full step-2 run reports its sample total up front and then tracks the shared
    counter the workers advance. Exercises the pre-flight count, the counter handoff, and
    the pull-through in one shot.
    """

    def test_two_event_run_reports_total_and_tracks_the_counter(self, tmp_path, monkeypatch, bound_step):
        from guppy.orchestration import read_raw_data as read_raw_data_module

        # Build a session folder with a storesList.csv referencing two fake events.
        session_folder = tmp_path / "session"
        run_folder = session_folder / "output_1"
        run_folder.mkdir(parents=True)
        (run_folder / "storesList.csv").write_text("event_a,event_b\nsignal_a,signal_b\n")

        # Two distinct instances so the run produces two tasks, letting the second read
        # observe what the first already committed. count_samples reports per-event totals;
        # read+save are no-ops on disk.
        observed_during_read = []

        class _ObservingExtractor(BaseRecordingExtractor):
            def __init__(self, event, sample_count):
                self.event = event
                self.sample_count = sample_count

            @classmethod
            def discover_events_and_flags(cls):
                raise NotImplementedError

            def count_samples(self, *, event):
                return self.sample_count

            def read(self, *, events, outputPath):
                observed_during_read.append(bound_step.value)
                time.sleep(0.05)
                return [{"store_id": event, "timestamps": [0.0]} for event in events]

            def save(self, *, output_dicts, outputPath):
                return None

            def stub(self, *, folder_path, duration_in_seconds=1.0):
                raise NotImplementedError

        def fake_build_event_to_extractor(*, folder_path, store_array, inputParameters):
            return {
                "event_a": _ObservingExtractor("event_a", 100),
                "event_b": _ObservingExtractor("event_b", 200),
            }

        monkeypatch.setattr(read_raw_data_module, "_build_event_to_extractor", fake_build_event_to_extractor)

        # numberOfCores=1 routes orchestrate_read_raw_data through its serial path,
        # which installs _SAMPLES_DONE in the parent process and calls the
        # read-and-save unit function directly — no pool, no separate patch needed.
        input_parameters = {
            **DEFAULT_ANALYSIS_PARAMETERS,
            "session_folders": [str(session_folder)],
            "numberOfCores": 1,
            "noChannels": 2,
            "selected_runs": {str(session_folder): ["1"]},
            "input_root_folder": str(session_folder.parent),
            "output_root_folder": str(session_folder.parent),
        }
        orchestrate_read_raw_data(input_parameters)

        assert bound_step.total == 300
        assert bound_step.value == 300
        # Progress is visible while the run is still going, not only at the end: the first
        # read sees nothing committed, the second sees event_a's 100 samples.
        assert observed_during_read == [0, 100]


class TestOneFailingSessionDoesNotStopTheOthers:
    """A session that fails is reported by name once every other session has been read."""

    @pytest.fixture
    def two_sessions(self, tmp_path):
        """Two copies of a stubbed Doric session; the first names an event the recording lacks."""
        source_folder = STUBBED_TESTING_DATA / "doric" / "sample_doric_1"
        session_folders = []
        for session_name, stores_list in [
            ("broken_session", "NotARealEvent\nsignal_DMS\n"),
            ("good_session", "AIn-1 - Raw,AIn-2 - Raw\ncontrol_DMS,signal_DMS\n"),
        ]:
            session_folder = tmp_path / session_name
            shutil.copytree(source_folder, session_folder)
            run_folder = session_folder / "output_1"
            run_folder.mkdir()
            (run_folder / "storesList.csv").write_text(stores_list)
            session_folders.append(str(session_folder))
        return session_folders

    @pytest.mark.parametrize("number_of_cores", [1, 2])
    def test_good_session_is_read_and_broken_session_is_named(self, two_sessions, number_of_cores):
        broken_session, good_session = two_sessions
        input_parameters = {
            **DEFAULT_ANALYSIS_PARAMETERS,
            "session_folders": two_sessions,
            "numberOfCores": number_of_cores,
            "selected_runs": {broken_session: ["1"], good_session: ["1"]},
            "input_root_folder": str(Path(good_session).parent),
            "output_root_folder": str(Path(good_session).parent),
        }

        with pytest.raises(SessionFailureError) as exception_info:
            orchestrate_read_raw_data(input_parameters)

        assert list(exception_info.value.failures) == ["broken_session"]
        assert str(exception_info.value).startswith(
            "Read Raw Data failed for 1 of 2 session(s). The other 1 finished.\n"
            "[broken_session] ValueError: Event 'NotARealEvent' not found in any extractor"
        )
        good_run_folder = Path(good_session) / "output_1"
        assert sorted(path.name for path in good_run_folder.glob("*.hdf5")) == ["AIn-1 - Raw.hdf5", "AIn-2 - Raw.hdf5"]
        assert list(read_completed_steps(folder=str(good_run_folder))) == ["read_raw_data"]
        assert read_completed_steps(folder=str(Path(broken_session) / "output_1")) == {}

    @pytest.mark.parametrize("number_of_cores", [1, 2])
    def test_failure_while_reading_is_collected_against_its_session(self, two_sessions, number_of_cores):
        broken_session, good_session = two_sessions
        broken_run_folder = Path(broken_session) / "output_1"
        (broken_run_folder / "storesList.csv").write_text("AIn-1 - Raw,AIn-2 - Raw\ncontrol_DMS,signal_DMS\n")
        # A directory where the raw data file belongs passes the pre-flight and fails the write.
        (broken_run_folder / "AIn-1 - Raw.hdf5").mkdir()
        input_parameters = {
            **DEFAULT_ANALYSIS_PARAMETERS,
            "session_folders": two_sessions,
            "numberOfCores": number_of_cores,
            "selected_runs": {broken_session: ["1"], good_session: ["1"]},
            "input_root_folder": str(Path(good_session).parent),
            "output_root_folder": str(Path(good_session).parent),
        }

        with pytest.raises(SessionFailureError) as exception_info:
            orchestrate_read_raw_data(input_parameters)

        assert list(exception_info.value.failures) == ["broken_session"]
        good_run_folder = Path(good_session) / "output_1"
        assert sorted(path.name for path in good_run_folder.glob("*.hdf5")) == ["AIn-1 - Raw.hdf5", "AIn-2 - Raw.hdf5"]
        assert list(read_completed_steps(folder=str(good_run_folder))) == ["read_raw_data"]
        assert read_completed_steps(folder=str(broken_run_folder)) == {}
