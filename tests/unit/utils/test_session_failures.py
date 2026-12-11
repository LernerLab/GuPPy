import pytest

from guppy.utils import progress
from guppy.utils.progress import StepProgress, _current_step
from guppy.utils.session_failures import (
    SessionFailureError,
    SessionFailures,
    run_for_each_session,
)


@pytest.fixture
def session_folders(tmp_path):
    return [
        str(tmp_path / "subject1" / "day1"),
        str(tmp_path / "subject2" / "day1"),
        str(tmp_path / "subject2" / "day2"),
    ]


@pytest.fixture
def failures(session_folders):
    return SessionFailures(step_name="Preprocess", session_folders=session_folders)


class TestSessionFailures:
    def test_isolate_records_the_exception_instead_of_raising(self, failures, session_folders):
        with failures.isolate(session_folders[1]):
            raise ValueError("baselineWindowStart=-1 is before the signal start 0s")

        assert (failures.has_failed(session_folders[0]), failures.has_failed(session_folders[1])) == (False, True)

    def test_raise_if_any_is_silent_when_every_session_finished(self, failures, session_folders):
        with failures.isolate(session_folders[0]):
            pass

        failures.raise_if_any()

    def test_raise_if_any_names_each_failed_session_and_its_error(self, failures, session_folders):
        with failures.isolate(session_folders[0]):
            raise ValueError("baselineWindowStart=-1 is before the signal start 0s")
        with failures.isolate(session_folders[2]):
            raise KeyError("signal_DMS")

        with pytest.raises(SessionFailureError) as exception_info:
            failures.raise_if_any()

        # Sessions sharing the folder name "day1" are told apart by their subject folder.
        assert str(exception_info.value) == (
            "Preprocess failed for 2 of 3 session(s). The other 1 finished.\n"
            "[subject1/day1] ValueError: baselineWindowStart=-1 is before the signal start 0s\n"
            "[subject2/day2] KeyError: 'signal_DMS'"
        )
        assert exception_info.value.failed_session_folders == [session_folders[0], session_folders[2]]

    def test_only_the_first_failure_of_a_session_is_kept(self, failures, session_folders):
        with failures.isolate(session_folders[0]):
            raise ValueError("first")
        with failures.isolate(session_folders[0]):
            raise ValueError("second")

        with pytest.raises(SessionFailureError) as exception_info:
            failures.raise_if_any()

        assert list(exception_info.value.failures) == ["subject1/day1"]
        assert str(exception_info.value.failures["subject1/day1"]) == "first"

    def test_a_single_session_step_raises_the_session_s_own_exception(self, session_folders):
        failures = SessionFailures(step_name="Preprocess", session_folders=session_folders[:1])
        with failures.isolate(session_folders[0]):
            raise ValueError("baselineWindowStart=-1 is before the signal start 0s")

        with pytest.raises(ValueError, match=r"^baselineWindowStart=-1 is before the signal start 0s$"):
            failures.raise_if_any()

    def test_keyboard_interrupt_is_not_swallowed(self, failures, session_folders):
        with pytest.raises(KeyboardInterrupt):
            with failures.isolate(session_folders[0]):
                raise KeyboardInterrupt


class TestRunForEachSession:
    @pytest.fixture
    def input_parameters(self, session_folders):
        return {"session_folders": session_folders, "combine_data": False, "zscore_method": "standard z-score"}

    def test_runs_the_worker_once_per_session_on_that_session_alone(self, input_parameters, session_folders):
        calls = []

        run_for_each_session(
            step_name="Preprocess", function=calls.append, input_parameters=input_parameters, combine_data=False
        )

        assert calls == [
            {"session_folders": [session_folders[0]], "combine_data": False, "zscore_method": "standard z-score"},
            {"session_folders": [session_folders[1]], "combine_data": False, "zscore_method": "standard z-score"},
            {"session_folders": [session_folders[2]], "combine_data": False, "zscore_method": "standard z-score"},
        ]

    def test_a_failing_session_leaves_the_later_sessions_to_run(self, input_parameters, session_folders):
        finished = []

        def worker(parameters):
            session_folder = parameters["session_folders"][0]
            if session_folder == session_folders[0]:
                raise ValueError("Dv1A not found")
            finished.append(session_folder)

        with pytest.raises(SessionFailureError) as exception_info:
            run_for_each_session(
                step_name="Preprocess", function=worker, input_parameters=input_parameters, combine_data=False
            )

        assert finished == [session_folders[1], session_folders[2]]
        assert str(exception_info.value) == (
            "Preprocess failed for 1 of 3 session(s). The other 2 finished.\n[subject1/day1] ValueError: Dv1A not found"
        )

    def test_combined_sessions_run_as_one_call(self, input_parameters):
        calls = []

        run_for_each_session(
            step_name="Preprocess", function=calls.append, input_parameters=input_parameters, combine_data=True
        )

        assert calls == [input_parameters]

    def test_a_single_session_runs_on_the_full_parameters(self, input_parameters, session_folders):
        input_parameters["session_folders"] = session_folders[:1]
        calls = []

        run_for_each_session(
            step_name="Preprocess", function=calls.append, input_parameters=input_parameters, combine_data=False
        )

        assert calls[0] is input_parameters

    def test_each_session_draws_its_share_of_the_bar(self, input_parameters):
        step = StepProgress()
        token = _current_step.set(step)
        bar_values = []

        def worker(parameters):
            progress.start(2)
            progress.advance()
            bar_values.append(step.value)

        try:
            run_for_each_session(
                step_name="Preprocess", function=worker, input_parameters=input_parameters, combine_data=False
            )
        finally:
            _current_step.reset(token)

        assert (step.total, bar_values) == (3000, [500, 1500, 2500])
