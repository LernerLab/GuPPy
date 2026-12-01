import re
from datetime import datetime, timedelta

import pytest

from guppy.frontend.step_status import StepStatus
from guppy.utils.completed_steps import StepSummary


@pytest.fixture
def status(panel_extension):
    return StepStatus(has_progress=True, has_results=True)


def message_text(status):
    return re.sub(r"<[^>]+>", "", status.message.object)


class TestStepStatus:
    def test_starts_as_not_run_yet(self, status):
        assert message_text(status) == "Not run yet"
        assert status.progress.visible is False
        assert status.results_button.visible is False

    def test_a_step_without_progress_or_results_has_neither(self, panel_extension):
        status = StepStatus(has_progress=False, has_results=False)

        assert status.progress is None
        assert status.results_button is None
        assert message_text(status) == "Not run yet"

    def test_running_shows_an_empty_progress_bar(self, status):
        status.progress.value = 7

        status.set_running()

        assert message_text(status) == "Running…"
        assert status.progress.visible is True
        assert status.progress.value == 0

    def test_done_hides_the_progress_bar_and_says_when(self, status):
        status.set_running()

        status.set_done()

        assert re.fullmatch(r"✓ Done at \d\d:\d\d", message_text(status))
        assert status.progress.visible is False

    def test_failed_hides_the_progress_bar_and_says_when(self, status):
        status.set_running()

        status.set_failed()

        assert re.fullmatch(r"✗ Failed at \d\d:\d\d", message_text(status))
        assert status.progress.visible is False

    def test_opened_says_when(self, panel_extension):
        status = StepStatus(has_progress=False, has_results=False)

        status.set_opened()

        assert re.fullmatch(r"✓ Opened at \d\d:\d\d", message_text(status))

    def test_a_step_without_progress_can_be_done(self, panel_extension):
        status = StepStatus(has_progress=False, has_results=False)

        status.set_done()

        assert re.fullmatch(r"✓ Done at \d\d:\d\d", message_text(status))

    def test_running_until_done_or_failed(self, status):
        assert status.running is False
        status.set_running()
        assert status.running is True
        status.set_done()
        assert status.running is False
        status.set_running()
        status.set_failed()
        assert status.running is False


class TestShowSummary:
    def test_finished_nowhere_is_not_run_yet(self, status):
        status.set_done()

        status.show_summary(
            summary=StepSummary(completed_count=0, folder_count=2, finished_at=None, newer_upstream_step=None),
            folder_noun="runs",
            newer_upstream_title=None,
        )

        assert message_text(status) == "Not run yet"

    def test_finished_in_some_folders_says_how_many(self, status):
        status.show_summary(
            summary=StepSummary(
                completed_count=2, folder_count=3, finished_at=datetime.now().astimezone(), newer_upstream_step=None
            ),
            folder_noun="runs",
            newer_upstream_title=None,
        )

        assert message_text(status) == "Done for 2 of 3 runs"

    def test_finished_today_says_the_time(self, status):
        finished_at = datetime.now().astimezone().replace(hour=0, minute=5)

        status.show_summary(
            summary=StepSummary(completed_count=1, folder_count=1, finished_at=finished_at, newer_upstream_step=None),
            folder_noun="runs",
            newer_upstream_title=None,
        )

        assert message_text(status) == "✓ Done at 00:05"

    def test_finished_another_day_says_the_date(self, status):
        finished_at = datetime(2026, 11, 30, 14, 2).astimezone()

        status.show_summary(
            summary=StepSummary(completed_count=1, folder_count=1, finished_at=finished_at, newer_upstream_step=None),
            folder_noun="groups",
            newer_upstream_title=None,
        )

        assert message_text(status) == "✓ Done Nov 30 at 14:02"

    def test_out_of_date_names_the_newer_step(self, status):
        status.show_summary(
            summary=StepSummary(
                completed_count=1,
                folder_count=2,
                finished_at=datetime.now().astimezone() - timedelta(hours=1),
                newer_upstream_step="preprocess",
            ),
            folder_noun="runs",
            newer_upstream_title="Preprocess",
        )

        assert message_text(status) == "⚠ Out of date: Preprocess ran after it"


class TestProgressGradient:
    def test_an_empty_bar_starts_at_the_violet_end_of_the_logo_gradient(self, status):
        (stylesheet,) = status.progress.stylesheets

        assert "linear-gradient(90deg, #6E56CF, #1F7FC4, #14A39A, #5DB45C)" in stylesheet
        assert "background-size: 10000.00% 100%" in stylesheet

    def test_the_gradient_spans_the_track_as_the_bar_fills(self, status):
        # At 60%, the filled part is 60% of the track, so the gradient is drawn 100 / 60 times as wide.
        status.progress.value = 60

        (stylesheet,) = status.progress.stylesheets
        assert "background-size: 166.67% 100%" in stylesheet

    def test_a_full_bar_shows_the_whole_gradient(self, status):
        status.progress.value = 100

        (stylesheet,) = status.progress.stylesheets
        assert "background-size: 100.00% 100%" in stylesheet

    def test_the_gradient_follows_the_fraction_done_when_the_maximum_is_not_100(self, status):
        # A step counts its own work units: 3 of 5 is 60% done, the same gradient as 60 of 100.
        status.progress.max = 5
        status.progress.value = 3

        (stylesheet,) = status.progress.stylesheets
        assert "background-size: 166.67% 100%" in stylesheet

    def test_changing_only_the_maximum_repaints_the_gradient(self, status):
        status.progress.value = 3
        status.progress.max = 6

        (stylesheet,) = status.progress.stylesheets
        assert "background-size: 200.00% 100%" in stylesheet
