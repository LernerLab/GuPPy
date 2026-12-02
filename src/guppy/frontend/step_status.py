"""The status line under each sidebar step."""

from datetime import datetime

import panel as pn

from .header import LOGO_GRADIENT
from ..utils.completed_steps import StepSummary

_TEXT_STYLE = "font-size: 12px;"
_NOT_RUN_COLOR = "#6C757D"
_RUNNING_COLOR = "#6C757D"
_DONE_COLOR = "#1e7e34"
_FAILED_COLOR = "#c0392b"
_OUT_OF_DATE_COLOR = "#b26a00"

# The View Results button reads as a link continuing the status line, set off from it by a dot.
# The rules are marked important because the app's theme styles every button after this sheet.
_RESULTS_LINK_STYLESHEET = """
.bk-btn, .bk-btn:hover, .bk-btn:focus, .bk-btn:active {
  border: none !important; background: none !important; box-shadow: none !important;
  padding: 0 !important; font-size: 12px !important; color: #0072B5 !important;
}
.bk-btn:hover { text-decoration: underline !important; }
.bk-btn::before { content: "·"; color: #ADB5BD; margin-right: 6px; display: inline-block; }
"""


def _progress_stylesheet(*, value: int, maximum: int) -> str:
    """Return the CSS that fills a progress bar with the logo's gradient.

    The gradient spans the whole track, so a bar part-way through shows only its violet end and
    turns green as it completes. The filled part is only ``value / maximum`` of the track wide, so
    the gradient is drawn that many times wider than it.

    Parameters
    ----------
    value : int
        The bar's progress.
    maximum : int
        The value at which the bar is full.

    Returns
    -------
    str
        A stylesheet for the ``Progress`` widget.
    """
    filled_percent = max(100 * value / maximum, 1)
    gradient_width = f"{100 * 100 / filled_percent:.2f}% 100%"
    return f"""
progress[value]::-webkit-progress-value {{ background-image: {LOGO_GRADIENT}; background-size: {gradient_width}; }}
progress[value]::-moz-progress-bar {{ background-image: {LOGO_GRADIENT}; background-size: {gradient_width}; }}
"""


class StepStatus:
    """A step's status under its sidebar button.

    The status reads not run yet, running, done, failed, or opened, or, for a step that records
    its completion on disk, how far it has got across the selected folders and whether it is out
    of date.

    Parameters
    ----------
    has_progress : bool
        Whether the step runs in the background, showing a progress bar while it runs.
    has_results : bool
        Whether the step has a results page, opened from a View results button once it is done.
    """

    def __init__(self, *, has_progress: bool, has_results: bool) -> None:
        self.running = False
        self.message = pn.pane.HTML(margin=(4, 6, 4, 10), align="center")
        self.progress = None
        if has_progress:
            self.progress = pn.indicators.Progress(
                value=0, max=100, width=300, visible=False, stylesheets=[_progress_stylesheet(value=0, maximum=100)]
            )
            self.progress.param.watch(self._repaint_progress, ["value", "max"])
        self.results_button = (
            pn.widgets.Button(
                name="View Results",
                stylesheets=[_RESULTS_LINK_STYLESHEET],
                margin=(4, 0),
                align="center",
                visible=False,
            )
            if has_results
            else None
        )
        status_row = pn.Row(self.message, width=320)
        if self.results_button is not None:
            status_row.append(self.results_button)
        self.layout = pn.Column(*([self.progress] if has_progress else []), status_row, margin=0)
        self._show(text="Not run yet", color=_NOT_RUN_COLOR)

    def _repaint_progress(self, *events: object) -> None:
        self.progress.stylesheets = [_progress_stylesheet(value=self.progress.value, maximum=self.progress.max)]

    def _show(self, *, text: str, color: str) -> None:
        self.message.object = f'<span style="{_TEXT_STYLE} color: {color};">{text}</span>'

    def _now(self) -> str:
        return datetime.now().astimezone().strftime("%H:%M")

    def set_running(self) -> None:
        """Show the progress bar, empty, and say the step is running."""
        self.running = True
        self.progress.value = 0
        self.progress.visible = True
        self._show(text="Running…", color=_RUNNING_COLOR)

    def show_stage(self, *, stage: str) -> None:
        """Say which part of a multi-step run is in progress.

        Parameters
        ----------
        stage : str
            The part that is running, e.g. ``"Preprocess · default (3 of 7)"``.
        """
        self._show(text=f"Running {stage}…", color=_RUNNING_COLOR)

    def set_done(self) -> None:
        """Hide any progress bar and say when the step finished."""
        self.running = False
        if self.progress is not None:
            self.progress.visible = False
        self._show(text=f"✓ Done at {self._now()}", color=_DONE_COLOR)

    def set_failed(self) -> None:
        """Hide the progress bar and say when the step failed."""
        self.running = False
        self.progress.visible = False
        self._show(text=f"✗ Failed at {self._now()}", color=_FAILED_COLOR)

    def set_opened(self) -> None:
        """Say when the step's page was last opened."""
        self._show(text=f"✓ Opened at {self._now()}", color=_DONE_COLOR)

    def show_summary(self, *, summary: StepSummary, folder_noun: str, newer_upstream_title: str | None) -> None:
        """Say how far the step has got across the selected folders, as recorded on disk.

        Parameters
        ----------
        summary : StepSummary
            Where the step stands across the selected folders.
        folder_noun : str
            What the folders are called, in the plural, e.g. ``"runs"``.
        newer_upstream_title : str or None
            The name shown for ``summary.newer_upstream_step``, or None when there is none.
        """
        if summary.completed_count == 0:
            self._show(text="Not run yet", color=_NOT_RUN_COLOR)
        elif newer_upstream_title is not None:
            self._show(text=f"⚠ Out of date: {newer_upstream_title} ran after it", color=_OUT_OF_DATE_COLOR)
        elif summary.completed_count < summary.folder_count:
            self._show(
                text=f"Done for {summary.completed_count} of {summary.folder_count} {folder_noun}",
                color=_NOT_RUN_COLOR,
            )
        else:
            finished_at = summary.finished_at.astimezone()
            if finished_at.date() == datetime.now().astimezone().date():
                text = f"✓ Done at {finished_at:%H:%M}"
            else:
                text = f"✓ Done {finished_at:%b} {finished_at.day} at {finished_at:%H:%M}"
            self._show(text=text, color=_DONE_COLOR)
