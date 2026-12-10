"""Per-session failure isolation for pipeline steps.

A step that loops over many sessions keeps going when one session raises: the failure is
recorded against that session, the remaining sessions run, and the step ends by raising a
:class:`SessionFailureError` that names every session that failed and why.
"""

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from guppy.utils import progress
from guppy.utils.utils import relative_output_labels

logger = logging.getLogger(__name__)


class SessionFailureError(Exception):
    """Raised at the end of a step in which one or more sessions failed.

    Parameters
    ----------
    step_name : str
        Name of the step, as the sidebar shows it.
    session_count : int
        Number of sessions the step ran over.
    failures : dict of {str: Exception}
        The exception each failed session raised, keyed by the session's label.
    failed_session_folders : list of str
        The failed sessions' folders, in the order of ``failures``.
    """

    def __init__(
        self,
        *,
        step_name: str,
        session_count: int,
        failures: dict[str, Exception],
        failed_session_folders: list[str],
    ) -> None:
        self.step_name = step_name
        self.session_count = session_count
        self.failures = failures
        self.failed_session_folders = failed_session_folders
        summary = f"{step_name} failed for {len(failures)} of {session_count} session(s)."
        finished_count = session_count - len(failures)
        if finished_count > 0:
            summary += f" The other {finished_count} finished."
        lines = [summary]
        for label, exception in failures.items():
            lines.append(f"[{label}] {type(exception).__name__}: {exception}")
        super().__init__("\n".join(lines))


class SessionFailures:
    """Collect the failures of a step's sessions so one failing session does not stop the rest.

    Parameters
    ----------
    step_name : str
        Name of the step, used in the error raised by :meth:`raise_if_any`.
    session_folders : list of str
        Every session the step runs over.
    """

    def __init__(self, *, step_name: str, session_folders: list[str]) -> None:
        self.step_name = step_name
        self.session_folders = list(session_folders)
        self._labels = relative_output_labels(self.session_folders)
        self._failures = {}

    @contextmanager
    def isolate(self, session_folder: str) -> Iterator[None]:
        """Run the enclosed work for ``session_folder``, recording any exception instead of raising it.

        Only the first failure of a session is kept.
        """
        try:
            yield
        except Exception as exception:
            # logger.exception keeps the traceback in the log; the raised summary carries only messages.
            logger.exception("%s failed for session %s", self.step_name, session_folder)
            self._failures.setdefault(session_folder, exception)

    def has_failed(self, session_folder: str) -> bool:
        """Report whether ``session_folder`` has recorded a failure."""
        return session_folder in self._failures

    def raise_if_any(self) -> None:
        """Raise :class:`SessionFailureError` when any session failed.

        A step over a single session raises that session's own exception unchanged.
        """
        if not self._failures:
            return
        if len(self.session_folders) == 1:
            raise next(iter(self._failures.values()))
        raise SessionFailureError(
            step_name=self.step_name,
            session_count=len(self.session_folders),
            failures={self._labels[session]: exception for session, exception in self._failures.items()},
            failed_session_folders=list(self._failures),
        )


def run_for_each_session(
    *,
    step_name: str,
    function: Callable[[dict[str, object]], None],
    input_parameters: dict[str, object],
    combine_data: bool,
) -> None:
    """Run a step's worker once per selected session, so a failing session leaves the rest to finish.

    Each call receives the input parameters narrowed to one session and draws its progress as
    that session's share of the step's bar. A single session, or sessions merged into one output
    by Combine Data, run in one call that raises its own exception.

    Parameters
    ----------
    step_name : str
        Name of the step, used in the error raised when sessions fail.
    function : callable
        The step's worker; takes the input parameters.
    input_parameters : dict
        Full pipeline input parameters; uses ``session_folders``.
    combine_data : bool
        Whether any of the runs are combined across sessions.

    Raises
    ------
    SessionFailureError
        After every session has run, when one or more of them failed.
    """
    session_folders = input_parameters["session_folders"]
    if combine_data or len(session_folders) == 1:
        function(input_parameters)
        return

    failures = SessionFailures(step_name=step_name, session_folders=session_folders)
    for index, session_folder in enumerate(session_folders):
        with progress.share(index=index, count=len(session_folders)), failures.isolate(session_folder):
            function({**input_parameters, "session_folders": [session_folder]})
    failures.raise_if_any()
