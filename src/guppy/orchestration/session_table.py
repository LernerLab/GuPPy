"""Session Table step: view and edit the project's session table.

The table lives in the output root folder and lists every session found under the input root
folder, so the page depends on the two root folders alone, not on which sessions are selected.
"""

import logging
from collections.abc import Callable

from ..frontend.session_table import SessionTablePage
from ..utils import page_links

logger = logging.getLogger(__name__)


def orchestrate_session_table_page(
    *,
    input_root_folder: str | None,
    output_root_folder: str | None,
    on_saved: Callable[[], None] | None = None,
) -> SessionTablePage:
    """Offer the Session Table page for a project.

    Parameters
    ----------
    input_root_folder : str or None
        The project's input root folder, or ``None`` when none is chosen.
    output_root_folder : str or None
        The project's output root folder, or ``None`` when none is chosen.
    on_saved : callable, optional
        Called with no arguments after the table is saved.

    Returns
    -------
    SessionTablePage
        The page offered.

    Raises
    ------
    ValueError
        If either root folder has not been chosen.
    """
    if input_root_folder is None or output_root_folder is None:
        raise ValueError(
            "The session table needs both an input root folder and an output root folder. Choose them in the "
            "Root Folder Selection card first."
        )
    page = SessionTablePage(
        input_root_folder=input_root_folder, output_root_folder=output_root_folder, on_saved=on_saved
    )
    page_links.offer_template(name="Session Table", template=page.build_template())
    return page
