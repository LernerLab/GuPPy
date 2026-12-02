"""Session Table step: view and edit the project's session table.

The table lives in the output root folder. Opening it adds a row for each session folder selected
on the homepage that it does not list yet.
"""

import logging
from collections.abc import Callable

from ..frontend.session_table import SessionTablePage
from ..utils import page_links

logger = logging.getLogger(__name__)


def orchestrate_session_table_page(
    *,
    input_root_folder: str,
    output_root_folder: str,
    session_folders: list[str],
    on_saved: Callable[[], None] | None = None,
) -> SessionTablePage:
    """Offer the Session Table page for a project.

    Parameters
    ----------
    input_root_folder : str
        The project's input root folder.
    output_root_folder : str
        The project's output root folder.
    session_folders : list of str
        The session folders selected on the homepage, which the table gains rows for.
    on_saved : callable, optional
        Called with no arguments after the table is saved.

    Returns
    -------
    SessionTablePage
        The page offered.
    """
    page = SessionTablePage(
        input_root_folder=input_root_folder,
        output_root_folder=output_root_folder,
        session_folders=session_folders,
        on_saved=on_saved,
    )
    page_links.offer_template(name="Session Table", template=page.build_template())
    return page
