"""Define Groups step: edit the project's session table and choose the column groups are made by.

The table lives in the output root folder. Opening it adds a row for each session folder selected
on the homepage that it does not list yet.
"""

import logging

import panel as pn

from ..frontend.define_groups import DefineGroupsPage
from ..utils import page_links

logger = logging.getLogger(__name__)


def orchestrate_define_groups_page(
    *,
    input_root_folder: str,
    output_root_folder: str,
    session_folders: list[str],
    compare_by: pn.widgets.Select,
) -> DefineGroupsPage:
    """Offer the Define Groups page for a project.

    Parameters
    ----------
    input_root_folder : str
        The project's input root folder.
    output_root_folder : str
        The project's output root folder.
    session_folders : list of str
        The session folders selected on the homepage, which the table gains rows for.
    compare_by : panel.widgets.Select
        The homepage's Compare By choice, shown on the page.

    Returns
    -------
    DefineGroupsPage
        The page offered.
    """
    page = DefineGroupsPage(
        input_root_folder=input_root_folder,
        output_root_folder=output_root_folder,
        session_folders=session_folders,
        compare_by=compare_by,
    )
    page_links.offer_template(name="Define Groups", template=page.build_template())
    return page
