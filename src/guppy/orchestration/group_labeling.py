"""Label Groups step: edit the project's session table and choose the column groups are made by.

The table lives in the output root folder. Opening it adds a row for each session folder selected
on the homepage that it does not list yet.
"""

import logging

import panel as pn

from ..frontend.group_labeling import GroupLabelingPage
from ..utils import page_links

logger = logging.getLogger(__name__)


def orchestrate_group_labeling_page(
    *,
    input_root_folder: str,
    output_root_folder: str,
    session_folders: list[str],
    selected_runs: dict[str, list[str]],
    compare_by: pn.widgets.MultiChoice,
    average_within: pn.widgets.MultiChoice,
) -> GroupLabelingPage:
    """Offer the Label Groups page for a project.

    Parameters
    ----------
    input_root_folder : str
        The project's input root folder.
    output_root_folder : str
        The project's output root folder.
    session_folders : list of str
        The session folders selected on the homepage, which the table gains rows for.
    selected_runs : dict of str to list of str
        The run names selected on the homepage for each session folder.
    compare_by : panel.widgets.MultiChoice
        The homepage's Compare By choice, shown on the page.
    average_within : panel.widgets.MultiChoice
        The homepage's Average Within choice, shown on the page.

    Returns
    -------
    GroupLabelingPage
        The page offered.
    """
    page = GroupLabelingPage(
        input_root_folder=input_root_folder,
        output_root_folder=output_root_folder,
        session_folders=session_folders,
        selected_runs=selected_runs,
        compare_by=compare_by,
        average_within=average_within,
    )
    page_links.offer_template(name="Label Groups", template=page.build_template())
    return page
