"""Label Groups step: edit the project's session table.

The table lives in the output root folder. Opening it adds a row for each session folder selected
on the homepage that it does not list yet.
"""

import logging
from collections.abc import Callable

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
    group_by: pn.widgets.MultiChoice,
    unit_of_analysis: pn.widgets.Select,
    on_saved: Callable[[], None],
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
    group_by : panel.widgets.MultiChoice
        The homepage's Group By choice, whose columns' empty cells the page flags.
    unit_of_analysis : panel.widgets.Select
        The homepage's Unit of Analysis choice, whose column's empty cells the page flags.
    on_saved : callable
        Called after each save of the session table, so the homepage can show the step as done.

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
        group_by=group_by,
        unit_of_analysis=unit_of_analysis,
        on_saved=on_saved,
    )
    page_links.offer_template(name="Label Groups", template=page.build_template())
    return page
