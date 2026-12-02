"""Label Groups step: define a group of output runs, without computing anything.

Clicking the sidebar button shows a page on the homepage where a group is
named, given a destination, and given its member runs. Saving writes
``group_members.json`` into ``<destination>/<group_name>_group/`` — the group directory is
a definition at that point, exactly as a run folder holds ``storesList.csv`` before Step 2
fills it. The Group Analysis step then averages into whichever group directories are
selected on the homepage.
"""

import logging
from collections.abc import Callable

from ..frontend.group_labeling import GroupLabelingPage
from ..utils import page_links

logger = logging.getLogger(__name__)


def build_group_labeling_page(
    *, inputParameters: dict[str, object], on_saved: Callable[[], None] | None = None
) -> GroupLabelingPage:
    """Construct the Label Groups page from the pipeline input parameters.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters; starts the page's browsers in the output
        base directory (falling back to ``abspath``), uses ``selected_group_folders`` to
        populate its edit list, and reads the session table in ``output_root_folder``.
    on_saved : callable, optional
        Called with no arguments after a group is saved.

    Returns
    -------
    GroupLabelingPage
        The constructed page, not yet served.
    """
    return GroupLabelingPage(
        start_path=inputParameters.get("output_root_folder") or inputParameters.get("abspath") or "",
        selected_group_folders=list(inputParameters.get("selected_group_folders") or []),
        output_root_folder=inputParameters.get("output_root_folder"),
        on_saved=on_saved,
    )


def orchestrate_group_labeling_page(
    inputParameters: dict[str, object], *, on_saved: Callable[[], None] | None = None
) -> None:
    """Offer the Label Groups page.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters; see :func:`build_group_labeling_page`.
    on_saved : callable, optional
        Called with no arguments after a group is saved.
    """
    page = build_group_labeling_page(inputParameters=inputParameters, on_saved=on_saved)
    page_links.offer_template(name="Label Groups", template=page.build_template())
