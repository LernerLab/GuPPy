import logging
from pathlib import Path

import numpy as np

from .save_parameters import save_parameters
from ..analysis.io_utils import is_continuous_label
from ..frontend.parameterized_plotter import available_psth_metrics
from ..frontend.psth_comparisons_view import ComparisonRun, ComparisonSettings
from ..frontend.visualization_dashboard import whole_session_result_tabs
from ..frontend.visualization_page import OutputFolder, VisualizationPage
from ..utils import page_links
from ..utils.group_definitions import existing_group_folders
from ..utils.session_table import (
    RUN_NAME_COLUMN,
    SESSION_COLUMN,
    read_session_table,
    session_key,
    session_table_path,
)
from ..utils.stores_list import read_stores_list
from ..utils.utils import (
    event_labels_for_analysis,
    get_all_stores_for_combining_data,
    parse_run_name,
    relative_output_labels,
    select_run_folders,
)
from ..utils.validation import validate_group_definitions

logger = logging.getLogger(__name__)

# Glob patterns matching the PSTH result files step 4 writes, one per metric.
PSTH_FILE_PATTERNS = ("*_z_score_*.h5", "*_dff_*.h5")

# What step 5 can show, and the steps that produce it, for the error raised when a
# selected directory holds none of it.
NOTHING_TO_VISUALIZE_HINT = (
    "Step 5 shows PSTH results, which need behavioral events and come from step 4 (or, for a "
    "'_group' directory, from the Group Analysis step); binned metrics and covariate correlations "
    "from step 4; and results from the Tonic Analysis step."
)


def _output_folder(*, filepath: str, events: list[str], label: str) -> OutputFolder | None:
    """Describe one output directory for the Visualization page, or skip it when it holds nothing to show.

    A directory without PSTH results, for example a session with no behavioral events,
    is still shown when it holds Tonic Analysis results or binned metrics.

    Parameters
    ----------
    filepath : str
        Path to an output directory: a session run folder or a group folder.
    events : list of str
        Store labels (row 1 of store_array) to include in the visualization.
    label : str
        What tells the directory apart from the others on the page.

    Returns
    -------
    OutputFolder or None
        None, with a warning naming the directory, when it holds nothing step 5 can show.
    """
    events = [name.replace("\\", "_").replace("/", "_") for name in events if not is_continuous_label(name)]
    available_metrics = available_psth_metrics(filepath=filepath, events=events) if len(events) > 0 else []
    if not available_metrics and not whole_session_result_tabs(filepath=filepath):
        logger.warning(
            "Nothing to visualize was found in %s, so it is left off the Visualization page. %s",
            filepath,
            NOTHING_TO_VISUALIZE_HINT,
        )
        return None
    return OutputFolder(
        path=str(filepath),
        label=label,
        events=events if available_metrics else [],
        available_metrics=available_metrics,
    )


def _output_directories(inputParameters: dict[str, object]) -> list[str]:
    """Return every output directory step 5 offers.

    The selected session runs plus the groups of the chosen group-by column, which are
    visualized the same way.

    Parameters
    ----------
    inputParameters : dict
        The full input-parameters dict passed to :func:`visualizeResults`.

    Returns
    -------
    list of str
        Paths to the run folders and group folders being visualized.
    """
    run_folders = existing_group_folders(
        group_by=inputParameters["group_by"], output_root_folder=inputParameters["output_root_folder"]
    )
    selected_runs = inputParameters.get("selected_runs") or {}
    for filepath in inputParameters["session_folders"]:
        if not selected_runs.get(filepath):
            # Session not in selected_runs (e.g. it holds no runs yet, which the homepage
            # gate `validate_selected_runs_for_consumers` skips). Nothing to visualize.
            continue
        run_folders.extend(select_run_folders(filepath, inputParameters=inputParameters))
    return run_folders


def _has_results_to_visualize(*, output_directory: str) -> bool:
    """Return whether ``output_directory`` holds anything a step-5 dashboard can show.

    Parameters
    ----------
    output_directory : str
        A session run folder or a group folder.

    Returns
    -------
    bool
        True when the directory holds PSTH results, Tonic Analysis results, or binned
        metrics.
    """
    # PSTH output files use the ".h5" extension (pandas HDF5) and embed the metric name,
    # e.g. "<event>_<site>_z_score_<site>.h5". Step-3 z-score/dff files use ".hdf5" and
    # are therefore never false-positives. The transient frequency/amplitude tables
    # ("freqAndAmp_z_score_<site>.h5") also carry the metric name, and step 4 writes them
    # whether or not the run has events, so they are excluded.
    has_psth_results = any(
        not path.name.startswith("freqAndAmp_")
        for pattern in PSTH_FILE_PATTERNS
        for path in Path(output_directory).glob(pattern)
    )
    return has_psth_results or bool(whole_session_result_tabs(filepath=output_directory))


def _validate_results_exist(inputParameters: dict[str, object]) -> None:
    """Check that at least one selected output directory holds results step 5 can show.

    Parameters
    ----------
    inputParameters : dict
        The full input-parameters dict passed to :func:`visualizeResults`.

    Raises
    ------
    ValueError
        When none of the selected output directories hold PSTH results, Tonic Analysis
        results, or binned metrics.
    """
    run_folders = _output_directories(inputParameters)

    if not run_folders:
        return  # Nothing to check; the main function will handle the empty case.

    if any(_has_results_to_visualize(output_directory=run_folder) for run_folder in run_folders):
        return

    directory_lines = "\n  - ".join(run_folders)
    raise ValueError(
        f"Nothing to visualize was found in any of the {len(run_folders)} selected output "
        f"director(ies):\n"
        f"  - {directory_lines}\n\n"
        f"{NOTHING_TO_VISUALIZE_HINT}"
    )


def _comparison_runs(
    *, run_folders: list[tuple[str, OutputFolder]], inputParameters: dict[str, object]
) -> list[ComparisonRun]:
    """Describe the selected session runs holding PSTH results for the PSTH Comparisons tab.

    Parameters
    ----------
    run_folders : list of (str, OutputFolder)
        Each selected run with its session folder.
    inputParameters : dict
        Full pipeline input parameters; uses ``input_root_folder`` and ``output_root_folder``.

    Returns
    -------
    list of ComparisonRun
        One per run holding PSTH results, carrying its session's values in the session table, which
        are empty when the project has no session table or the table has no row for the session.
    """
    output_root_folder = inputParameters["output_root_folder"]
    table = (
        read_session_table(output_root_folder=output_root_folder).set_index(SESSION_COLUMN)
        if Path(session_table_path(output_root_folder=output_root_folder)).exists()
        else None
    )
    runs = []
    for session_folder, output_folder in run_folders:
        if not output_folder.available_metrics:
            continue
        session = session_key(session_path=session_folder, input_root_folder=inputParameters["input_root_folder"])
        values = table.loc[session].to_dict() if table is not None and session in table.index else {}
        columns = list(table.columns) if table is not None else []
        attributes = {column: values.get(column, "") for column in columns}
        attributes[RUN_NAME_COLUMN] = parse_run_name(output_folder.path)
        runs.append(
            ComparisonRun(
                path=output_folder.path,
                session=session,
                attributes=attributes,
                events=output_folder.events,
                available_metrics=output_folder.available_metrics,
            )
        )
    return runs


def visualizeResults(inputParameters: dict[str, object]) -> VisualizationPage:
    """Entry point for step-5 visualization: validate preconditions and offer the Visualization page.

    Every selected run and group is offered on one page, which shows one directory's
    dashboard at a time, along with a PSTH Comparisons tab over the selected session runs.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters.

    Returns
    -------
    VisualizationPage
        The page offered.

    Raises
    ------
    ValueError
        When a group directory is not usable, or when no selected output
        directory holds PSTH results, Tonic Analysis results, or binned metrics.
    """

    _validate_results_exist(inputParameters)
    group_folders = existing_group_folders(
        group_by=inputParameters["group_by"], output_root_folder=inputParameters["output_root_folder"]
    )
    validate_group_definitions(group_folders=group_folders)

    combine_data = inputParameters["combine_data"]
    selected_runs = inputParameters.get("selected_runs") or {}
    # A session with no selected run is skipped rather than fatal: visualizing a group on
    # its own is a legitimate request that leaves the individual selection empty.
    session_folders = [session for session in inputParameters["session_folders"] if selected_runs.get(session)]

    if not session_folders and not group_folders:
        message = (
            "Nothing is selected to visualize. Pick at least one output directory in the Output "
            "Folder Selection panel, or in the Home tab's Significance Testing section choose a Group By column "
            "whose groups Group Analysis has written."
        )
        logger.error(message)
        raise ValueError(message)

    # One label per directory, built over every directory being offered, so each names
    # its run by the path that distinguishes it from the others on screen.
    labels = relative_output_labels(_output_directories(inputParameters))

    # Snapshot the parameters being executed into each selected output dir so the
    # on-disk GuPPyParamtersUsed.json always reflects the last-run configuration. This
    # iterates the individual sessions only, so a group's own snapshot keeps recording
    # how it was averaged.
    if session_folders:
        save_parameters(inputParameters={**inputParameters, "session_folders": session_folders})
    output_folders = []
    session_runs = []
    if combine_data == True:
        run_folders = []
        for i in range(len(session_folders)):
            filepath = session_folders[i]
            run_folders.append(select_run_folders(filepath, inputParameters=inputParameters))
        run_folders = list(np.concatenate(run_folders).flatten())
        combined_output_groups = get_all_stores_for_combining_data(run_folders)
        for i in range(len(combined_output_groups)):
            store_array = np.asarray([[], []])
            for j in range(len(combined_output_groups[i])):
                store_array = np.concatenate(
                    (
                        store_array,
                        read_stores_list(run_folder=combined_output_groups[i][j]),
                    ),
                    axis=1,
                )
            store_array = np.unique(store_array, axis=1)
            filepath = combined_output_groups[i][0]
            output_folders.append(
                _output_folder(
                    filepath=filepath,
                    events=event_labels_for_analysis(store_array=store_array, inputParameters=inputParameters),
                    label=labels[str(filepath)],
                )
            )
    else:
        for i in range(len(session_folders)):
            filepath = session_folders[i]
            run_folders = select_run_folders(filepath, inputParameters=inputParameters)
            for j in range(len(run_folders)):
                filepath = run_folders[j]
                store_array = read_stores_list(run_folder=filepath)
                output_folder = _output_folder(
                    filepath=filepath,
                    events=event_labels_for_analysis(store_array=store_array, inputParameters=inputParameters),
                    label=labels[str(filepath)],
                )
                output_folders.append(output_folder)
                if output_folder is not None:
                    session_runs.append((session_folders[i], output_folder))

    # Groups are ordinary output directories to the visualizer, offered alongside any
    # selected session runs rather than instead of them.
    for group_folder in group_folders:
        store_array = read_stores_list(run_folder=group_folder)
        output_folders.append(
            _output_folder(
                filepath=group_folder,
                events=event_labels_for_analysis(store_array=store_array, inputParameters=inputParameters),
                label=labels[str(group_folder)],
            )
        )

    output_folders = [output_folder for output_folder in output_folders if output_folder is not None]
    if not output_folders:
        raise ValueError(
            f"None of the selected output directories hold complete results to visualize. {NOTHING_TO_VISUALIZE_HINT}"
        )
    page = VisualizationPage(
        output_folders=output_folders,
        # Default the x-axis to the actual PSTH window (nSecPrev is negative by
        # convention) so the traces fill the plot; users can still type/zoom beyond it.
        x_min=float(inputParameters["nSecPrev"]),
        x_max=float(inputParameters["nSecPost"]),
        comparison_runs=_comparison_runs(run_folders=session_runs, inputParameters=inputParameters),
        comparison_settings=ComparisonSettings(
            significance_level=float(inputParameters["psthSignificanceAlpha"]),
            num_resamples=int(inputParameters["psthBootstrapResamples"]),
            filter_window=int(inputParameters["filter_window"]),
        ),
    )
    page_links.offer_page(name=page.name, content=page.layout)
    return page
