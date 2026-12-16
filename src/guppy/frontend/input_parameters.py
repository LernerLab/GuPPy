import html
import json
import logging
import os
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np
import pandas as pd
import panel as pn

from .dandi_file_panel import DandiFilePanel
from .frontend_utils import browser_root, default_root_path
from .header import LOGO_VIOLET
from .store_labeling_instructions import SESSION_LIST_STYLE, SESSIONS_PREVIEWED
from .tile_toggle import (
    ASSIGN_PARAMETERS_TILE,
    ASSIGNED_PARAMETERS_TILE,
    DANDI_ARCHIVE_TILE,
    LIVE_PARAMETERS_TILE,
    LOCAL_FOLDER_TILE,
    tile_toggle_stylesheet,
)
from ..extractors import find_session_folders
from ..orchestration.assigned_parameters import (
    ASSIGN_MODE,
    ASSIGNED_MODE,
    LIVE_MODE,
    assign_parameters,
    read_assigned_parameters,
    unassign_parameters,
)
from ..orchestration.save_parameters import build_analysis_parameters
from ..settings import remember_root_folders, remembered_root_folders
from ..utils.dandi_filter import BUNDLED_VERDICT_CACHE_PATH, PhotometryVerdictCache
from ..utils.group_definitions import group_by_columns
from ..utils.input_folder_selections import (
    input_folder_selection_names,
    load_input_folder_selection,
    save_input_folder_selection,
)
from ..utils.session_table import RUN_NAME_COLUMN, SESSION_UNIT
from ..utils.utils import (
    common_parent_directory,
    discover_run_folders,
    is_group_folder,
    legacy_run_folders,
    output_label_under,
    parse_run_name,
    run_directory_root,
    run_folder_for_run,
    session_is_under_input_root,
    session_relative_path,
)
from ..utils.validation import (
    summarize_folders,
    validate_non_negative,
    validate_output_root_folder,
    validate_positive,
    validate_required_folder_selection,
    validate_significance_level,
)

logger = logging.getLogger(__name__)

SAME_ROOT_LABEL = "Output root folder is the same as the input root folder"

# Every card's body is WhiteSmoke.
CARD_STYLES = {"background": "WhiteSmoke"}


def offer_columns(*, choice: pn.widgets.MultiChoice, columns: list[str]) -> None:
    """Offer columns in a column choice, keeping the chosen ones that are still offered.

    Parameters
    ----------
    choice : panel.widgets.MultiChoice
        The Group By choice.
    columns : list of str
        The columns to offer, in order.
    """
    chosen = [column for column in choice.value if column in columns]
    choice.options = list(columns)
    choice.value = chosen


def offer_unit_columns(*, choice: pn.widgets.Select, columns: list[str]) -> None:
    """Offer the session and the given columns as units of analysis, keeping the chosen one while it is offered.

    Parameters
    ----------
    choice : panel.widgets.Select
        The Unit of Analysis choice.
    columns : list of str
        The session-table columns to offer after the session, in order.
    """
    options = [SESSION_UNIT, *columns]
    chosen = choice.value if choice.value in options else SESSION_UNIT
    choice.options = options
    choice.value = chosen


# White against the card's WhiteSmoke, with a border, so the sections read as
# distinct blocks rather than merging into the card behind them. The bottom padding is the
# one buffer every section and card keeps between its last control and its edge.
SECTION_STYLES = {
    "background": "White",
    "border": "1px solid #C8CCD0",
    "border-radius": "6px",
    "margin-bottom": "12px",
    "padding-bottom": "12px",
}


def _reject_group_folder_selected_as_run(*, path: str) -> None:
    """Raise when a group output directory is selected where a session run is expected.

    Parameters
    ----------
    path : str
        A path selected in the individual-analysis session or output selectors.

    Raises
    ------
    ValueError
        If ``path`` names a ``<group_name>_group`` directory.
    """
    if is_group_folder(path):
        message = (
            f"'{path}' is a group output directory, not a session run. Groups are created in the "
            "Group Analysis card and can only be opened by Step 5 (Visualization); Steps 2-4 need "
            "the raw traces a group directory does not contain."
        )
        logger.error(message)
        raise ValueError(message)


def _blank_comparison_rows(count: int) -> pd.DataFrame:
    """Build an empty PSTH comparison table of ``count`` rows.

    Parameters
    ----------
    count : int
        Number of blank rows.

    Returns
    -------
    pd.DataFrame
        Table with the ``Event A`` and ``Event B`` columns the form reads.
    """
    return pd.DataFrame({"Event A": [""] * count, "Event B": [""] * count})


def _titled_box(*, title: str, read_by: str, contents: list) -> pn.WidgetBox:
    """Build one parameter section, headed by its title and the steps that consume it.

    Parameters
    ----------
    title : str
        Heading for the section.
    read_by : str
        The pipeline steps whose workers read the section's parameters, phrased to
        follow "Read by" (e.g. ``"Step 3"``).
    contents : list
        Panel objects to lay out under the heading, in one row that wraps onto as many
        lines as the width of the page needs.

    Returns
    -------
    panel.WidgetBox
        The assembled section, stretched to the width of its container.
    """
    heading = pn.pane.Markdown(f"### {title}", sizing_mode="stretch_width", styles={"margin-bottom": "0"})
    read_by_note = pn.pane.Markdown(
        f"Read by {read_by}",
        sizing_mode="stretch_width",
        styles={"margin-top": "0"},
        css_classes=["small"],
    )
    controls = pn.FlexBox(*contents, sizing_mode="stretch_width")
    return pn.WidgetBox(heading, read_by_note, controls, sizing_mode="stretch_width", styles=SECTION_STYLES)


def _table_heading(*, label: str, description: str, width: int) -> pn.Row:
    """Label a Tabulator and give it the help icon Tabulator itself cannot carry.

    Parameters
    ----------
    label : str
        Name shown above the table.
    description : str
        Help text the icon reveals.
    width : int
        Width of the label pane, in pixels.

    Returns
    -------
    panel.Row
        The label beside its help icon.
    """
    return pn.Row(
        pn.pane.Markdown(f"**{label}**", width=width, styles={"margin-bottom": "0"}),
        pn.widgets.TooltipIcon(value=description),
    )


def _preselect(selector: pn.widgets.FileSelector, path: str) -> None:
    """Select ``path`` in a file browser and show it in the Selected files pane.

    Assigning ``value`` alone sets the parameter without redrawing the browser, so the
    choice would not appear until something else made the widget re-list its directory.

    Parameters
    ----------
    selector : pn.widgets.FileSelector
        The browser to select in.
    path : str
        Absolute path to select.
    """
    selector.value = [path]
    selector._update_files()


class ParameterForm:
    """Panel form collecting all GuPPy analysis parameters.

    Builds and owns every input widget for the individual-analysis, group-
    analysis, and visualization sections, then appends them to the provided
    Panel template's main area.

    Parameters
    ----------
    template : panel.template.base.BasicTemplate
        The Panel template whose ``main`` area will receive the form cards.
    input_root_folder : str, optional
        Folder the session folders live under, pre-selected in the Root Folder Selection card.
    output_root_folder : str, optional
        Folder the mirrored output tree is written into, pre-selected in the same card.
    use_bundled_dandi_cache : bool, optional
        Whether the DANDI catalog filter falls back on the dandiset verdicts shipped with GuPPy.
    """

    def __init__(
        self,
        *,
        template: object,
        input_root_folder: str | None = None,
        output_root_folder: str | None = None,
        use_bundled_dandi_cache: bool = True,
    ) -> None:
        self.template = template
        self.use_bundled_dandi_cache = use_bundled_dandi_cache
        # Where the file browsers open before a root is chosen. Choosing an input root
        # re-points the session browser, so this only shows until then.
        self.folder_path = default_root_path()
        self.styles = dict(CARD_STYLES)
        # Sessions the run selection was last synced against, so a change can tell which
        # sessions are new and should inherit the bulk run-name choice.
        self._sessions_in_run_selection: list[str] = []
        # Set while the bulk picker is written to programmatically, so a value dropped for
        # being gone from disk is not mistaken for the user deselecting it.
        self._suppressing_run_name_propagation = False
        # Run selections stashed per source mode, so switching to DANDI and back does not
        # discard the choices made for local sessions (and vice versa).
        self._run_selection_by_source_mode: dict[str, tuple[list[str], list[str]]] = {}

        self.setup_group_parameters()
        self.setup_individual_parameters()
        self.add_to_template()
        self.files_1.param.watch(self._on_sessions_changed, "value")
        self.run_names_for_all_sessions.param.watch(self._on_run_names_for_all_sessions_change, "value")
        self.outputs_selector.param.watch(self._load_parameters_from_selected_runs, "value")
        self.parameter_mode.param.watch(self._on_parameter_mode_change, "value")
        self.same_root_checkbox.param.watch(self._on_same_root_toggled, "value")
        self.output_root_selector.param.watch(self._on_output_location_changed, "value")
        self.input_root_selector.param.watch(self._on_input_root_folder_changed, "value")
        self.dandi_file_panel.attach_asset_selection_watcher(callback=self._on_sessions_changed)

        # The root folders a user keeps across analyses, so only the session folders are
        # left to pick each time. What the command line names wins; otherwise the pair
        # remembered from the last analysis stands in.
        remembered_input_root_folder, remembered_output_base = remembered_root_folders()
        chosen_input_root_folder = input_root_folder or remembered_input_root_folder
        chosen_output_base = output_root_folder or remembered_output_base
        if chosen_input_root_folder:
            _preselect(self.input_root_selector, str(Path(chosen_input_root_folder)))
        if chosen_output_base:
            _preselect(self.output_root_selector, str(Path(chosen_output_base)))
        # Folded away once both are known, open when either is missing: a returning user
        # never sees the card, and a first-time one finds it already open in first position.
        self.root_folder_selection.collapsed = bool(self.input_root_folder and self.output_root_folder)

    def setup_individual_parameters(self) -> None:
        """Build all widgets for the individual-analysis card and store them as instance attributes."""
        # Individual analysis components
        self.source_mode = pn.widgets.RadioButtonGroup(
            name="Data Source",
            options={"Local Folder": "local", "DANDI Archive": "dandi"},
            value="local",
            sizing_mode="stretch_width",
            stylesheets=[tile_toggle_stylesheet(tiles=[LOCAL_FOLDER_TILE, DANDI_ARCHIVE_TILE])],
        )
        self.source_mode.param.watch(self._on_source_mode_change, "value")

        self.root_folder_selection_header = pn.pane.Markdown(
            "The two folders a project keeps for the life of its analyses. Set them once and "
            "GuPPy remembers them for next time; `guppy --input-root <path> --output-root "
            "<path>` sets them at launch.",
            sizing_mode="stretch_width",
        )
        self.input_root_header = pn.pane.Markdown(
            "**Input Root Folder.** Pick the folder your session folders live under. GuPPy "
            "mirrors each session's path below it into the output root folder, so "
            "`<input root>/subject1/session1` writes its runs to "
            "`<output root>/subject1/session1`. Only local sessions use it; sessions streamed from "
            "DANDI are created inside the output root folder.",
            sizing_mode="stretch_width",
        )
        self.input_root_selector = pn.widgets.FileSelector(
            self.folder_path,
            root_directory=browser_root(path=self.folder_path),
            name="Input Root Folder",
            sizing_mode="stretch_width",
        )

        self.session_selector_header = pn.pane.Markdown(
            "**Session Folders.** Move the session folders to analyze from File Browser into Selected "
            "files: the folders themselves with \u276f\u276f, or every session inside them with "
            "Smart Select (\u276f\u276f+). Each one must sit under the input root folder.",
            sizing_mode="stretch_width",
        )

        self.saved_selection = pn.widgets.Select(
            name="Saved Selection",
            options=[],
            width=320,
            description=(
                "Selections saved with Save Selection below, kept as text files in "
                "guppy_input_folder_selections in the output root folder."
            ),
        )
        self.load_selection_button = pn.widgets.Button(
            name="Load Selection",
            button_type="primary",
            icon="folder-open",
            width=180,
            align="end",
            description="Replaces Selected files with the chosen saved selection.",
        )
        self.load_selection_button.on_click(self._load_selection)
        self.load_selection_row = pn.Row(self.saved_selection, self.load_selection_button)

        self.files_1 = pn.widgets.FileSelector(
            self.folder_path,
            root_directory=browser_root(path=self.folder_path),
            name="session_folders",
            sizing_mode="stretch_width",
        )
        browser = self.files_1._selector
        self.smart_select_filter = pn.widgets.TextInput(
            name="Smart Select Filter (\u276f\u276f+)",
            placeholder="mouse3",
            sizing_mode="stretch_width",
            # The right margin ends the box where File Browser ends, short of the browser's
            # midpoint by half the arrow-button column.
            margin=(5, 70, 5, 0),
            description=(
                "Smart Select adds only the sessions whose path below the input root folder contains this "
                "text, ignoring case. Use * to stand for any characters: */day1 adds every "
                "session folder named day1, at any depth. Leave blank to add every session found."
            ),
        )
        self.smart_select_filter_row = pn.Row(
            self.smart_select_filter, pn.Spacer(sizing_mode="stretch_width"), sizing_mode="stretch_width"
        )
        # Styled like the browser's own arrow buttons, since it moves folders across as they do.
        self.smart_select_button = pn.widgets.Button(
            name="\u276f\u276f+",
            width=50,
            sizing_mode=None,
            description=(
                "Smart Select: add every session folder inside the highlighted folders, at any depth, to "
                "Selected files."
            ),
        )
        self.smart_select_button.on_click(self._smart_select)
        browser._composite[1].insert(1, self.smart_select_button)
        self.clear_selection_button = pn.widgets.Button(
            name="\u276e\u276e\u276e",
            width=50,
            sizing_mode=None,
            description="Move every folder in Selected files back to File Browser.",
        )
        self.clear_selection_button.on_click(self._clear_selection)
        browser._composite[1].append(self.clear_selection_button)
        # Between the Directory bar and the two panes, so it is read before the arrow buttons
        # and both panes still start level.
        self.files_1._composite.insert(2, self.smart_select_filter_row)
        # Panel's own filter boxes highlight matches in place without hiding anything, which
        # reads as doing nothing.
        browser._search[False].visible = False
        browser._search[True].visible = False

        self.selection_name = pn.widgets.TextInput(
            name="Save Selection As",
            placeholder="e.g. prototype",
            width=320,
            description="The name to save Selected files under. Saving under an existing name replaces it.",
        )
        self.save_selection_button = pn.widgets.Button(
            name="Save Selection",
            button_type="primary",
            icon="device-floppy",
            width=180,
            align="end",
            description="Saves Selected files so Load Selection can bring them back after restarting GuPPy.",
        )
        self.save_selection_button.on_click(self._save_selection)
        self.save_selection_row = pn.Row(self.selection_name, self.save_selection_button)

        self.dandi_file_panel = DandiFilePanel(
            styles=self.styles,
            verdict_cache=PhotometryVerdictCache(
                bundled_path=BUNDLED_VERDICT_CACHE_PATH if self.use_bundled_dandi_cache else None
            ),
        )
        # Hidden by default; shown when source_mode == "dandi"
        self.dandi_file_panel.panel.visible = False

        self.timeForLightsTurnOn = pn.widgets.IntInput(
            name="Eliminate First Few Seconds (s)",
            value=1,
            width=320,
            description="Seconds dropped from the start of every recording, discarding the bright transient from when the LED first turns on. Applies to every session in the batch; to cut deeper into one recording, mark its opening as an artifact period instead.",
        )

        self.isosbestic_control = pn.widgets.Select(
            name="Isosbestic Control Channel?",
            value=True,
            options=[True, False],
            width=310,
            description="Whether the recording includes an isosbestic control channel. When False, GuPPy fits an exponential decay to the signal itself and uses that as a stand-in control, which removes the photobleaching trend but not motion artifacts.",
        )

        self.control_fit_method = pn.widgets.Select(
            name="Control Channel Fitting Method",
            options=["IRWLS", "OLS"],
            value="IRWLS",
            width=310,
            description="How the control channel is rescaled onto the signal before subtraction. IRWLS down-weights outlier samples so transients do not distort the fit; OLS is a plain least-squares fit.",
        )

        self.pair_timestamps_channel = pn.widgets.Select(
            name="Timestamps for Each Control/Signal Pair",
            options={"Signal": "signal", "Control": "control"},
            value="signal",
            width=310,
            description="Which channel's sample times a control/signal pair is analyzed on, for systems that sample the two channels at different moments. 'signal' keeps the signal's own sample times; 'control' puts the pair on the control's, which reproduces Neurophotometrics results from GuPPy 1.3.0. The longer channel is trimmed to the length of the shorter.",
        )

        self.control_fit_window_mode = pn.widgets.Select(
            name="Control Fit Window",
            options={"Full Trace": "full trace", "Baseline Epoch": "baseline epoch"},
            value="full trace",
            width=310,
            description="Which part of the recording the fit is estimated from. 'full trace' uses the whole recording; 'baseline epoch' uses only the window set beside it and applies those coefficients throughout, for sessions where a sustained step change such as a drug injection would otherwise distort the fit.",
        )
        self.control_fit_window_strt = pn.widgets.IntInput(
            name="Control Fit Window Start Time (s)",
            value=0,
            width=310,
            description="Start of the baseline epoch the fit is estimated from, in seconds. Must be less than the end and fall inside the recording. Ignored when the fit window is 'full trace'.",
        )
        self.control_fit_window_end = pn.widgets.IntInput(
            name="Control Fit Window End Time (s)",
            value=0,
            width=310,
            description="End of the baseline epoch the fit is estimated from, in seconds. Must be greater than the start and fall inside the recording. Ignored when the fit window is 'full trace'.",
        )

        self.photobleaching_detrend = pn.widgets.Select(
            name="Photobleaching Detrend?",
            value=False,
            options=[True, False],
            width=310,
            description="Adds an exponential decay term to the control fit, removing the residual photobleaching the control channel does not see. Useful for long recordings. Requires an isosbestic control channel and the OLS fitting method.",
        )

        self.numberOfCores = pn.widgets.IntInput(
            name="Number of Cores",
            value=2,
            width=150,
            description="Number of CPU workers used for the per-channel steps. Keep it at or below the number of cores in your machine; setting it higher does not help.",
        )

        self.combine_data = pn.widgets.Select(
            name="Combine Data?",
            value=False,
            options=[True, False],
            width=150,
            description="Set to True when one recording session was written as two separate data files; the matching channels are concatenated into a single trace before preprocessing.",
        )

        self.same_root_checkbox = pn.widgets.Checkbox(
            name=SAME_ROOT_LABEL,
            value=False,
            width=620,
        )
        self.same_root_note = pn.pane.Markdown(
            "Ticking this writes each run inside the session folder it came from, which keeps a "
            "session self-contained but means GuPPy writes into your raw data. Leaving it clear "
            "keeps raw and derived data apart, which is recommended.",
            sizing_mode="stretch_width",
        )
        self.output_location_header = pn.pane.Markdown(
            "**Output Root Folder.** Pick the folder the mirrored output tree is written into. "
            "A session's runs land in `<output root>/<session path under the input root>/"
            "output_<run name>`, so nothing is written into your session folders.",
            sizing_mode="stretch_width",
        )
        self.output_root_selector = pn.widgets.FileSelector(
            self.folder_path,
            root_directory=browser_root(path=self.folder_path),
            name="Output Root Folder",
            sizing_mode="stretch_width",
        )

        self.outputs_selector_header = pn.pane.Markdown(
            "**Existing Runs (Steps 2–5).** Pick at least one existing output directory per "
            "selected session. Naming a run below selects it in every session that has it; the "
            "tree underneath shows the result and can be adjusted session by session. To create "
            "a new run, use the Label Stores page in Step 1.",
            sizing_mode="stretch_width",
        )
        self.run_names_for_all_sessions = pn.widgets.MultiChoice(
            name="Run Names for All Sessions",
            value=[],
            options=[],
            placeholder="Select runs by name across all sessions",
            width=620,
        )
        self.outputs_selector = pn.widgets.FileSelector(
            self.folder_path,
            root_directory=browser_root(path=self.folder_path),
            file_pattern="*output_*",
            name="Existing Runs (Steps 2–5)",
            sizing_mode="stretch_width",
        )

        self.computePsth = pn.widgets.Select(
            name="Z-Score and/or \u0394F/F (PSTH)",
            options={"Z-Score": "z_score", "\u0394F/F": "dff", "Both": "Both"},
            width=320,
            description="Which metric Step 4 aligns events on. 'Both' writes a complete set of PSTH outputs for each metric.",
        )

        self.transients = pn.widgets.Select(
            name="Z-Score and/or \u0394F/F (Transients)",
            options={"Z-Score": "z_score", "\u0394F/F": "dff", "Both": "Both"},
            width=320,
            description="Which metric the transient detector runs on. 'Both' runs it on each metric in turn.",
        )

        self.transient_detection_method = pn.widgets.Select(
            name="Transient Detection Method",
            options={"MAD Threshold": "MAD threshold", "Minimum Rise": "minimum rise"},
            value="MAD threshold",
            width=320,
            description="How a peak qualifies as a transient. 'MAD threshold' counts peaks whose height above the local median exceeds a multiple of the local noise, re-estimated in each moving window. 'minimum rise' counts peaks that rise more than a fixed amount above the local minimum just before them.",
        )

        self.transient_minimum_rise = pn.widgets.FloatInput(
            name="Minimum Rise",
            value=2.0,
            step=0.5,
            width=200,
            description="Smallest rise above the preceding local minimum that counts as a transient, in the units of the metric the detector runs on: % \u0394F/F for \u0394F/F, z-score units for Z-Score. Ignored when the detection method is MAD Threshold.",
        )

        self.moving_wd = pn.widgets.IntInput(
            name="Moving Window for Transient Detection (s)",
            value=15,
            width=380,
            description="Width of the moving window transients are detected in, in seconds. Ignored when the detection method is 'minimum rise'.",
        )

        self.highAmpFilt = pn.widgets.IntInput(
            name="HAFT",
            value=2,
            width=150,
            description="High-amplitude filtering threshold. Events greater than this many MADs above the median are filtered out before transients are detected. Ignored when the detection method is 'minimum rise'.",
        )

        self.transientsThresh = pn.widgets.IntInput(
            name="TD Thresh",
            value=3,
            width=160,
            description="Transient detection threshold. Peaks with local maxima greater than this many MADs above the median of the filtered trace are detected as transients. Ignored when the detection method is 'minimum rise'.",
        )

        self.computeBinnedMetrics = pn.widgets.Select(
            name="Compute Binned Metrics?",
            options=[True, False],
            value=False,
            width=250,
            description="Divides the session into equal time bins and reports the mean z-score, mean dF/F and transient count in each. Useful for correlating the signal against a behavioral measure scored at a fixed cadence.",
        )

        self.binnedMetricsWidth = pn.widgets.IntInput(
            name="Bin Width (s)",
            value=120,
            width=170,
            description="Width of those bins in seconds. The last bin is kept even when the session does not divide evenly, so it may be shorter than the rest.",
        )

        self.moving_avg_filter = pn.widgets.IntInput(
            name="Window for Moving Average Filter",
            value=100,
            width=320,
            description="Width of the moving-average smoothing kernel applied to the control and signal traces, in samples rather than seconds. The default suits recordings around 1 kHz; lower it proportionally for slower acquisition rates.",
        )

        self.z_score_computation = pn.widgets.Select(
            name="Z-Score Computation Method",
            options={
                "Standard Z-Score": "standard z-score",
                "Baseline Z-Score": "baseline z-score",
                "Modified Z-Score": "modified z-score",
            },
            value="standard z-score",
            width=260,
            description="How each trace is normalized. The z-score explainer in the documentation covers what the three methods do and which one suits which recording.",
        )

        self.baseline_wd_strt = pn.widgets.IntInput(
            name="Baseline Window Start Time (s)",
            value=0,
            width=290,
            description="Start of the epoch the baseline z-score method normalizes against, in seconds. Leave at 0 for the other two methods. Must be less than the end and fall inside the recording.",
        )
        self.baseline_wd_end = pn.widgets.IntInput(
            name="Baseline Window End Time (s)",
            value=0,
            width=280,
            description="End of the epoch the baseline z-score method normalizes against, in seconds. Leave at 0 for the other two methods. Must be greater than the start and fall inside the recording.",
        )

        self.nSecPrev = pn.widgets.IntInput(
            name="Seconds Before 0",
            value=-10,
            width=190,
            description="Start of the peri-event window, in seconds relative to each event timestamp. Negative values reach back before the event, so the default of -10 opens the window 10 seconds before it; a positive value would start the window after the event instead.",
        )

        self.nSecPost = pn.widgets.IntInput(
            name="Seconds After 0",
            value=20,
            width=180,
            description="End of the peri-event window, in seconds relative to each event timestamp.",
        )

        self.computeCorr = pn.widgets.Select(
            name="Compute Cross-Correlation?",
            options=[True, False],
            value=False,
            width=260,
            description="Cross-correlates the PSTHs of two distinct signal recording sites, for detecting coordinated activity between areas. Requires at least two signal recording sites.",
        )

        self.computePsthSignificance = pn.widgets.Select(
            name="Compute PSTH Significance?",
            options=[True, False],
            value=False,
            width=270,
            description="Whether bootstrap confidence intervals and the comparison tests below are computed for each PSTH.",
        )

        self.psthSignificanceAlpha = pn.widgets.FloatInput(
            name="Significance Level (\u03b1)",
            value=0.05,
            step=0.01,
            width=280,
            description="The two-sided threshold the confidence interval is computed at. 0.05 gives a 95% interval.",
        )

        self.psthBootstrapResamples = pn.widgets.IntInput(
            name="Bootstrap Resamples",
            value=1000,
            step=100,
            width=210,
            description="How many times the trials are resampled to build each interval. More resamples means less run-to-run variation and a longer run.",
        )

        self.useTransientsAsEvents = pn.widgets.Select(
            name="Use Transients as Events?",
            options=[True, False],
            value=False,
            width=260,
            description="Uses each recording site's detected transients as its own event timestamps, for spontaneous activity with no external event TTLs. The PSTH, peak and area are then computed against them exactly as against a TTL train.",
        )

        self.timeInterval = pn.widgets.IntInput(
            name="Time Interval (s)",
            value=2,
            width=150,
            description="Minimum spacing between accepted event timestamps, in seconds. When two timestamps fall closer than this the second is dropped, so bursts do not produce double-counted overlapping windows.",
        )

        self.use_time_or_trials = pn.widgets.Select(
            name="Bin PSTH Trials By",
            options={"Time (min)": "Time (min)", "Number of Trials": "# of trials"},
            value="Time (min)",
            width=180,
            description="Whether PSTH trials are binned by elapsed time or by trial count.",
        )

        self.bin_psth_trials = pn.widgets.IntInput(
            name="Bin Size (min or Trials)",
            value=0,
            width=330,
            description="Size of each bin, in the unit chosen beside it. Set to 0 to leave the trials unbinned.",
        )

        self.baselineCorrectionStart = pn.widgets.IntInput(
            name="Baseline Correction Start Time (s)",
            value=-5,
            width=280,
            description="Start of the window each trial is baselined against, in seconds relative to the event. Set both bounds to 0 to skip baseline correction. Must lie inside the PSTH window.",
        )

        self.baselineCorrectionEnd = pn.widgets.IntInput(
            name="Baseline Correction End Time (s)",
            value=0,
            width=280,
            description="End of the window each trial is baselined against, in seconds relative to the event. Set both bounds to 0 to skip baseline correction. Must lie inside the PSTH window.",
        )

        self.zscore_param_wd = _titled_box(
            title="Z-Score Normalization",
            read_by="Step 3",
            contents=[self.z_score_computation, self.baseline_wd_strt, self.baseline_wd_end],
        )

        self.psth_param_wd = _titled_box(
            title="PSTH Computation",
            read_by="Step 4 and Group Analysis",
            contents=[
                self.computePsth,
                self.nSecPrev,
                self.nSecPost,
                self.computeCorr,
                self.timeInterval,
                self.use_time_or_trials,
                self.bin_psth_trials,
                self.baselineCorrectionStart,
                self.baselineCorrectionEnd,
            ],
        )

        self.start_end_point_df = pd.DataFrame(
            {
                "Peak Start time": [-5, 0, 5, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
                "Peak End time": [0, 3, 10, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
            }
        )

        self.df_widget = pn.widgets.Tabulator(
            self.start_end_point_df,
            name="DataFrame",
            show_index=False,
            widths=280,
            titles={"Peak Start time": "Peak Start Time (s)", "Peak End time": "Peak End Time (s)"},
        )

        self.auc_units = pn.widgets.Select(
            name="AUC Units",
            options={"Samples": "samples", "Seconds": "seconds"},
            value="samples",
            width=260,
            description="'seconds' reports the area in z-score (or dF/F) times seconds, the unit commonly reported in the literature. 'samples' integrates with one-sample spacing instead, so the area also scales with the recording's sampling rate.",
        )

        self.peak_param_wd = _titled_box(
            title="Peak and AUC Measurement",
            read_by="Step 4",
            contents=[
                pn.Column(
                    _table_heading(
                        label="Peak and Area Windows",
                        description=(
                            "Each row is one window that peak amplitude and area are measured over, in "
                            "seconds relative to the event. Every window must lie inside the PSTH window. "
                            "The table commits an edit only once you click another cell."
                        ),
                        width=260,
                    ),
                    self.df_widget,
                ),
                self.auc_units,
            ],
        )

        # One blank row to start, grown by the Add button rather than a fixed block of
        # slots: the number of worthwhile pairs scales with the square of the event count,
        # so any fixed size is both too many rows to look at and too few to hold.
        self.comparison_df = _blank_comparison_rows(1)

        self.comparison_df_widget = pn.widgets.Tabulator(
            self.comparison_df,
            name="Comparisons",
            show_index=False,
            widths=250,
            buttons={"remove": '<div title="Remove this comparison">\u2715</div>'},
        )
        self.comparison_df_widget.on_click(self._remove_comparison_row, column="remove")

        self.add_comparison_button = pn.widgets.Button(
            name="+ Add Comparison", button_type="default", width=180, align="start"
        )
        self.add_comparison_button.on_click(self._add_comparison_row)

        self.significance_param_wd = _titled_box(
            title="Significance Testing",
            read_by="Step 4, Group Analysis and Step 5",
            contents=[
                self.group_by,
                self.unit_of_analysis,
                self.computePsthSignificance,
                self.psthSignificanceAlpha,
                self.psthBootstrapResamples,
                pn.Column(
                    _table_heading(
                        label="Event Comparisons",
                        description=(
                            "Each row names a pair of events to compare against each other, for example "
                            "rewarded versus unrewarded nose pokes. Every event is tested against zero "
                            "automatically, so leave this blank to run only those tests. Each pair is "
                            "compared within every recording site and metric, using the labels assigned in "
                            "Step 1. Comparisons run inside one output folder: in a session run folder the "
                            "trials are resampled, in a group folder its units of analysis are."
                        ),
                        width=200,
                    ),
                    self.comparison_df_widget,
                    self.add_comparison_button,
                ),
            ],
        )

        self.execution_param_wd = _titled_box(
            title="Parallel Execution",
            read_by="Steps 2 and 4 and Group Analysis",
            contents=[self.numberOfCores],
        )

        self.control_fit_param_wd = _titled_box(
            title="Control Channel Fitting",
            read_by="Step 3",
            contents=[
                self.isosbestic_control,
                self.control_fit_method,
                self.photobleaching_detrend,
                self.control_fit_window_mode,
                self.control_fit_window_strt,
                self.control_fit_window_end,
                self.pair_timestamps_channel,
            ],
        )

        self.filtering_param_wd = _titled_box(
            title="Signal Filtering",
            read_by="Step 3 and Group Analysis",
            contents=[self.timeForLightsTurnOn, self.moving_avg_filter],
        )

        self.transients_param_wd = _titled_box(
            title="Transient Detection",
            read_by="Steps 4 and 5 and Group Analysis",
            contents=[
                self.transients,
                self.useTransientsAsEvents,
                self.transient_detection_method,
                self.transient_minimum_rise,
                self.moving_wd,
                self.highAmpFilt,
                self.transientsThresh,
            ],
        )

        self.binned_metrics_param_wd = _titled_box(
            title="Metric Binning",
            read_by="Step 4",
            contents=[self.computeBinnedMetrics, self.binnedMetricsWidth],
        )

        # One column, ordered by the step that reads each section, so the card reads
        # straight down rather than leaving the reader to guess a column order.
        self.individual_parameters = pn.Column(
            self.execution_param_wd,
            self.control_fit_param_wd,
            self.filtering_param_wd,
            self.zscore_param_wd,
            self.psth_param_wd,
            self.peak_param_wd,
            self.transients_param_wd,
            self.binned_metrics_param_wd,
            self.significance_param_wd,
        )

        self.input_folder_selection_widget = pn.Column(
            self.source_mode,
            self.session_selector_header,
            self.load_selection_row,
            self.files_1,
            self.save_selection_row,
            self.dandi_file_panel.panel,
            self.combine_data,
        )
        self.root_folder_selection_widget = pn.Column(
            self.root_folder_selection_header,
            self.input_root_header,
            self.input_root_selector,
            pn.layout.Divider(),
            self.output_location_header,
            self.same_root_checkbox,
            self.same_root_note,
            self.output_root_selector,
        )
        self.root_folder_selection = pn.Card(
            self.root_folder_selection_widget,
            title="Root Folder Selection",
            styles=self.styles,
            sizing_mode="stretch_width",
        )

        self.input_folder_selection = pn.Card(
            self.input_folder_selection_widget,
            title="Input Folder Selection",
            styles=self.styles,
            sizing_mode="stretch_width",
        )

        self.output_folder_selection_widget = pn.Column(
            self.outputs_selector_header,
            self.run_names_for_all_sessions,
            self.outputs_selector,
        )
        self.output_folder_selection = pn.Card(
            self.output_folder_selection_widget,
            title="Output Folder Selection",
            styles=self.styles,
            sizing_mode="stretch_width",
            collapsed=True,
        )

        # Not remembered across launches: a mode that quietly ignores the card would surprise
        # whoever opens GuPPy next.
        self.parameter_mode = pn.widgets.RadioButtonGroup(
            name="Parameter Source",
            options={"Live From Card": LIVE_MODE, "Assign to Runs": ASSIGN_MODE, "Run From Assignments": ASSIGNED_MODE},
            value=LIVE_MODE,
            sizing_mode="stretch_width",
            stylesheets=[
                tile_toggle_stylesheet(tiles=[LIVE_PARAMETERS_TILE, ASSIGN_PARAMETERS_TILE, ASSIGNED_PARAMETERS_TILE])
            ],
        )

        self.load_assignment_file = pn.widgets.FileInput(accept=".json", width=320)
        self.load_assignment_file.param.watch(self._load_parameters_from_file, "value")
        self.assign_button = pn.widgets.Button(
            name="Assign to Selected Runs",
            button_type="primary",
            icon="device-floppy",
            width=220,
            description="Saves the values on this card as the parameters of every run selected under Output Folder Selection.",
        )
        self.assign_button.on_click(self._assign_to_selected_runs)
        self.unassign_button = pn.widgets.Button(
            name="Unassign Selected Runs",
            button_type="primary",
            button_style="outline",
            icon="trash",
            width=220,
            description="Removes the assigned parameters from every run selected under Output Folder Selection.",
        )
        self.unassign_button.on_click(self._unassign_selected_runs)
        self.assign_controls = pn.Column(
            pn.pane.Markdown(
                "Set the values below, select runs under Output Folder Selection, and press Assign to "
                "Selected Runs. Repeat for each set of runs. The steps are turned off while you assign; "
                "switch to Run From Assignments to run them.",
                sizing_mode="stretch_width",
                css_classes=["small"],
            ),
            pn.Row(
                pn.pane.Markdown(
                    "Start from saved parameters: load any `GuPPyAssignedParameters.json` or "
                    "`GuPPyParamtersUsed.json` on disk.",
                    css_classes=["small"],
                    sizing_mode="stretch_width",
                ),
                self.load_assignment_file,
                sizing_mode="stretch_width",
                styles={"align-items": "center"},
            ),
            pn.Row(self.assign_button, self.unassign_button),
            sizing_mode="stretch_width",
            visible=False,
        )

        self.assignments_summary = pn.pane.Markdown(
            sizing_mode="stretch_width", styles={"margin-top": "0"}, css_classes=["small"]
        )
        self.runs_table = pn.pane.HTML(sizing_mode="stretch_width")
        self.all_parameters_table = pn.pane.HTML(sizing_mode="stretch_width")
        self.all_parameters_view = pn.WidgetBox(
            pn.pane.Markdown("### All Parameters", sizing_mode="stretch_width", styles={"margin-bottom": "0"}),
            pn.pane.Markdown(
                "Highlighted values differ between sets.",
                sizing_mode="stretch_width",
                styles={"margin-top": "0"},
                css_classes=["small"],
            ),
            self.all_parameters_table,
            sizing_mode="stretch_width",
            styles=SECTION_STYLES,
        )
        self.assignments_view = pn.Column(
            pn.WidgetBox(
                pn.pane.Markdown("### Runs", sizing_mode="stretch_width", styles={"margin-bottom": "0"}),
                self.assignments_summary,
                self.runs_table,
                sizing_mode="stretch_width",
                styles=SECTION_STYLES,
            ),
            self.all_parameters_view,
            sizing_mode="stretch_width",
            visible=False,
        )
        self.parameter_source_param_wd = pn.WidgetBox(
            pn.pane.Markdown("### Parameter Source", sizing_mode="stretch_width", styles={"margin-bottom": "0"}),
            pn.pane.Markdown(
                "Read by Steps 2 to 5", sizing_mode="stretch_width", styles={"margin-top": "0"}, css_classes=["small"]
            ),
            self.parameter_mode,
            self.assign_controls,
            sizing_mode="stretch_width",
            styles=SECTION_STYLES,
        )

        self.widget = pn.Column(self.parameter_source_param_wd, self.assignments_view, self.individual_parameters)
        self.individual = pn.Card(
            self.widget, title="Parameter Selection", styles=self.styles, sizing_mode="stretch_width", collapsed=True
        )

    def _on_source_mode_change(self, event: object) -> None:
        is_dandi = event.new == "dandi"
        self.files_1.visible = not is_dandi
        self.load_selection_row.visible = not is_dandi
        self.save_selection_row.visible = not is_dandi
        # The header describes the browser it sits above, down to the input root the
        # sessions have to sit under, neither of which DANDI mode has.
        self.session_selector_header.visible = not is_dandi
        self.dandi_file_panel.panel.visible = is_dandi
        if is_dandi:
            # The catalog runs its default search the first time it is looked at, so that a
            # local-mode session never reaches the archive.
            self.dandi_file_panel.open_catalog()
        # Stash before re-pointing the roots, which re-reads the runs on disk and would
        # otherwise clear the outgoing mode's selection before it was put away.
        self._run_selection_by_source_mode[event.old] = (
            list(self.outputs_selector.value or []),
            list(self.run_names_for_all_sessions.value),
        )
        # The source decides which sessions the runs tree lists, so it is re-read like a move of the outputs.
        self._on_output_location_changed()
        run_folders, run_names = self._run_selection_by_source_mode.get(event.new, ([], []))
        self._restore_run_selection(run_folders=run_folders, run_names=run_names)

    @property
    def _chosen_input_root_folder(self) -> str | None:
        """Return the input root folder as picked in the Root Folder Selection card.

        Returns
        -------
        str or None
            The chosen folder, or ``None`` while nothing has been chosen yet.
        """
        selected = list(self.input_root_selector.value or [])
        return str(selected[0]) if selected else None

    @property
    def input_root_folder(self) -> str | None:
        """Return the folder the session folders are selected under.

        A DANDI session has no local input to be selected under, so DANDI mode names the
        output root folder here: the session folders are synthesized inside it, which is
        the mirror's degenerate case where a session's runs sit in the session folder.

        Returns
        -------
        str or None
            The chosen input root folder, the output root folder in DANDI mode, or
            ``None`` while the relevant one has not been chosen.
        """
        if self.source_mode.value == "dandi":
            return self.output_root_folder
        return self._chosen_input_root_folder

    @property
    def output_root_folder(self) -> str | None:
        """Return the folder the mirrored output tree is written into.

        Returns
        -------
        str or None
            The input root folder when the two are set to match, the chosen folder
            otherwise, or ``None`` while nothing has been chosen yet.
        """
        # Read the picked folder rather than `input_root_folder`, which names this
        # property back in DANDI mode.
        if self.same_root_checkbox.value:
            return self._chosen_input_root_folder
        selected = list(self.output_root_selector.value or [])
        return str(selected[0]) if selected else None

    def _on_input_root_folder_changed(self, event: object = None) -> None:
        """Start the session browser inside the newly chosen input root folder."""
        input_root = self.input_root_folder
        if input_root:
            # Set root_directory before directory, since FileSelector._dir_change reverts a
            # directory outside the current root (on Windows, one on another drive).
            self.files_1.root_directory = input_root
            self.files_1.directory = input_root
            # Moving `directory` alone leaves the browser's own `_cwd` and listing where they
            # were, so the new root would not appear until something else re-enumerated it.
            self.files_1._update_files()
        self._on_output_location_changed()

    def _smart_select(self, event: object = None) -> None:
        """Add the session folders inside the folders highlighted in File Browser to Selected files.

        A highlighted folder with no session folders inside it is added as it is, as the arrow
        button would.
        """
        browser = self.files_1._selector
        highlighted = [browser._items[label] for label in browser._selections[False] if browser._items[label] != ".."]
        if not highlighted:
            self._notify("error", "Highlight the folders to search in File Browser first.")
            return

        pattern = self.smart_select_filter.value.strip().lower()
        if pattern and not any(character in pattern for character in "*?["):
            pattern = f"*{pattern}*"

        added = []
        for search_folder in highlighted:
            found = find_session_folders(folder_path=search_folder)
            if not found:
                added.append(search_folder)
                continue
            if pattern:
                found = [
                    session
                    for session in found
                    if fnmatchcase(
                        Path(session_relative_path(session_path=session, input_root_folder=self.input_root_folder))
                        .as_posix()
                        .lower(),
                        pattern,
                    )
                ]
            added.extend(found)

        already_selected = list(self.files_1.value or [])
        self.files_1.value = sorted(set(already_selected) | set(added))
        # Highlighting a single folder types it into the Directory box, and re-listing would
        # then open it; point the box back at the folder being browsed first.
        self.files_1._directory.value = self.files_1._cwd
        # Assigning value alone leaves both panes showing the old lists.
        self.files_1._update_files()
        newly_added = len(self.files_1.value) - len(already_selected)
        self._notify("info", f"Added {newly_added} session folders; {len(self.files_1.value)} selected.")

    def _clear_selection(self, event: object = None) -> None:
        """Empty Selected files."""
        self.files_1.value = []
        self.files_1._directory.value = self.files_1._cwd
        self.files_1._update_files()

    def _refresh_saved_selections(self) -> None:
        """List the selections saved in the current output root folder."""
        output_root_folder = self.output_root_folder
        names = input_folder_selection_names(output_root_folder=output_root_folder) if output_root_folder else []
        self.saved_selection.options = names
        # Select leaves its value unset when options arrive after construction, which shows a blank dropdown.
        if self.saved_selection.value not in names:
            self.saved_selection.value = names[0] if names else None

    def _save_selection(self, event: object = None) -> None:
        """Save the session folders in Selected files under the typed name."""
        output_root_folder = self.output_root_folder
        input_root_folder = self.input_root_folder
        if output_root_folder is None or input_root_folder is None:
            self._notify("error", "Pick the input and output root folders before saving a selection.")
            return
        try:
            saved_path = save_input_folder_selection(
                output_root_folder=output_root_folder,
                input_root_folder=input_root_folder,
                name=self.selection_name.value,
                session_folders=list(self.files_1.value or []),
            )
        except ValueError as error:
            self._notify("error", str(error))
            return
        self._refresh_saved_selections()
        self.saved_selection.value = Path(saved_path).stem
        self._notify("info", f"Saved {len(self.files_1.value)} session folders to {saved_path}.")

    def _load_selection(self, event: object = None) -> None:
        """Replace Selected files with the chosen saved selection."""
        name = self.saved_selection.value
        if not name:
            self._notify(
                "error",
                "No saved selection is chosen. Save one first with Save Selection, or pick one from Saved Selection.",
            )
            return
        try:
            session_folders = load_input_folder_selection(
                output_root_folder=self.output_root_folder,
                input_root_folder=self.input_root_folder,
                name=name,
            )
        except ValueError as error:
            self._notify("error", str(error))
            return
        self.files_1.value = session_folders
        # Assigning value alone leaves the Selected files pane showing the old list.
        self.files_1._update_files()
        # Saving again after adjusting the loaded sessions updates this selection.
        self.selection_name.value = name
        self._notify("info", f"Loaded {len(session_folders)} session folders from selection {name!r}.")

    def _session_by_run_folder(self) -> dict[str, str]:
        """Map each run folder on disk back to the selected session it belongs to."""
        output_root_folder = self.output_root_folder
        input_root_folder = self.input_root_folder
        return {
            str(Path(run_folder)): session
            for session in self._sessions_for_run_selection()
            for run_folder in discover_run_folders(
                session, output_root_folder=output_root_folder, input_root_folder=input_root_folder
            )
        }

    def run_folders_by_session(self) -> dict[str, list[str]]:
        """Return the run folders on disk of each selected session the roots can place.

        Returns
        -------
        dict of str to list of str
            Each session folder's run folders, sorted by run name, in selection order; a
            session with no runs yet maps to an empty list.
        """
        output_root_folder = self.output_root_folder
        input_root_folder = self.input_root_folder
        return {
            session: discover_run_folders(
                session, output_root_folder=output_root_folder, input_root_folder=input_root_folder
            )
            for session in self._sessions_for_run_selection()
        }

    def _collect_selected_runs(self) -> dict[str, list[str]]:
        """Group the FileSelector's selected output dirs by the session they belong to.

        Raises
        ------
        ValueError
            If a group output directory was selected as an individual run, or if a
            selected run folder belongs to no selected session.
        """
        session_by_run_folder = self._session_by_run_folder()
        grouped: dict[str, list[str]] = {}
        for path in self.outputs_selector.value or []:
            _reject_group_folder_selected_as_run(path=path)
            session = session_by_run_folder.get(str(Path(path)))
            if session is None:
                raise ValueError(
                    f"Output directory {path!r} does not belong to any selected session. Select the "
                    "session it was written for in the Input Folder Selection card, or check that "
                    "the root folders point at the folder holding it."
                )
            grouped.setdefault(session, []).append(parse_run_name(path))
        return grouped

    def validate_selected_runs_for_consumers(self) -> None:
        """Ensure every selected session that has output dirs on disk also has at least one selected.

        Run this from the click handlers for steps 2–5 (which consume existing run
        folders). Skips sessions with no runs yet — those are typically pre-step-1
        states — and sessions the roots cannot place, which ``getInputParameters``
        reports with a message naming the missing root.
        """
        for session in self.files_1.value or []:
            _reject_group_folder_selected_as_run(path=session)
        grouped = self._collect_selected_runs()
        output_root_folder = self.output_root_folder
        input_root_folder = self.input_root_folder
        missing = [
            session
            for session in self._sessions_for_run_selection()
            if discover_run_folders(session, output_root_folder=output_root_folder, input_root_folder=input_root_folder)
            and not grouped.get(session)
        ]
        if missing:
            relative_missing = [
                session_relative_path(session_path=session, input_root_folder=input_root_folder) for session in missing
            ]
            raise ValueError(
                f"No output directory selected for session(s) {summarize_folders(folders=relative_missing)}. "
                "Open the Output Folder Selection panel and pick at least one run "
                "directory per selected session."
            )
        self._warn_about_legacy_run_folders()

    def _warn_about_legacy_run_folders(self) -> None:
        """Warn once when a selection turns up runs named the pre-2.0.0-beta4 way."""
        input_root_folder = self.input_root_folder
        output_root_folder = self.output_root_folder
        if input_root_folder is None or output_root_folder is None:
            return
        legacy = [
            run_folder
            for session in (self.files_1.value or [])
            if session_is_under_input_root(session_path=session, input_root_folder=input_root_folder)
            for run_folder in legacy_run_folders(
                discover_run_folders(
                    session, output_root_folder=output_root_folder, input_root_folder=input_root_folder
                )
            )
        ]
        if legacy:
            # Angle brackets are stripped as HTML tags in a Panel notification, so the naming
            # conventions are shown by example rather than as placeholders.
            self._notify(
                "warning",
                f"Found {len(legacy)} run folder(s) with the old name, such as "
                f"{Path(legacy[0]).name}. GuPPy still reads these, but only creates the newer "
                f"name (output_1). Support for reading the old name will be removed in a "
                f"future release.",
            )

    def _prospective_sessions(self) -> list[str]:
        """Return the session directories the form is pointed at, created or not."""
        if self.source_mode.value == "dandi":
            return self._prospective_dandi_sessions()
        return list(self.files_1.value or [])

    def _sessions_for_run_selection(self) -> list[str]:
        """Return the existing session directories whose runs steps 2-5 will read.

        A session the form cannot place in the output tree yet — because no input root folder has
        been chosen, or because it sits outside the one that has — contributes no runs to
        browse. ``getInputParameters`` is what reports it, when an analysis is started.
        """
        input_root_folder = self.input_root_folder
        if input_root_folder is None or self.output_root_folder is None:
            # Without both roots there is nowhere for a run to be, so there is nothing to list.
            return []
        sessions = [session for session in self._prospective_sessions() if Path(session).is_dir()]
        return [
            session
            for session in sessions
            if session_is_under_input_root(session_path=session, input_root_folder=input_root_folder)
        ]

    def _run_names_for_sessions(self, sessions: list[str]) -> list[str]:
        """Return every run name present in at least one of ``sessions``, in run-name order.

        A name need not exist in every session to be offered: applying it selects the runs
        that do exist and leaves the remaining sessions to the folder tree.
        """
        output_root_folder = self.output_root_folder
        input_root_folder = self.input_root_folder
        run_names = []
        for session in sessions:
            for directory in discover_run_folders(
                session, output_root_folder=output_root_folder, input_root_folder=input_root_folder
            ):
                run_name = parse_run_name(directory)
                if run_name not in run_names:
                    run_names.append(run_name)
        return run_names

    def _apply_selected_run_folders(self, run_folders: list[str]) -> None:
        """Write ``run_folders`` into the outputs FileSelector as its selection.

        Setting ``value`` updates the parameter but not the widget's "Selected files" pane;
        ``_update_files`` re-enumerates so programmatic picks appear there — including runs
        outside the directory currently shown, which it lists by their relative path.
        """
        deduplicated = list(dict.fromkeys(run_folders))
        if deduplicated != list(self.outputs_selector.value or []):
            self.outputs_selector.value = deduplicated
        self.outputs_selector._update_files()

    def _retarget_outputs_selector(self, sessions: list[str]) -> None:
        """Root the existing-runs FileSelector so all selected sessions' run dirs are reachable.

        - An output root folder holds the mirrored tree for every session, so it is both
          root and starting directory. The cases below are the inside-the-session layout,
          where each session holds its own runs:
        - Zero sessions: fall back to the form's starting directory.
        - One session: root and starting directory both set to that session so its `_output_*`
          children show directly (no extra click).
        - Multiple sessions: root set to their common parent so every session is navigable;
          starting directory set to the first session so the user lands on one session's
          outputs and can navigate up to switch between sessions.
        - DANDI mode: root set to the chosen output root, which holds every mirrored session.
        """
        output_root_folder = self.output_root_folder
        if output_root_folder is not None:
            root_target = output_root_folder
            directory_target = output_root_folder
        elif not sessions:
            root_target = self.folder_path
            directory_target = self.folder_path
        elif len(sessions) == 1:
            root_target = sessions[0]
            directory_target = sessions[0]
        else:
            root_target = os.path.commonpath(sessions)
            directory_target = sessions[0]
        # Set root_directory before directory, since FileSelector._dir_change reverts a directory
        # outside the current root (on Windows, one on another drive).
        self.outputs_selector.root_directory = root_target
        self.outputs_selector.directory = directory_target
        # Sync the FileSelector's internal _cwd and re-enumerate. Without this, _cwd remains
        # at the construction-time path; clicking a sub-dir uses the stale _cwd to compute
        # the navigated path, that path doesn't exist, and the FileSelector silently snaps
        # back to the stale _cwd — visible to the user as "selection resets the directory".
        self.outputs_selector._update_files()

    def _refresh_run_name_options(self, sessions: list[str]) -> None:
        """Re-read the run names on disk into the bulk picker, dropping any that no longer exist."""
        run_names = self._run_names_for_sessions(sessions)
        self.run_names_for_all_sessions.options = run_names
        surviving = [run_name for run_name in self.run_names_for_all_sessions.value if run_name in run_names]
        if surviving != list(self.run_names_for_all_sessions.value):
            # A name drops out only when the sessions holding it are gone, so the paths it
            # would deselect have already left the selection with them.
            self._suppressing_run_name_propagation = True
            self.run_names_for_all_sessions.value = surviving
            self._suppressing_run_name_propagation = False

    def _on_sessions_changed(self, event: object = None) -> None:
        """Retarget the folder tree and carry the run selection across a change of sessions.

        Sessions that survive the change keep the runs already picked for them, so dropping
        one session does not discard the choices made for the others. A session new to the
        selection starts out with the runs the bulk picker currently names.
        """
        sessions = self._sessions_for_run_selection()
        new_sessions = [session for session in sessions if session not in self._sessions_in_run_selection]
        self._sessions_in_run_selection = sessions
        self._retarget_outputs_selector(sessions)

        session_by_run_folder = self._session_by_run_folder()
        selected = [path for path in (self.outputs_selector.value or []) if str(Path(path)) in session_by_run_folder]
        selected += self._run_folders_on_disk(sessions=new_sessions, run_names=self.run_names_for_all_sessions.value)
        self._apply_selected_run_folders(selected)
        self._refresh_run_name_options(sessions)
        self.refresh_groups()

    def _restore_run_selection(self, *, run_folders: list[str], run_names: list[str]) -> None:
        """Point the card at the current source mode's sessions and put back its stashed selection."""
        sessions = self._sessions_for_run_selection()
        self._sessions_in_run_selection = sessions
        self._retarget_outputs_selector(sessions)
        self._refresh_run_name_options(sessions)
        self._suppressing_run_name_propagation = True
        self.run_names_for_all_sessions.value = [
            run_name for run_name in run_names if run_name in self.run_names_for_all_sessions.options
        ]
        self._suppressing_run_name_propagation = False
        session_by_run_folder = self._session_by_run_folder()
        self._apply_selected_run_folders([path for path in run_folders if str(Path(path)) in session_by_run_folder])

    def _on_run_names_for_all_sessions_change(self, event: object) -> None:
        """Select or deselect the runs matching the bulk choice, leaving hand-picked ones alone."""
        if self._suppressing_run_name_propagation:
            return
        added = [run_name for run_name in event.new if run_name not in event.old]
        removed = [run_name for run_name in event.old if run_name not in event.new]
        kept = [path for path in (self.outputs_selector.value or []) if parse_run_name(path) not in removed]
        sessions = self._sessions_for_run_selection()
        self._apply_selected_run_folders(kept + self._run_folders_on_disk(sessions=sessions, run_names=added))

    def _run_folders_on_disk(self, *, sessions: list[str], run_names: list[str]) -> list[str]:
        """Return the existing run directories named by ``run_names`` across ``sessions``."""
        output_root_folder = self.output_root_folder
        input_root_folder = self.input_root_folder
        run_folders = []
        for session in sessions:
            for run_name in run_names:
                run_folder = run_folder_for_run(
                    session, run_name, output_root_folder=output_root_folder, input_root_folder=input_root_folder
                )
                if Path(run_folder).is_dir():
                    run_folders.append(run_folder)
        return run_folders

    def _on_same_root_toggled(self, event: object = None) -> None:
        """Hide the output root browser while the two roots are set to match."""
        matched = self.same_root_checkbox.value
        self.output_root_selector.visible = not matched
        self.output_location_header.visible = not matched
        self._on_output_location_changed()

    def _on_output_location_changed(self, event: object = None) -> None:
        """Re-point the existing-runs tree at wherever the outputs now live.

        The run folders the selection named are gone from the new location, so every
        session is treated as newly selected and re-inherits the bulk run-name choice.
        """
        self._sessions_in_run_selection = []
        self._apply_selected_run_folders([])
        self._on_sessions_changed()
        self._refresh_saved_selections()

    def refresh_individual_outputs(self) -> None:
        """Re-list the outputs FileSelector so newly-created run dirs (e.g. from step 1) appear."""
        sessions = self._sessions_for_run_selection()
        # Step 1 may have just created the output root folder the tree could not be rooted
        # at before, so re-point it before re-listing.
        self._retarget_outputs_selector(sessions)
        self.outputs_selector._refresh()
        self._refresh_run_name_options(sessions)

    def _prospective_dandi_sessions(self) -> list[str]:
        """Return the local session directories the selected DANDI assets map to.

        The directories are not created here; ``_resolve_dandi_sessions`` does that when
        the pipeline actually runs.
        """
        input_root_folder = self.input_root_folder
        if not input_root_folder:
            return []
        sessions = []
        for uri in self.dandi_file_panel.selected_uris:
            asset_path = uri.split("/", 3)[-1]
            session_stem = Path(asset_path).stem
            sessions.append(str(Path(input_root_folder) / session_stem))
        return sessions

    def _resolve_dandi_sessions(self) -> tuple[list[str], str, dict[str, str]]:
        """
        Materialize DANDI asset selections into local session directories.

        For each selected ``dandi://`` URI, create a directory under the output root folder
        named after the asset's basename (minus suffix). Nothing is written into it: the
        folder is the session's name, and the recording is read by streaming. The returned
        ``dandi_uri_map`` is keyed by that session directory — matching the key
        used by the orchestration layer when ``mode == "dandi"``.

        Returns
        -------
        folder_names : list[str]
            Absolute paths of the created session directories.
        input_root_folder : str
            The output root folder the session folders were created inside.
        dandi_uri_map : dict[str, str]
            Mapping from session directory to the originating DANDI URI.
        """
        selected_uris = self.dandi_file_panel.selected_uris
        input_root_folder = self.input_root_folder
        if not selected_uris:
            logger.error("DANDI mode: no NWB assets selected")
            raise ValueError("DANDI mode: select at least one NWB asset before running the pipeline")
        if not input_root_folder:
            logger.error("DANDI mode: no output root folder selected")
            raise ValueError(
                "DANDI mode: pick an output root folder in the Root Folder Selection card before running "
                "the pipeline; the selected assets are materialized as session folders inside it"
            )

        folder_names = self._prospective_dandi_sessions()
        for session_directory in folder_names:
            Path(session_directory).mkdir(parents=True, exist_ok=True)
        dandi_uri_map = dict(zip(folder_names, selected_uris, strict=True))
        return folder_names, input_root_folder, dandi_uri_map

    def _add_comparison_row(self, event: object = None) -> None:
        """Append a blank comparison row to the table."""
        self.comparison_df_widget.value = pd.concat(
            [self.comparison_df_widget.value, _blank_comparison_rows(1)], ignore_index=True
        )

    def _remove_comparison_row(self, event: object) -> None:
        """Drop the clicked comparison row, keeping one blank row when the last one goes."""
        remaining = self.comparison_df_widget.value.drop(index=event.row).reset_index(drop=True)
        self.comparison_df_widget.value = remaining if len(remaining) else _blank_comparison_rows(1)

    def setup_group_parameters(self) -> None:
        """Build the Group By and Unit of Analysis choices of the Significance Testing section.

        Both offer the columns of the session table the Label Groups page edits. Group By is read by Group
        Analysis and Step 5, Unit of Analysis by Group Analysis.
        """
        self.group_by = pn.widgets.MultiChoice(
            name="Group By",
            options=[],
            value=[],
            placeholder="Add a column",
            width=420,
            description=(
                "Session-table columns Group Analysis makes groups by: one group for each value in each column, "
                "compared with the other groups of the same column. Add the columns on the Label Groups page."
            ),
        )
        self.unit_of_analysis = pn.widgets.Select(
            name="Unit of Analysis",
            options=[SESSION_UNIT],
            value=SESSION_UNIT,
            width=220,
            description=(
                "What counts as one independent sample in a group. A session's trials are averaged into one trace "
                "per session, and sessions into one trace per unit, such as per subject. Groups that hold the same "
                "units are compared within each unit (paired)."
            ),
        )
        self.group_by.param.watch(self._offer_units, "value")

    def refresh_groups(self, event: object = None) -> None:
        """Offer the current project's session-table columns as Group By and Unit of Analysis choices."""
        output_root_folder = self.output_root_folder
        columns = group_by_columns(output_root_folder=output_root_folder) if output_root_folder else []
        offer_columns(choice=self.group_by, columns=columns)
        self._offer_units()

    def _offer_units(self, event: object = None) -> None:
        """Offer as units the session-table columns not grouped by, since a group holds one value of those."""
        columns = [column for column in self.group_by.options if column != RUN_NAME_COLUMN]
        offer_unit_columns(
            choice=self.unit_of_analysis, columns=[column for column in columns if column not in self.group_by.value]
        )

    def add_to_template(self) -> None:
        """Append the folder and parameter cards to the template's main area."""
        self.template.main.append(self.root_folder_selection)
        self.template.main.append(self.input_folder_selection)
        self.template.main.append(self.output_folder_selection)
        self.template.main.append(self.individual)

    def _validate_numeric_parameters(self) -> None:
        """Validate the scalar numeric parameters at config time.

        Enforces the documented positivity, non-negativity, ordering, and
        host-core constraints on the numeric widgets so bad values are rejected
        with an informative message before any pipeline step starts, instead of
        failing late (or silently producing wrong results) mid-analysis. The
        step handlers surface the raised ``ValueError`` as a Panel notification.

        Raises
        ------
        ValueError
            If any numeric parameter is out of its documented range.
        """
        number_of_cores = self.numberOfCores.value
        validate_positive(value=number_of_cores, name="numberOfCores")
        available_cores = os.cpu_count() or 1
        if number_of_cores > available_cores:
            message = (
                f"numberOfCores={number_of_cores} exceeds the {available_cores} core(s) available on "
                f"this machine; choose a value between 1 and {available_cores}."
            )
            logger.error(message)
            raise ValueError(message)

        # filter_window and timeForLightsTurnOn accept 0 (0 disables filtering /
        # eliminates no data); the rest are strictly positive.
        validate_non_negative(value=self.moving_avg_filter.value, name="filter_window")
        validate_non_negative(value=self.timeForLightsTurnOn.value, name="timeForLightsTurnOn")
        validate_positive(value=self.moving_wd.value, name="moving_window")
        validate_positive(value=self.highAmpFilt.value, name="highAmpFilt")
        validate_positive(value=self.transientsThresh.value, name="transientsThresh")
        validate_positive(value=self.transient_minimum_rise.value, name="transient_minimum_rise")
        validate_positive(value=self.binnedMetricsWidth.value, name="binnedMetricsWidth")
        validate_significance_level(value=self.psthSignificanceAlpha.value, name="psthSignificanceAlpha")
        validate_positive(value=self.psthBootstrapResamples.value, name="psthBootstrapResamples")

        if self.nSecPrev.value >= self.nSecPost.value:
            message = (
                f"nSecPrev={self.nSecPrev.value} must be strictly less than nSecPost={self.nSecPost.value}; "
                "the PSTH window runs from nSecPrev (seconds before the event) to nSecPost (seconds after)."
            )
            logger.error(message)
            raise ValueError(message)

    def getInputParameters(self) -> dict[str, object]:
        """Collect and return all current widget values as an input-parameters dictionary.

        Returns
        -------
        dict
            Flat dictionary containing every parameter needed to run the GuPPy
            pipeline, keyed by the parameter names expected by the orchestration
            layer (e.g. ``"session_folders"``, ``"zscore_method"``, ``"nSecPrev"``).
        """
        self._validate_numeric_parameters()

        if self.source_mode.value == "dandi":
            folder_names, abspath_value, dandi_uri_map = self._resolve_dandi_sessions()
            mode = "dandi"
        else:
            # Local mode requires a selection somewhere: individual sessions, or a group-by
            # column whose groups Step 5 can open on their own.
            if not self.group_by.value:
                validate_required_folder_selection(file_selectors=[self.files_1])
            folder_names = self.files_1.value
            abspath_value = common_parent_directory(paths=list(folder_names)) if folder_names else None
            dandi_uri_map = None
            mode = "local"

        input_root_folder = self.input_root_folder
        output_root_folder = self.output_root_folder
        if input_root_folder is None:
            raise ValueError(
                "No input root folder chosen. Pick the folder your session folders live under "
                "in the Root Folder Selection card."
            )
        if output_root_folder is None:
            raise ValueError(
                f"No output root folder chosen. Pick one in the Root Folder Selection card, or "
                f"tick '{SAME_ROOT_LABEL}'."
            )
        validate_output_root_folder(
            session_folders=list(folder_names),
            output_root_folder=output_root_folder,
            input_root_folder=input_root_folder,
        )
        # Remembered here rather than on every click in the browser, so idly navigating
        # while looking for a folder does not quietly rewrite the next launch's default.
        # DANDI mode's input root is the output root standing in for one, not a folder the
        # user picked, so it leaves the remembered input root alone.
        remember_root_folders(
            input_root_folder=None if mode == "dandi" else input_root_folder,
            output_root_folder=output_root_folder,
        )
        # Created here rather than at save time so every step, and the Label Stores page
        # that writes the first run folder into it, can count on it existing.
        for session in folder_names:
            root = run_directory_root(
                session_path=session, output_root_folder=output_root_folder, input_root_folder=input_root_folder
            )
            Path(root).mkdir(parents=True, exist_ok=True)

        inputParameters = {
            "mode": mode,
            "dandi_uri_map": dandi_uri_map,
            "abspath": abspath_value,
            "output_root_folder": output_root_folder,
            "input_root_folder": input_root_folder,
            "session_folders": folder_names,
            "numberOfCores": self.numberOfCores.value,
            "combine_data": self.combine_data.value,
            "isosbestic_control": self.isosbestic_control.value,
            "control_fit_method": self.control_fit_method.value,
            "pair_timestamps_channel": self.pair_timestamps_channel.value,
            "controlFitWindowMode": self.control_fit_window_mode.value,
            "controlFitWindowStart": self.control_fit_window_strt.value,
            "controlFitWindowEnd": self.control_fit_window_end.value,
            "photobleaching_detrend": self.photobleaching_detrend.value,
            "timeForLightsTurnOn": self.timeForLightsTurnOn.value,
            "filter_window": self.moving_avg_filter.value,
            "zscore_method": self.z_score_computation.value,
            "baselineWindowStart": self.baseline_wd_strt.value,
            "baselineWindowEnd": self.baseline_wd_end.value,
            "nSecPrev": self.nSecPrev.value,
            "nSecPost": self.nSecPost.value,
            "computeCorr": self.computeCorr.value,
            "useTransientsAsEvents": self.useTransientsAsEvents.value,
            "timeInterval": self.timeInterval.value,
            "bin_psth_trials": self.bin_psth_trials.value,
            "use_time_or_trials": self.use_time_or_trials.value,
            "baselineCorrectionStart": self.baselineCorrectionStart.value,
            "baselineCorrectionEnd": self.baselineCorrectionEnd.value,
            "peak_startPoint": list(self.df_widget.value["Peak Start time"]),  # startPoint.value,
            "peak_endPoint": list(self.df_widget.value["Peak End time"]),  # endPoint.value,
            "computePsthSignificance": self.computePsthSignificance.value,
            "psthSignificanceAlpha": self.psthSignificanceAlpha.value,
            "psthBootstrapResamples": self.psthBootstrapResamples.value,
            "psthComparisonsA": list(self.comparison_df_widget.value["Event A"]),
            "psthComparisonsB": list(self.comparison_df_widget.value["Event B"]),
            "auc_units": self.auc_units.value,
            "selectForComputePsth": self.computePsth.value,
            "selectForTransientsComputation": self.transients.value,
            "moving_window": self.moving_wd.value,
            "highAmpFilt": self.highAmpFilt.value,
            "transientsThresh": self.transientsThresh.value,
            "transient_detection_method": self.transient_detection_method.value,
            "transient_minimum_rise": self.transient_minimum_rise.value,
            "computeBinnedMetrics": self.computeBinnedMetrics.value,
            "binnedMetricsWidth": self.binnedMetricsWidth.value,
            "group_by": list(self.group_by.value),
            "unit_of_analysis": self.unit_of_analysis.value,
            "selected_runs": self._collect_selected_runs(),
            "parameter_mode": self.parameter_mode.value,
        }
        return inputParameters

    def _on_parameter_mode_change(self, event: object) -> None:
        """Show the mode's controls, swap the card's widgets for the assignments when running from them."""
        self.assign_controls.visible = event.new == ASSIGN_MODE
        self.assignments_view.visible = event.new == ASSIGNED_MODE
        # The widgets hold one value each, which is wrong for any parameter the runs disagree on.
        self.individual_parameters.visible = event.new != ASSIGNED_MODE
        self._load_parameters_from_selected_runs(None)

    def _load_parameters_from_file(self, event: object) -> None:
        """Load the parameters of a saved parameters JSON the user picked from disk into the card."""
        if not self.load_assignment_file.value:
            return
        self.setInputParameters(json.loads(self.load_assignment_file.value.decode("utf-8")))
        self._notify("info", f"Loaded the parameters in {self.load_assignment_file.filename}.")

    def _show_assignments(self) -> None:
        """Compare the assignments of the selected runs in one table, one column per distinct set."""
        run_folders = [
            run_folder for run_folder in (self.outputs_selector.value or []) if not is_group_folder(run_folder)
        ]
        unassigned = []
        sets = {}
        for run_folder in run_folders:
            assigned = read_assigned_parameters(run_folder=run_folder)
            if assigned is None:
                unassigned.append(run_folder)
                continue
            # Compared as JSON so NaN peak-window entries compare equal.
            signature = json.dumps(assigned, sort_keys=True)
            sets.setdefault(signature, {"parameters": assigned, "run_folders": []})["run_folders"].append(run_folder)
        sets = list(sets.values())
        keys = list(dict.fromkeys(key for assignment in sets for key in assignment["parameters"]))
        differing = [
            key for key in keys if len({json.dumps(assignment["parameters"].get(key)) for assignment in sets}) > 1
        ]

        if not run_folders:
            self.assignments_summary.object = "Select runs under Output Folder Selection to see their assignments."
        else:
            self.assignments_summary.object = (
                f"{len(run_folders)} selected run{'' if len(run_folders) == 1 else 's'}, "
                f"{len(sets)} set{'' if len(sets) == 1 else 's'}"
            )

        unassigned_note = ""
        if unassigned:
            unassigned_note = (
                f'<p style="color: #B02A37; margin: 0 0 8px;">Not assigned, so steps will refuse to start: '
                f"{html.escape(', '.join(self._run_label(run_folder=run_folder) for run_folder in unassigned))}</p>"
            )
        self.all_parameters_view.visible = bool(sets)
        if not sets:
            self.runs_table.object = unassigned_note
            return
        self.runs_table.object = (
            SESSION_LIST_STYLE
            + unassigned_note
            + self._comparison_table(sets=sets, keys=[], differing=differing, with_runs=True)
        )
        self.all_parameters_table.object = self._comparison_table(
            sets=sets, keys=keys, differing=differing, with_runs=False
        )

    def _run_label(self, *, run_folder: str) -> str:
        return output_label_under(path=run_folder, root=self.output_root_folder)

    def _run_list(self, *, run_folders: list[str]) -> str:
        """List run folders on a muted line, the first few shown and the rest behind a toggle."""
        names = [html.escape(self._run_label(run_folder=run_folder)) for run_folder in run_folders]
        if len(names) <= SESSIONS_PREVIEWED:
            return f'<div class="session-list">{"<br>".join(names)}</div>'
        preview = f"{', '.join(names[:SESSIONS_PREVIEWED])}, and {len(names) - SESSIONS_PREVIEWED} more"
        return (
            '<details class="session-list"><summary>'
            f'<span class="preview">{preview}</span>'
            '<span class="toggle"><span class="closed">Show all</span><span class="opened">Hide</span></span>'
            f'</summary><p>{"<br>".join(names)}</p></details>'
        )

    def _comparison_table(self, *, sets: list[dict], keys: list[str], differing: list[str], with_runs: bool) -> str:
        """Lay out ``keys`` as rows under the card's section headings, one column per assignment set."""
        entries = self._parameter_widget_and_section()
        cell = "padding: 5px 10px; border-bottom: 1px solid #E3E5E8; vertical-align: top;"
        header_cells = ""
        for number, assignment in enumerate(sets, start=1):
            count = len(assignment["run_folders"])
            runs = self._run_list(run_folders=assignment["run_folders"]) if with_runs else ""
            header_cells += (
                f'<th style="{cell} text-align: left; font-weight: 600; border-bottom: 1px solid #C8CCD0;">'
                f'Set {number} <span style="font-weight: 400; color: #5F6368;">'
                f'({count} run{"" if count == 1 else "s"})</span>'
                f'<div style="font-weight: 400; margin-top: 2px;">{runs}</div></th>'
            )
        set_width = f"{66 / len(sets):.2f}%"
        columns = (
            '<colgroup><col style="width: 34%;">' + f'<col style="width: {set_width};">' * len(sets) + "</colgroup>"
        )
        rows = [f'<tr><th style="{cell} border-bottom: 1px solid #C8CCD0;"></th>{header_cells}</tr>']
        current_section = None
        for key in keys:
            label, _, section = entries[key]
            if section != current_section:
                rows.append(
                    f'<tr><td colspan="{len(sets) + 1}" style="padding: 10px 10px 4px; font-weight: 600;">'
                    f"{html.escape(section)}</td></tr>"
                )
                current_section = section
            value_style = f"color: {LOGO_VIOLET}; font-weight: 600;" if key in differing and len(sets) > 1 else ""
            values = "".join(
                f'<td style="{cell} {value_style}">'
                f"{html.escape(self._display_value(key=key, value=assignment['parameters'].get(key)))}</td>"
                for assignment in sets
            )
            rows.append(f'<tr><td style="{cell} color: #5F6368;">{html.escape(label)}</td>{values}</tr>')
        return f'<table style="border-collapse: collapse; table-layout: fixed; width: 100%; font-size: 13px;">{columns}{"".join(rows)}</table>'

    def _parameter_widget_and_section(self) -> dict[str, tuple[str, pn.widgets.Widget | None, str]]:
        """Map each assigned key to its card label, backing widget, and the section it sits in."""
        section_of_widget = {}
        for section in self.individual_parameters.objects:
            title = section.objects[0].object.removeprefix("### ")
            for widget in section.select(pn.widgets.Widget):
                section_of_widget[id(widget)] = title
        section_of_widget[id(self.combine_data)] = "Input Folder Selection"

        entries = {
            key: (widget.name, widget, section_of_widget[id(widget)])
            for key, widget in self._scalar_parameter_widgets().items()
        }
        peak_section = section_of_widget[id(self.df_widget)]
        comparison_section = section_of_widget[id(self.comparison_df_widget)]
        entries["peak_startPoint"] = ("Peak Start Times (s)", None, peak_section)
        entries["peak_endPoint"] = ("Peak End Times (s)", None, peak_section)
        entries["psthComparisonsA"] = ("Comparison Event A", None, comparison_section)
        entries["psthComparisonsB"] = ("Comparison Event B", None, comparison_section)
        return entries

    def _display_value(self, *, key: str, value: object) -> str:
        """Show an assigned value as the card would, using an option's name where it has one."""
        widget = self._parameter_widget_and_section()[key][1]
        if isinstance(value, list):
            return ", ".join("" if isinstance(item, float) and np.isnan(item) else str(item) for item in value)
        if widget is not None and isinstance(getattr(widget, "options", None), dict):
            names = {option_value: name for name, option_value in widget.options.items()}
            return str(names.get(value, value))
        return str(value)

    def _assign_to_selected_runs(self, event: object = None) -> None:
        """Assign the card's values to every run selected under Output Folder Selection."""
        try:
            inputParameters = self.getInputParameters()
            run_folders = assign_parameters(
                inputParameters=inputParameters,
                analysis_parameters=build_analysis_parameters(inputParameters=inputParameters),
            )
        except ValueError as error:
            self._notify("error", str(error))
            return
        self._notify("info", f"Assigned this card's parameters to {len(run_folders)} run(s).")

    def _unassign_selected_runs(self, event: object = None) -> None:
        """Remove the assigned parameters from every run selected under Output Folder Selection."""
        try:
            run_folders = unassign_parameters(inputParameters=self.getInputParameters())
        except ValueError as error:
            self._notify("error", str(error))
            return
        self._notify("info", f"Removed the assigned parameters from {len(run_folders)} run(s).")

    def _scalar_parameter_widgets(self) -> dict[str, pn.widgets.Widget]:
        """Map each scalar analysis-parameter key to the widget whose ``.value`` holds it.

        Covers every key written to ``GuPPyParamtersUsed.json`` except the two
        peak-window columns (held in the ``df_widget`` Tabulator) and the
        provenance-only ``guppy_version``.

        Returns
        -------
        dict
            Mapping from JSON parameter key to its backing Panel widget.
        """
        return {
            "combine_data": self.combine_data,
            "isosbestic_control": self.isosbestic_control,
            "control_fit_method": self.control_fit_method,
            "pair_timestamps_channel": self.pair_timestamps_channel,
            "controlFitWindowMode": self.control_fit_window_mode,
            "controlFitWindowStart": self.control_fit_window_strt,
            "controlFitWindowEnd": self.control_fit_window_end,
            "photobleaching_detrend": self.photobleaching_detrend,
            "timeForLightsTurnOn": self.timeForLightsTurnOn,
            "filter_window": self.moving_avg_filter,
            "zscore_method": self.z_score_computation,
            "baselineWindowStart": self.baseline_wd_strt,
            "baselineWindowEnd": self.baseline_wd_end,
            "nSecPrev": self.nSecPrev,
            "nSecPost": self.nSecPost,
            "computeCorr": self.computeCorr,
            "computePsthSignificance": self.computePsthSignificance,
            "psthSignificanceAlpha": self.psthSignificanceAlpha,
            "psthBootstrapResamples": self.psthBootstrapResamples,
            "useTransientsAsEvents": self.useTransientsAsEvents,
            "timeInterval": self.timeInterval,
            "bin_psth_trials": self.bin_psth_trials,
            "use_time_or_trials": self.use_time_or_trials,
            "baselineCorrectionStart": self.baselineCorrectionStart,
            "baselineCorrectionEnd": self.baselineCorrectionEnd,
            "auc_units": self.auc_units,
            "selectForComputePsth": self.computePsth,
            "selectForTransientsComputation": self.transients,
            "moving_window": self.moving_wd,
            "highAmpFilt": self.highAmpFilt,
            "transientsThresh": self.transientsThresh,
            "transient_detection_method": self.transient_detection_method,
            "transient_minimum_rise": self.transient_minimum_rise,
            "computeBinnedMetrics": self.computeBinnedMetrics,
            "binnedMetricsWidth": self.binnedMetricsWidth,
        }

    def setInputParameters(self, parameters: dict[str, object]) -> None:
        """Populate the form widgets from a saved-parameters dict (reverse of ``getInputParameters``).

        Only the analysis keys written to ``GuPPyParamtersUsed.json`` are
        applied; unknown keys (e.g. ``guppy_version``) are ignored.

        Parameters
        ----------
        parameters : dict
            Parameter dict as loaded from a ``GuPPyParamtersUsed.json`` file.
        """
        for key, widget in self._scalar_parameter_widgets().items():
            if key in parameters:
                widget.value = parameters[key]
        if "peak_startPoint" in parameters and "peak_endPoint" in parameters:
            df = self.df_widget.value.copy()
            df["Peak Start time"] = parameters["peak_startPoint"]
            df["Peak End time"] = parameters["peak_endPoint"]
            self.df_widget.value = df
        if "group_by" in parameters:
            self.group_by.value = list(parameters["group_by"])
        if "unit_of_analysis" in parameters:
            self.unit_of_analysis.value = parameters["unit_of_analysis"]
        if "psthComparisonsA" in parameters and "psthComparisonsB" in parameters:
            # Rebuilt rather than assigned into: a saved run may hold any number of
            # comparisons, and assigning a longer list into the existing index raises.
            saved = pd.DataFrame({"Event A": parameters["psthComparisonsA"], "Event B": parameters["psthComparisonsB"]})
            self.comparison_df_widget.value = saved if len(saved) else _blank_comparison_rows(1)

    def _load_parameters_from_selected_runs(self, event: object) -> None:
        """Reload the card from the selected output run(s), as the parameter mode calls for.

        Fired when the individual-analysis output selector or the parameter mode changes. In
        live mode the card loads the parameters the selected runs last ran with, so a user can
        resume a run without the form's defaults silently overwriting them; they are applied
        only if every selected run with a saved file agrees. In assign mode the card is left as
        it is. When running from assignments the selected runs' assignments are listed and the
        parameters they share are loaded into the card.
        """
        if self.parameter_mode.value == ASSIGN_MODE:
            return
        if self.parameter_mode.value == ASSIGNED_MODE:
            self._show_assignments()
            return

        saved = []
        for run_folder in self.outputs_selector.value or []:
            json_path = Path(run_folder) / "GuPPyParamtersUsed.json"
            if json_path.exists():
                with json_path.open() as parameters_file:
                    saved.append(json.load(parameters_file))
        if not saved:
            return

        # Compare only the widget-backed analysis keys via JSON so NaN peak-window
        # entries compare equal (NaN != NaN under direct equality).
        keys = list(self._scalar_parameter_widgets().keys()) + [
            "peak_startPoint",
            "peak_endPoint",
            "group_by",
            "unit_of_analysis",
        ]

        def signature(params: dict[str, object]) -> str:
            return json.dumps({key: params.get(key) for key in keys}, sort_keys=True)

        reference = saved[0]
        if any(signature(params) != signature(reference) for params in saved[1:]):
            self._notify(
                "warning",
                "Selected output runs have different saved parameters; the form was left unchanged. "
                "Select runs that share parameters to auto-load them.",
            )
            return

        self.setInputParameters(reference)
        self._notify("info", "Loaded parameters from the selected output run(s).")

    @staticmethod
    def _notify(level: str, message: str) -> None:
        """Show a Panel notification when a notification area is available (no-op when headless).

        Errors and warnings stay up until dismissed (``duration=0``): both report something
        the user has to read and act on, and a step running afterwards would otherwise clear
        them before they had been read. Informational messages auto-dismiss.
        """
        notifications = pn.state.notifications
        if notifications is None:
            return
        if level in {"error", "warning"}:
            getattr(notifications, level)(message, duration=0)
        else:
            getattr(notifications, level)(message)
