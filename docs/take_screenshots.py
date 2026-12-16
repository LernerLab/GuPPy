"""Generate tutorial screenshots for the GuPPy documentation.

Run with:
    uv run --group test python docs/take_screenshots.py

Screenshots are saved to docs/_static/images/ and should be committed to the repository.
Re-run this script whenever the GUI changes.

Playwright browser binaries must be installed:
    uv run --group test playwright install chromium

The DANDI screenshots query the live DANDI Archive for the photometry catalog, the demo
dandiset's asset list, and the header and opening seconds of the demo asset, so this script
needs network access. No API token is required: browsing a public dandiset and reading an
asset's header are unauthenticated (only streaming an asset's bulk data authenticates).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import panel as pn

from guppy.analysis.standard_io import write_tonic_to_hdf5
from guppy.analysis.tonic import compute_tonic_means
from guppy.frontend.artifact_windows_page import ArtifactWindowSelector
from guppy.frontend.covariate_correlation_view import build_covariate_correlation_view
from guppy.frontend.custom_events_config import CustomEventsConfig
from guppy.frontend.dandi_file_panel import DandiFilePanel
from guppy.frontend.dandi_preview_panel import DandiPreviewPanel
from guppy.frontend.dandi_search_panel import DandiSearchPanel
from guppy.frontend.frontend_utils import scanPortsAndFind
from guppy.frontend.group_labeling import GroupLabelingPage
from guppy.frontend.input_parameters import ParameterForm
from guppy.frontend.parameterized_plotter import ParameterizedPlotter
from guppy.frontend.plot_card import CONTROL_MARGIN, run_folder_width, toolbar_field
from guppy.frontend.raw_data_view import build_raw_data_view_page
from guppy.frontend.store_labeling_selector import StoreLabelingSelector
from guppy.frontend.tonic_epochs import TonicEpochConfig, TonicResultsView
from guppy.frontend.visualization_dashboard import VisualizationDashboard
from guppy.frontend.visualization_page import OutputFolder, VisualizationPage
from guppy.orchestration.home import build_homepage
from guppy.orchestration.metadata import (
    MetadataSession,
    build_metadata_template,
    metadata_columns_path,
    metadata_yaml_path,
)
from guppy.orchestration.store_labeling import build_store_labeling_template
from guppy.settings import SETTINGS_PATH_VARIABLE
from guppy.testing.api import (
    default_output_root_folder,
    group_analysis,
    locate_run_folder,
    set_session_table_column,
    step1,
    step2,
    step3,
    step4,
)
from guppy.testing.covariate_session import SESSION_NAME as COVARIATE_SESSION_NAME
from guppy.testing.covariate_session import run_covariate_session
from guppy.utils._hdf5_io import write_hdf5
from guppy.utils.dandi_preview import preview_asset
from guppy.utils.nwb_metadata import (
    Channel,
    build_metadata_dict,
    dump_yaml,
    load_yaml,
    parse_metadata_dict,
    session_file,
)
from guppy.utils.session_table import (
    SESSION_UNIT,
    read_session_table,
    write_session_table,
)
from guppy.utils.utils import parse_run_name

if TYPE_CHECKING:
    from panel.template.base import BasicTemplate
    from playwright.sync_api import Page

REPO_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = Path(__file__).parent / "_static" / "images"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VIEWPORT = {"width": 1280, "height": 900}
# The homepage's cards stretch to the page beside a ~350px sidebar, so the shots that show
# a whole card render wider than the default viewport to leave the card room for its prose.
WIDE_VIEWPORT = {"width": 1450, "height": 900}
SAMPLE_DATA_DIR = REPO_ROOT / "stubbed_testing_data" / "csv" / "sample_data_csv_1"

# Public dandiset used for the DANDI how-to screenshots. The asset is the same one
# the live DANDI test pins, so the guide and the test describe the same recording.
DANDI_DEMO_DANDISET_ID = "000971"
DANDI_DEMO_SUBJECT = "sub-112-283"
DANDI_DEMO_ASSET = "sub-112-283_ses-FP-PS-2019-06-20T09-32-04_behavior.nwb"


def _run_field(run_label: str) -> pn.Column:
    """The "Run Folder" toolbar field a run-folder page shows, offering the one run."""
    return toolbar_field(
        "Run Folder", pn.widgets.Select(
            options=[run_label], width=run_folder_width(labels=[run_label]), margin=CONTROL_MARGIN
        )
    )


def _wait_for_port(port: int, retries: int = 50, delay: float = 0.05) -> None:
    for _ in range(retries):
        try:
            socket.create_connection(("localhost", port), timeout=0.1).close()
            return
        except OSError:
            time.sleep(delay)
    raise RuntimeError(f"Server on port {port} did not start in time.")


def _serve(template: BasicTemplate) -> str:
    port = scanPortsAndFind()
    pn.serve(template, port=port, show=False, threaded=True)
    _wait_for_port(port)
    return f"http://localhost:{port}"


def _sidebar_clip(
    page: Page, *, top_label: str, bottom_label: str | None, include_bottom_label: bool
) -> dict[str, float]:
    """Clip rectangle over the sidebar, from one step's label down to another's.

    The crop starts just above ``top_label``. It ends just above ``bottom_label``, or just
    below it when ``include_bottom_label`` is set, or below the last step's status line when
    ``bottom_label`` is ``None``. Both edges are measured off the rendered page rather than
    hard-coded, since where a step lands depends on how many precede it.
    """
    top = page.get_by_text(top_label, exact=True).first.bounding_box()["y"] - 14
    if bottom_label is None:
        status_lines = page.get_by_text(re.compile(r"^(Not run yet|Running…|Done for .*|✓ .*|✗ .*|⚠ .*)$")).all()
        bottom = max(box["y"] + box["height"] for box in (line.bounding_box() for line in status_lines)) + 16
    else:
        label = page.get_by_text(bottom_label, exact=True).first.bounding_box()
        bottom = label["y"] + label["height"] + 10 if include_bottom_label else label["y"] - 10
    return {"x": 0, "y": top, "width": 340, "height": bottom - top}


def screenshot_sidebar(
    page: Page,
    output_name: str,
    *,
    top_label: str,
    bottom_label: str | None,
    include_bottom_label: bool = False,
    running: str | None = None,
    done: tuple[str, ...] = (),
    opened: tuple[str, ...] = (),
    viewport_height: int = 900,
) -> None:
    """Screenshot a stretch of the homepage sidebar, with chosen steps shown done, opened or running.

    A running step shows its progress bar 60% full above a "Running…" status line. Steps are
    named by the sidebar's keys, e.g. ``"read_rawData"``, ``"preprocess"``,
    ``"psth_computation"``, ``"export_nwb"`` or ``"open_label_stores"``. The crop is described
    in ``_sidebar_clip``; steps low in the sidebar need a taller viewport to render at all.
    """
    template = build_homepage()
    statuses = template._widgets["statuses"]
    for step_name in opened:
        statuses[step_name].set_opened()
    for step_name in done:
        statuses[step_name].set_done()
    if running is not None:
        statuses[running].set_running()
        statuses[running].progress.value = 60

    url = _serve(template)
    page.set_viewport_size({"width": VIEWPORT["width"], "height": viewport_height})
    page.goto(url)
    page.get_by_text("Parameter Selection").first.wait_for()
    page.wait_for_timeout(1000)
    clip = _sidebar_clip(
        page, top_label=top_label, bottom_label=bottom_label, include_bottom_label=include_bottom_label
    )
    page.screenshot(path=OUTPUT_DIR / output_name, clip=clip)
    print(f"Saved {output_name}")

    pn.state.kill_all_servers()


def screenshot_homepage(page: Page) -> None:
    """Screenshot 1: the GuPPy homepage, as a first launch shows it.

    Rendered wider than the default viewport, which leaves the cards beside the sidebar too
    narrow for their prose.
    """
    template = build_homepage()
    url = _serve(template)

    page.set_viewport_size(WIDE_VIEWPORT)
    page.goto(url)
    page.get_by_text("Parameter Selection").first.wait_for()
    page.wait_for_timeout(1000)
    page.screenshot(path=OUTPUT_DIR / "01_homepage.png", full_page=False)
    print("Saved 01_homepage.png")

    page.set_viewport_size(VIEWPORT)
    pn.state.kill_all_servers()


def _synthetic_pair_traces(
    *, recording_sites: list[str]
) -> dict[str, dict[str, object]]:
    """Build stand-in control/signal/fit traces containing one obvious artifact.

    Mirrors the shape ``load_pair_traces`` returns, so the marking page can be rendered
    without a preprocessed run folder on disk.
    """
    timestamps = np.arange(0.0, 300.0, 0.01)
    random_generator = np.random.default_rng(0)
    bleaching = 40.0 * np.exp(-timestamps / 260.0)
    # A knocked patchcord: both channels drop out together for a few seconds.
    dropout = -22.0 * np.exp(-(((timestamps - 134.0) / 3.0) ** 2))

    pair_traces = {}
    for site in recording_sites:
        transients = sum(
            3.0 * np.exp(-(((timestamps - onset) / 0.9) ** 2))
            for onset in np.arange(12.0, 300.0, 17.0)
        )
        fit = 100.0 + bleaching + dropout
        pair_traces[site] = {
            "x": timestamps,
            "control": fit + random_generator.normal(0.0, 0.6, timestamps.size),
            "signal": fit
            + transients
            + random_generator.normal(0.0, 0.6, timestamps.size),
            "fit": fit,
            "plot_name": [f"control_{site}", f"signal_{site}", f"cntrl_sig_fit_{site}"],
        }
    return pair_traces


def screenshot_select_artifact_windows(page: Page, tmp_path: Path) -> None:
    """How-to: the Select Artifact Windows page with the dropout marked as one period.

    The selector is built against synthetic traces rather than a preprocessed run folder
    so the screenshot does not depend on running Steps 1-3 first.
    """
    run_folder = tmp_path / "sample_data_csv_1" / "output_1"
    run_folder.mkdir(parents=True, exist_ok=True)

    selector = ArtifactWindowSelector(
        str(run_folder),
        _synthetic_pair_traces(recording_sites=["DMS", "DLS"]),
        run_field=_run_field("sample_data_csv_1/output_1"),
    )
    selector.set_windows("DMS", [(128.0, 140.0)])

    template = pn.template.BootstrapTemplate(title="GuPPy — Select Artifact Windows")
    template.main.append(selector.widget)
    url = _serve(template)

    # Render tall enough that the trace panel lays out (bokeh does not draw plots that
    # never enter the viewport), then clip to the content instead of the padded page.
    page.set_viewport_size({"width": 1280, "height": 1700})
    page.goto(url)
    page.get_by_text("Select Artifact Windows").first.wait_for()
    page.wait_for_timeout(3000)
    page.screenshot(
        path=OUTPUT_DIR / "select_artifact_windows.png",
        clip={"x": 0, "y": 0, "width": 1280, "height": 1180},
    )
    print("Saved select_artifact_windows.png")

    page.set_viewport_size(VIEWPORT)
    pn.state.kill_all_servers()


# Equal-length windows placed inside each phase, clear of the transitions at 60 s and 120 s —
# the placement the how-to recommends, so the shaded spans read as three separate windows.
TONIC_EPOCHS = [
    ("baseline", 10.0, 50.0),
    ("drug", 70.0, 110.0),
    ("washout", 138.0, 178.0),
]


def _synthetic_site_traces(
    *, recording_sites: list[str]
) -> dict[str, dict[str, object]]:
    """Build stand-in z-score / dF/F traces for a bolus-injection recording.

    Mirrors the shape ``load_site_traces`` returns, and the three phases of the
    ``sample_data_csv_injection_1`` stub, so the epoch page can be rendered without a
    preprocessed run folder on disk and the picture matches the worked example in the docs.
    """
    timestamps = np.arange(0.0, 180.0, 0.01)
    random_generator = np.random.default_rng(0)
    # Held from the injection at 60 s, then cleared exponentially to a residual from 120 s.
    step = np.where(timestamps >= 60.0, 1.0, 0.0)
    decay = np.exp(-np.maximum(timestamps - 120.0, 0.0) / 6.0)
    drug_effect = step * np.where(timestamps >= 120.0, 0.25 + 0.75 * decay, 1.0)

    site_traces = {}
    for index, site in enumerate(recording_sites):
        amplitude = 3.0 - index  # sites respond at different magnitudes
        z_score = amplitude * drug_effect + random_generator.normal(
            0.0, 0.25, timestamps.size
        )
        site_traces[site] = {
            "x": timestamps,
            "y_zscore": z_score,
            "y_dff": z_score / 10.0,
        }
    return site_traces


def screenshot_tonic_analysis(page: Page, tmp_path: Path) -> None:
    """How-to: the Tonic Analysis page with the three injection phases filled in."""
    run_folder = tmp_path / "sample_data_csv_injection_1" / "output_1"
    run_folder.mkdir(parents=True, exist_ok=True)

    config = TonicEpochConfig(
        str(run_folder),
        _synthetic_site_traces(recording_sites=["DMS", "DLS"]),
        run_folders=[str(run_folder)],
        run_field=_run_field("sample_data_csv_injection_1/output_1"),
    )
    config.set_epochs("DMS", TONIC_EPOCHS)

    template = pn.template.BootstrapTemplate(title="GuPPy — Tonic Analysis")
    template.main.append(config.widget)
    url = _serve(template)

    # Render tall enough that both trace panels lay out (bokeh does not draw plots that
    # never enter the viewport), then clip to the content instead of the padded page.
    page.set_viewport_size({"width": 1280, "height": 1500})
    page.goto(url)
    page.get_by_text("Tonic Analysis").first.wait_for()
    page.wait_for_timeout(3000)
    page.screenshot(
        path=OUTPUT_DIR / "tonic_analysis.png",
        clip={"x": 0, "y": 0, "width": 1280, "height": 1060},
    )
    print("Saved tonic_analysis.png")

    page.set_viewport_size(VIEWPORT)
    pn.state.kill_all_servers()


def screenshot_tonic_results(page: Page, tmp_path: Path) -> None:
    """How-to: the Tonic tab of the visualization, showing each epoch's change from baseline.

    ``TonicResultsView`` reads everything from the run folder, so the preprocessed traces and
    the saved epochs are staged on disk first.
    """
    run_folder = tmp_path / "sample_data_csv_injection_1_output_2"
    run_folder.mkdir(exist_ok=True)

    site = "DMS"
    trace = _synthetic_site_traces(recording_sites=[site])[site]
    write_hdf5(trace["x"], "timeCorrection_" + site, str(run_folder), "timestampNew")
    write_hdf5(trace["y_zscore"], "z_score_" + site, str(run_folder), "data")
    write_hdf5(trace["y_dff"], "dff_" + site, str(run_folder), "data")

    epochs = pd.DataFrame(TONIC_EPOCHS, columns=["label", "start", "end"])
    epochs.to_csv(run_folder / f"tonic_epochs_{site}.csv", index=False)
    write_tonic_to_hdf5(
        str(run_folder),
        compute_tonic_means(trace["y_zscore"], trace["y_dff"], trace["x"], epochs),
        site,
    )

    template = pn.template.BootstrapTemplate(title="GuPPy — Visualization")
    template.main.append(TonicResultsView(str(run_folder)).widget)
    url = _serve(template)

    page.set_viewport_size({"width": 1280, "height": 1500})
    page.goto(url)
    page.get_by_text("Baseline Epoch").first.wait_for()
    page.wait_for_timeout(3000)
    page.screenshot(
        path=OUTPUT_DIR / "tonic_results.png",
        clip={"x": 0, "y": 0, "width": 1280, "height": 1220},
    )
    print("Saved tonic_results.png")

    page.set_viewport_size(VIEWPORT)
    pn.state.kill_all_servers()


def screenshot_covariate_label_stores(page: Page) -> None:
    """How-to: the Label Stores page with both behavioral covariates typed and named.

    Built directly rather than driven through the UI, for the reasons
    ``screenshot_label_stores_configured`` documents. The cached labels are the
    ``covariate_<name>`` strings Step 1 writes, which the config parses back into a
    "behavioral covariate" type and a name.
    """
    store_ids = [
        "Sample_Control_Channel",
        "Sample_Signal_Channel",
        "Sample_TTL",
        "akinesia",
        "grooming",
    ]

    selector = StoreLabelingSelector(allnames=store_ids)
    selector.cross_selector.value = store_ids
    selector.set_change_widgets(store_ids)
    selector.store_ids = store_ids
    selector.configure_store_ids(
        store_id_to_store_labels={
            "Sample_Control_Channel": ["control_DMS"],
            "Sample_Signal_Channel": ["signal_DMS"],
            "Sample_TTL": ["ttl"],
            "akinesia": ["covariate_akinesia"],
            "grooming": ["covariate_grooming"],
        }
    )

    template = pn.template.BootstrapTemplate(
        title="Label Stores - sample_data_csv_covariate_1"
    )
    template.main.append(selector.widget)
    url = _serve(template)

    page.set_viewport_size({"width": 1280, "height": 1100})
    page.goto(url)
    page.get_by_text("Label Stores").first.wait_for()
    page.wait_for_timeout(1500)
    page.screenshot(
        path=OUTPUT_DIR / "covariate_label_stores.png",
        clip={"x": 0, "y": 0, "width": 1280, "height": 1090},
    )
    print("Saved covariate_label_stores.png")

    page.set_viewport_size(VIEWPORT)
    pn.state.kill_all_servers()


def screenshot_covariate_correlations(page: Page, tmp_path: Path) -> None:
    """How-to: the Covariates tab of the visualization.

    Unlike every other screenshot here, this one runs the real pipeline. The view reads
    the binned metrics, binned covariates and correlations straight off disk, and those
    three tables are exactly what the how-to is describing, so staging fabricated ones
    would let the picture drift from what Step 4 actually writes.
    """
    base_directory = tmp_path / "covariate_run"
    base_directory.mkdir(exist_ok=True)
    run_folder = run_covariate_session(
        session_path=REPO_ROOT
        / "stubbed_testing_data"
        / "csv"
        / COVARIATE_SESSION_NAME,
        base_directory=base_directory,
    )

    template = pn.template.BootstrapTemplate(title="GuPPy — Visualization")
    template.main.append(build_covariate_correlation_view(run_folder))
    url = _serve(template)

    page.set_viewport_size({"width": 1280, "height": 2000})
    page.goto(url)
    page.get_by_text("Covariate").first.wait_for()
    page.wait_for_timeout(5000)
    page.screenshot(
        path=OUTPUT_DIR / "covariate_correlations.png",
        clip={"x": 0, "y": 0, "width": 1280, "height": 1560},
    )
    print("Saved covariate_correlations.png")

    page.set_viewport_size(VIEWPORT)
    pn.state.kill_all_servers()


def screenshot_import_custom_events(page: Page) -> None:
    """How-to: the Import Custom Events pop-out with two example events filled in.

    We build the config component directly and set the widget values before serving so the
    paste boxes render pre-filled (mirroring screenshot_label_stores_configured).
    """
    config = CustomEventsConfig()
    config.rows[0][0].value = "movement_onset"
    config.rows[0][1].value = "5.0\n9.5\n14.2\n21.0"
    config.add_event_row()
    config.rows[1][0].value = "reward_delivery"
    config.rows[1][1].value = "7.3\n12.1\n18.8"

    template = pn.template.BootstrapTemplate(
        title="Import Custom Events - sample_data_csv_1"
    )
    template.main.append(config.widget)
    url = _serve(template)

    page.goto(url)
    page.get_by_text("Import Custom Events").first.wait_for()
    page.wait_for_timeout(1000)
    page.screenshot(path=OUTPUT_DIR / "import_custom_events.png", full_page=False)
    print("Saved import_custom_events.png")

    pn.state.kill_all_servers()


def screenshot_label_stores(page: Page, tmp_path: Path) -> None:
    """Screenshot 2: the Label Stores page with CSV channel names."""
    # Pass the real sample-data directory so the page title reads
    # "Label Stores - sample_data_csv_1" instead of leaking a tmp dir basename.
    template = build_store_labeling_template(
        events=["Sample_Control_Channel", "Sample_Signal_Channel", "Sample_TTL"],
        flags=[],
        session_folders=[str(SAMPLE_DATA_DIR)],
        inputParameters={"input_root_folder": str(SAMPLE_DATA_DIR.parent), "output_root_folder": str(tmp_path)},
    )
    url = _serve(template)

    page.goto(url)
    page.get_by_text("Select Stores").first.wait_for()
    page.wait_for_timeout(1000)
    page.screenshot(path=OUTPUT_DIR / "02_label_stores.png", full_page=False)
    print("Saved 02_label_stores.png")

    pn.state.kill_all_servers()


def screenshot_data_selection(page: Page, tmp_path: Path) -> None:
    """Screenshot for Step 0: the session-folder browser in Input Folder Selection.

    The roots are pre-selected, which is where the tutorial's reader is by this point:
    Root Folder Selection has folded itself away and the session browser underneath is
    already listing the sample sessions.
    """
    template = build_homepage(
        input_root_folder=str(SAMPLE_DATA_DIR.parent),
        output_root_folder=str(tmp_path),
    )
    url = _serve(template)
    page.set_viewport_size(WIDE_VIEWPORT)
    page.goto(url)
    page.get_by_text("Move the session folders to analyze").first.wait_for()
    page.wait_for_timeout(1000)
    page.screenshot(
        path=OUTPUT_DIR / "02_data_selection.png",
        clip={"x": 0, "y": 0, "width": WIDE_VIEWPORT["width"], "height": 720},
    )
    print("Saved 02_data_selection.png")
    page.set_viewport_size(VIEWPORT)
    pn.state.kill_all_servers()


def screenshot_parameters(page: Page, tmp_path: Path) -> None:
    """Screenshot for Step 0: the first sections of the Parameter Selection card.

    The homepage uses a sticky header and sticky sidebar, so window-level
    scrolling does not move the parameters into view. Instead we render with a
    tall viewport so the whole Parameter Selection card lays out without
    scrolling, then clip to the top of the card. The clip is measured off the
    rendered card, since where it lands depends on how much of the page is above it.
    """
    template = build_homepage(
        input_root_folder=str(SAMPLE_DATA_DIR.parent),
        output_root_folder=str(tmp_path),
    )
    url = _serve(template)
    # Tall enough that the card lays out without scrolling.
    page.set_viewport_size({"width": WIDE_VIEWPORT["width"], "height": 2000})
    page.goto(url)
    # The Parameter Selection card is collapsed by default; expand it so the
    # parameter widgets render and fall inside the clip region below.
    page.get_by_text("Parameter Selection").first.click()
    page.get_by_text("Parallel Execution").first.wait_for()
    page.wait_for_timeout(1500)
    card_top = page.get_by_text("Parameter Selection").first.bounding_box()
    # The card stretches to the right edge of the page, so the clip runs there too.
    left = card_top["x"] - 32
    page.screenshot(
        path=OUTPUT_DIR / "02_parameters.png",
        clip={"x": left, "y": card_top["y"] + 45, "width": WIDE_VIEWPORT["width"] - left, "height": 900},
    )
    print("Saved 02_parameters.png")
    page.set_viewport_size(VIEWPORT)
    pn.state.kill_all_servers()


# The drug and saline comparison of this seed is significant only over the reward response.
GROUP_EXPERIMENT_SEED = 2
GROUP_EXPERIMENT_STORE_LABELS = {"Isosbestic_405": "control_dms", "Calcium_465": "signal_dms", "Reward": "reward"}


def _write_group_experiment(*, input_root: Path) -> dict[str, dict[str, str]]:
    """Write a small drug-versus-saline experiment in GuPPy's CSV format and return what a lab knows about it.

    Four mice are recorded on two days each, from the dorsomedial striatum, with ten rewards per session. Each mouse
    gets saline one day and the drug the other, counterbalanced, and the drug doubles the response to reward.

    Returns
    -------
    dict of str to dict of str to str
        The ``subject`` and ``treatment`` of each session folder.
    """
    sampling_rate = 100.0
    timestamps = np.arange(0.0, 300.0, 1.0 / sampling_rate)
    reward_times = 40.0 + 25.0 * np.arange(10)
    after_reward = np.maximum(timestamps[None, :] - reward_times[:, None], 0.0)
    kernel = np.exp(-after_reward / 2.0) - np.exp(-after_reward / 0.2)
    response_shape = (kernel / kernel.max()).sum(axis=0)
    rng = np.random.default_rng(GROUP_EXPERIMENT_SEED)

    facts = {"subject": {}, "treatment": {}}
    for mouse in range(1, 5):
        for day in (1, 2):
            session = input_root / f"mouse{mouse}" / f"day{day}"
            session.mkdir(parents=True)
            treatment = "drug" if (mouse + day) % 2 == 1 else "saline"
            amplitude = (6.0 if treatment == "drug" else 3.0) * rng.uniform(0.8, 1.2)
            control = 100.0 + 20.0 * np.exp(-timestamps / 150.0) + rng.normal(0.0, 0.4, timestamps.size)
            # Slow drift and noise, not the response, set each session's spread, so z-scoring keeps the drug effect.
            drift = sum(
                rng.uniform(1.0, 2.0) * np.sin(2.0 * np.pi * frequency * timestamps + rng.uniform(0.0, 2.0 * np.pi))
                for frequency in (0.01, 0.023, 0.051)
            )
            signal = 0.8 * control + 12.0 + amplitude * response_shape + drift + rng.normal(0.0, 1.0, timestamps.size)
            for store_id, data in (("Isosbestic_405", control), ("Calcium_465", signal)):
                sampling_rate_column = np.full(timestamps.size, np.nan)
                sampling_rate_column[0] = sampling_rate
                pd.DataFrame({"timestamps": timestamps, "data": data, "sampling_rate": sampling_rate_column}).to_csv(
                    session / f"{store_id}.csv", index=False, float_format="%.4f"
                )
            pd.DataFrame({"timestamps": reward_times}).to_csv(session / "Reward.csv", index=False)
            facts["subject"][str(session)] = f"mouse{mouse}"
            facts["treatment"][str(session)] = treatment
    return facts


def _group_experiment(tmp_path: Path) -> tuple[str, list[str]]:
    """Run the drug-versus-saline experiment through Steps 1-4 and Group Analysis, once per script run.

    Group Analysis groups by treatment with the subject as the unit of analysis, and computes PSTH significance so
    the drug and saline groups get a comparison.

    Returns
    -------
    tuple of (str, list of str)
        The input root folder and its session folders.
    """
    input_root = tmp_path / "group_experiment"
    sessions = sorted(str(path.parent) for path in input_root.glob("mouse*/day*/Reward.csv"))
    if sessions:
        return str(input_root), sessions

    facts = _write_group_experiment(input_root=input_root)
    sessions = sorted(facts["treatment"])
    common_kwargs = dict(base_dir=str(input_root), selected_folders=sessions)
    selected_runs = {session: ["1"] for session in sessions}
    step1(**common_kwargs, store_id_to_store_label=GROUP_EXPERIMENT_STORE_LABELS)
    step2(**common_kwargs, selected_runs=selected_runs)
    step3(**common_kwargs, selected_runs=selected_runs)
    step4(**common_kwargs, selected_runs=selected_runs)
    for column, values in facts.items():
        set_session_table_column(base_dir=str(input_root), column=column, values=values)
    group_analysis(
        **common_kwargs,
        selected_runs=selected_runs,
        group_by=["treatment"],
        unit_of_analysis="subject",
        compute_psth_significance=True,
    )
    return str(input_root), sessions


def _group_labeling_template(*, input_root: str, sessions: list[str]) -> BasicTemplate:
    """The Label Groups page over the experiment's sessions, grouping by treatment with the subject as the unit."""
    return GroupLabelingPage(
        input_root_folder=input_root,
        output_root_folder=default_output_root_folder(base_dir=input_root),
        session_folders=sessions,
        selected_runs={session: ["1"] for session in sessions},
        group_by=pn.widgets.MultiChoice(name="Group By", options=[], value=["treatment"]),
        unit_of_analysis=pn.widgets.Select(
            name="Unit of Analysis", options=[SESSION_UNIT, "subject"], value="subject"
        ),
    ).build_template()


def screenshot_group_session_table(page: Page, tmp_path: Path) -> None:
    """How-to: the Label Groups page with every session's subject and treatment filled in, grouped by treatment."""
    input_root, sessions = _group_experiment(tmp_path)
    url = _serve(_group_labeling_template(input_root=input_root, sessions=sessions))

    page.set_viewport_size(WIDE_VIEWPORT)
    page.goto(url)
    table = page.locator(".guppy-spreadsheet").first
    table.wait_for()
    page.wait_for_timeout(1500)
    box = table.bounding_box()
    # Start below the page's own header, which the homepage replaces with its tab bar.
    header = page.locator("#header").bounding_box()
    top = header["y"] + header["height"]
    page.screenshot(
        path=OUTPUT_DIR / "group_session_table.png",
        clip={"x": 0, "y": top, "width": WIDE_VIEWPORT["width"], "height": box["y"] + box["height"] + 20 - top},
    )
    print("Saved group_session_table.png")

    page.set_viewport_size(VIEWPORT)
    pn.state.kill_all_servers()


def screenshot_group_significance_testing(page: Page, tmp_path: Path) -> None:
    """How-to: the Home tab's Significance Testing section, grouping by treatment with the subject as the unit."""
    input_root, _ = _group_experiment(tmp_path)
    template = build_homepage(
        input_root_folder=input_root, output_root_folder=default_output_root_folder(base_dir=input_root)
    )
    template._widgets["group_by"].value = ["treatment"]
    template._widgets["unit_of_analysis"].value = "subject"
    template._hooks["getInputParameters"].__self__.computePsthSignificance.value = True
    url = _serve(template)

    # Tall enough that the Parameter Selection card lays out down to Significance Testing without scrolling.
    page.set_viewport_size({"width": WIDE_VIEWPORT["width"], "height": 4500})
    page.goto(url)
    page.get_by_text("Parameter Selection").first.click()
    heading = page.get_by_text("Significance Testing", exact=True).first
    heading.wait_for()
    page.wait_for_timeout(1500)
    heading_box = heading.bounding_box()
    button_box = page.get_by_text("+ Add Comparison").first.bounding_box()
    left = heading_box["x"] - 24
    top = heading_box["y"] - 18
    page.screenshot(
        path=OUTPUT_DIR / "group_significance_testing.png",
        clip={
            "x": left,
            "y": top,
            "width": WIDE_VIEWPORT["width"] - left,
            "height": button_box["y"] + button_box["height"] + 24 - top,
        },
    )
    print("Saved group_significance_testing.png")

    page.set_viewport_size(VIEWPORT)
    pn.state.kill_all_servers()


def _group_visualization_url(tmp_path: Path) -> str:
    """Serve the Visualization page over the experiment's drug and saline groups, as Step 5 opens it for them."""
    input_root, _ = _group_experiment(tmp_path)
    groups_folder = Path(default_output_root_folder(base_dir=input_root)) / "groups" / "treatment"
    output_folders = [
        OutputFolder(
            path=str(groups_folder / f"{treatment}_group"),
            label=f"groups/treatment/{treatment}_group",
            events=["reward"],
            available_metrics=["z_score"],
        )
        for treatment in ("drug", "saline")
    ]

    def build_template() -> BasicTemplate:
        template = pn.template.BootstrapTemplate(title="GuPPy — Visualization")
        template.main.append(
            VisualizationPage(
                output_folders=output_folders,
                x_min=-10.0,
                x_max=20.0,
                comparison_folders=[str(groups_folder / "drug_vs_saline_comparison")],
            ).layout
        )
        return template

    port = scanPortsAndFind()
    pn.serve({"/": build_template}, port=port, show=False, threaded=True)
    _wait_for_port(port)
    return f"http://localhost:{port}"


def screenshot_group_comparison(page: Page, tmp_path: Path) -> None:
    """How-to: the PSTH Comparisons tab's Group A vs Group B card, comparing the drug and saline groups."""
    url = _group_visualization_url(tmp_path)

    # Tall enough that the card's three plots lay out without scrolling.
    page.set_viewport_size({"width": WIDE_VIEWPORT["width"], "height": 3000})
    page.goto(url)
    page.get_by_text("PSTH Comparisons").first.wait_for()
    page.get_by_text("PSTH Comparisons").first.click()
    title = page.get_by_text("Group A vs Group B", exact=True).first
    title.wait_for()
    page.wait_for_timeout(4000)
    title_box = title.bounding_box()
    # The card's plots are the canvases below its title; the last of them ends the card.
    canvas_bottoms = [
        box["y"] + box["height"]
        for box in (canvas.bounding_box() for canvas in page.locator("canvas").all())
        if box is not None and box["y"] > title_box["y"]
    ]
    left = title_box["x"] - 40
    top = title_box["y"] - 14
    page.screenshot(
        path=OUTPUT_DIR / "group_comparison.png",
        clip={"x": left, "y": top, "width": WIDE_VIEWPORT["width"] - left, "height": max(canvas_bottoms) + 30 - top},
    )
    print("Saved group_comparison.png")

    page.set_viewport_size(VIEWPORT)
    pn.state.kill_all_servers()


def screenshot_raw_data_view(page: Page, tmp_path: Path) -> None:
    """Tutorial Step 2: the Raw Data results tab Read Raw Data opens when it finishes.

    Labels and reads the tutorial's sample session headlessly, so the traces and reward
    times are the ones a reader following the tutorial sees.
    """
    base_dir = tmp_path / "raw_data_view"
    session = base_dir / SAMPLE_DATA_DIR.name
    shutil.copytree(SAMPLE_DATA_DIR, session)
    step1(
        base_dir=str(base_dir),
        selected_folders=[str(session)],
        store_id_to_store_label={
            "Sample_Control_Channel": "control_A",
            "Sample_Signal_Channel": "signal_A",
            "Sample_TTL": "RewardPort",
        },
    )
    run_folder = locate_run_folder(session=str(session))
    step2(
        base_dir=str(base_dir),
        selected_folders=[str(session)],
        selected_runs={str(session): [parse_run_name(run_folder)]},
    )

    template = pn.template.BootstrapTemplate(title="Raw Data")
    template.main.append(build_raw_data_view_page(run_folders=[run_folder]))
    url = _serve(template)

    page.set_viewport_size({"width": 1280, "height": 1000})
    page.goto(url)
    page.get_by_text("Recording Site").first.wait_for()
    page.wait_for_timeout(3000)
    page.screenshot(path=OUTPUT_DIR / "04b_raw_data_view.png", full_page=False)
    print("Saved 04b_raw_data_view.png")

    page.set_viewport_size(VIEWPORT)
    pn.state.kill_all_servers()


def screenshot_label_stores_configured(page: Page, tmp_path: Path) -> None:
    """Screenshot 2b: the Label Stores page after clicking Select Stores.

    Shows the Label Stores panel with one row per channel
    (Type dropdown + Name text field), which is the state the user
    needs to fill out.

    We build the configured state directly instead of driving the UI:
    pre-setting ``cross_selector.value`` does not propagate to served
    Panel sessions, and clicking the button via Playwright fires the
    callback while the cross-selector is empty, which leaves the
    Label Stores pane invisible. Constructing the selector
    here and calling ``configure_store_ids`` ourselves bypasses both.
    """
    events = ["Sample_Control_Channel", "Sample_Signal_Channel", "Sample_TTL"]

    selector = StoreLabelingSelector(allnames=events)
    selector.cross_selector.value = events
    selector.set_change_widgets(events)
    selector.store_ids = events
    selector.configure_store_ids(store_id_to_store_labels={})

    template = pn.template.BootstrapTemplate(
        title="Label Stores - sample_data_csv_1"
    )
    template.main.append(selector.widget)
    url = _serve(template)

    page.goto(url)
    page.get_by_text("Label Stores").first.wait_for()
    page.wait_for_timeout(1500)
    page.screenshot(
        path=OUTPUT_DIR / "02b_label_stores_configured.png", full_page=False
    )
    print("Saved 02b_label_stores_configured.png")

    pn.state.kill_all_servers()


def screenshot_visualization(page: Page, tmp_path: Path) -> None:
    """Screenshot 3: the Visualization Dashboard with a synthetic PSTH."""
    events = ["RewardPort"]
    n_timepoints = 30
    timestamps = np.linspace(-10.0, 20.0, n_timepoints)
    columns = [
        "trial_1",
        "trial_2",
        "trial_3",
        "bin_1",
        "timestamps",
        "mean",
        "err",
        "bin_err_1",
    ]

    def make_df() -> pd.DataFrame:
        return pd.DataFrame(
            {
                col: (timestamps if col == "timestamps" else np.zeros(n_timepoints))
                for col in columns
            }
        )

    df_new = pd.concat([make_df() for _ in events], keys=events, axis=1)

    plotter = ParameterizedPlotter(
        event_selector_objects=events,
        event_selector_heatmap_objects=events,
        selector_for_multipe_events_plot_objects=events,
        color_map_objects=["plasma", "viridis"],
        x_objects=["timestamps"],
        y_objects=["trial_1", "mean"],
        heatmap_y_objects=["1 - trial_1", "All"],
        psth_y_objects=None,
        filepath=str(tmp_path),
        columns_dict={e: columns for e in events},
        df_new=df_new,
        x_min=-10.0,
        x_max=20.0,
    )
    dashboard = VisualizationDashboard(
        filepath=plotter.filepath,
        plotter=plotter,
        basename="sample_data_csv_1",
        events=events,
        metric="z_score",
        # The tutorial run computes only the z-score, so the metric selector offers it alone.
        available_metrics=["z_score"],
    )
    template = dashboard.build_template()
    url = _serve(template)

    page.goto(url)
    page.get_by_text("PSTH").first.wait_for()
    page.wait_for_timeout(1500)
    page.screenshot(path=OUTPUT_DIR / "03_visualization.png", full_page=False)
    print("Saved 03_visualization.png")

    pn.state.kill_all_servers()


def screenshot_run_name_section(page: Page, *, run_name: str, filename: str) -> None:
    """Screenshot the Label Stores save section with **Create new run** selected.

    Only the save block is in shot, with **Run name** holding ``run_name``.
    """
    selector = StoreLabelingSelector(allnames=["Sample_Control_Channel"])
    selector.run_name.value = run_name

    template = pn.template.BootstrapTemplate(
        title="Label Stores - sample_data_csv_1"
    )
    template.main.append(
        pn.Column(
            selector.mark_down_for_overwrite, selector.overwrite_mode, selector.run_name
        )
    )
    url = _serve(template)

    page.goto(url)
    page.get_by_text("Choose where to save these store labels").first.wait_for()
    page.wait_for_timeout(1000)
    page.screenshot(
        path=OUTPUT_DIR / filename,
        clip={"x": 0, "y": 0, "width": 660, "height": 300},
    )
    print(f"Saved {filename}")


def screenshot_dandi_source_selection(page: Page, tmp_path: Path) -> None:
    """How-to: the DANDI Archive tile selected, and the DANDI panel it reveals below it.

    Assigning ``source_mode`` fires its param watcher synchronously, which swaps the DANDI
    panel in and runs its opening search, so the catalog is populated before the template is
    served (mirroring screenshot_label_stores_configured).

    The roots are pre-selected so Root Folder Selection folds away, which brings the
    Input Folder Selection card, tiles and panel, to the top of the shot.
    """
    template = build_homepage(
        input_root_folder=str(SAMPLE_DATA_DIR.parent),
        output_root_folder=str(tmp_path),
    )
    template._widgets["source_mode"].value = "dandi"
    url = _serve(template)

    page.set_viewport_size(WIDE_VIEWPORT)
    page.goto(url)
    page.get_by_text("DANDI Source").first.wait_for()
    # The search's status line anchors the bottom of the crop, so wait for it rather than
    # for a fixed interval that a slow archive response would outlast.
    page.get_by_text("Select one to see its metadata").first.wait_for(timeout=60000)
    page.wait_for_timeout(1500)
    status_line = page.get_by_text("Select one to see its metadata").first.bounding_box()
    # Start at the homepage's tab strip, so the shot shows the toggle sits on the Home tab.
    top = page.get_by_text("Home", exact=True).first.bounding_box()["y"] - 6
    page.screenshot(
        path=OUTPUT_DIR / "dandi_source_selection.png",
        clip={
            "x": 0,
            "y": top,
            "width": WIDE_VIEWPORT["width"],
            # A few of the table's rows, to show what the search returned.
            "height": status_line["y"] + status_line["height"] + 200 - top,
        },
    )
    print("Saved dandi_source_selection.png")

    page.set_viewport_size(VIEWPORT)
    pn.state.kill_all_servers()


def screenshot_compare_parameters_existing_runs(page: Page) -> None:
    """Screenshot for the compare-parameters tutorial: the run folders to choose between.

    The three runs match what a reader following the tutorial sees: the unnamed run left
    by the first-analysis tutorial, plus the two named ones this tutorial builds. The run
    folders are created in a real output directory beside the sample data, and removed
    afterwards, so the Directory field shows a normal path rather than a temp-dir basename.
    """
    run_names = ("1", "filter_100", "filter_250")
    output_root_folder = SAMPLE_DATA_DIR.parent / "guppy_output"
    mirrored_session = output_root_folder / SAMPLE_DATA_DIR.name
    mirrored_session.mkdir(parents=True, exist_ok=True)
    run_folders = [mirrored_session / f"output_{name}" for name in run_names]
    for run_folder in run_folders:
        run_folder.mkdir(exist_ok=True)

    try:
        # Drive the card directly rather than through the homepage: selecting a run
        # in a served FileSelector takes several dependent clicks, and only this one
        # card is in shot. Assigning the inner cross-selector's value is what moves
        # an entry into the "Selected files" pane; setting FileSelector.value alone
        # updates the parameter without redrawing the panes.
        form = ParameterForm(
            template=pn.template.MaterialTemplate(title="GuPPy: Guided Photometry Analysis in Python"),
        )
        form.input_root_selector.value = [str(SAMPLE_DATA_DIR.parent)]
        form.output_root_selector.value = [str(output_root_folder)]
        form.outputs_selector._directory.value = str(mirrored_session)
        form.outputs_selector._update_files()
        form.outputs_selector._selector.value = [str(run_folders[2])]
        form.output_folder_selection.collapsed = False

        template = pn.template.MaterialTemplate(title="GuPPy: Guided Photometry Analysis in Python")
        template.main.append(form.output_folder_selection)
        url = _serve(template)

        # The card stretches to the page, so the viewport sets how wide it renders.
        page.set_viewport_size({"width": 1060, "height": VIEWPORT["height"]})
        page.goto(url)
        page.get_by_text("Existing Runs (Steps 2–5)").first.wait_for()
        page.wait_for_timeout(1500)
        page.screenshot(
            path=OUTPUT_DIR / "compare_parameters_existing_runs.png",
            clip={"x": 0, "y": 0, "width": 1060, "height": 660},
        )
        print("Saved compare_parameters_existing_runs.png")
        page.set_viewport_size(VIEWPORT)

        pn.state.kill_all_servers()
    finally:
        for run_folder in run_folders:
            run_folder.rmdir()
        mirrored_session.rmdir()
        output_root_folder.rmdir()


def screenshot_dandi_catalog_search(page: Page) -> None:
    """How-to: the catalog's list screen, as it looks when the DANDI source is opened.

    Runs the real opening search against the archive, so the table and the count in shot are
    the archive's own. The verify checkbox is left off, which is how the panel opens: it reads
    every listed dandiset's files and takes minutes.
    """
    browser = DandiSearchPanel()
    browser.open_catalog()

    template = pn.template.BootstrapTemplate(title="Find a fiber photometry dandiset")
    template.main.append(browser.panel)
    url = _serve(template)

    page.set_viewport_size({"width": 1280, "height": 1200})
    page.goto(url)
    page.get_by_text("Search the DANDI Archive").first.wait_for()
    page.wait_for_timeout(2500)
    page.screenshot(
        path=OUTPUT_DIR / "dandi_catalog_search.png",
        clip={"x": 0, "y": 0, "width": 1030, "height": 890},
    )
    print("Saved dandi_catalog_search.png")
    page.set_viewport_size(VIEWPORT)
    pn.state.kill_all_servers()


def screenshot_dandi_dataset_preview(page: Page) -> None:
    """How-to: the preview of the demo asset — its series, channel table and example traces.

    Streams the same asset the live DANDI test pins, so the channel table in shot is the one
    the guide's store-label mapping is taken from.
    """
    pane = DandiPreviewPanel()
    pane.show(
        preview=preview_asset(
            dandiset_id=DANDI_DEMO_DANDISET_ID,
            asset_path=f"{DANDI_DEMO_SUBJECT}/{DANDI_DEMO_ASSET}",
        )
    )

    template = pn.template.BootstrapTemplate(title="NWB file preview")
    template.main.append(pn.Card(pane.panel, title="Preview", width=980))
    url = _serve(template)

    page.set_viewport_size({"width": 1280, "height": 1200})
    page.goto(url)
    page.get_by_text("Store name").first.wait_for(timeout=30000)
    page.wait_for_timeout(3000)
    page.screenshot(
        path=OUTPUT_DIR / "dandi_dataset_preview.png",
        clip={"x": 0, "y": 0, "width": 1030, "height": 800},
    )
    print("Saved dandi_dataset_preview.png")
    page.set_viewport_size(VIEWPORT)
    pn.state.kill_all_servers()


def screenshot_dandi_asset_browser(page: Page) -> None:
    """How-to: the files screen, scanned for photometry with one asset selected.

    Built from the component directly rather than the homepage so the screen is not pushed
    down by the sidebar and card chrome. ``FileSelector`` computes its selected/unselected
    lists at construction, so the widget is built with ``value`` already set and swapped into
    the selector's slot rather than assigned afterwards.

    The dandiset is scanned for fiber photometry first, so the shot shows the state the guide
    describes: the status line reporting what the scan found, the filter switched on, and the
    tree holding only the subject folders that carry traces. The browser is left at the top of
    that tree rather than descended into one subject, because with the filter on a subject
    folder holds a single session and the pane would read as empty.
    """
    selector = DandiFilePanel()
    selector.load_dandiset(DANDI_DEMO_DANDISET_ID)
    selector.scan_assets()
    selector._scan["thread"].join()
    selector._poll_scan()
    mirror_root = selector._current_mirror_root
    file_selector = pn.widgets.FileSelector(
        mirror_root,
        root_directory=mirror_root,
        file_pattern="*.nwb",
        name="NWB Assets",
        value=[str(Path(mirror_root) / DANDI_DEMO_SUBJECT / DANDI_DEMO_ASSET)],
        width=950,
    )
    file_selector._directory.visible = False
    selector._asset_file_selector_slot[:] = [file_selector]

    template = pn.template.BootstrapTemplate(
        title="Input Folder Selection - DANDI source"
    )
    template.main.append(selector.panel)
    url = _serve(template)

    page.set_viewport_size({"width": 1280, "height": 1700})
    page.set_viewport_size(WIDE_VIEWPORT)
    page.goto(url)
    page.get_by_text("Back to Dandisets").first.wait_for()
    page.wait_for_timeout(1500)
    page.screenshot(
        path=OUTPUT_DIR / "dandi_asset_browser.png",
        clip={"x": 0, "y": 55, "width": 1130, "height": 690},
    )
    print("Saved dandi_asset_browser.png")
    page.set_viewport_size(VIEWPORT)


def _metadata_template() -> BasicTemplate:
    """Build the Step 6 form pre-filled from the example metadata, for the how-to figures.

    ``build_metadata_template`` takes each session's channels as an argument, so the form renders
    without a pipeline run behind it: the two channels below stand in for what ``derive_channels``
    would read out of a session's ``storesList.csv``. Each session's saved metadata, the column links
    and a small session table go in a scratch project, where the form reads them from.
    """
    channels = [Channel("dms", "control", "Dv1A"), Channel("dms", "signal", "Dv2A")]
    example = load_yaml(
        str(REPO_ROOT / "tests" / "data" / "fiber_photometry_metadata_example.yaml")
    )
    devices, _rows, scalars = parse_metadata_dict(metadata=example, channels=channels)
    channel_rows = [
        {
            "excitation_wavelength_in_nm": 405.0,
            "emission_wavelength_in_nm": 525.0,
            "indicator": "dms_green_fluorophore",
            "optical_fiber": "optical_fiber",
            "excitation_source": "excitation_source_isosbestic_control",
            "photodetector": "photodetector",
        },
        {
            "excitation_wavelength_in_nm": 465.0,
            "emission_wavelength_in_nm": 525.0,
            "indicator": "dms_green_fluorophore",
            "optical_fiber": "optical_fiber",
            "excitation_source": "excitation_source_calcium_signal",
            "photodetector": "photodetector",
        },
    ]
    scalars = {
        **scalars,
        "session_description": "Fiber photometry recording during RI30 training.",
        "lab": "Lerner Lab",
        "institution": "Northwestern University",
        "species": "Mus musculus",
        "experimenter": ["Doe, Jane"],
    }
    output_root_folder = Path(tempfile.mkdtemp())
    session_names = ["mouse1/day1", "mouse1/day2", "mouse2/day1", "mouse2/day2"]
    write_session_table(
        output_root_folder=str(output_root_folder),
        table=pd.DataFrame(
            {
                "session": session_names,
                "subject": ["mouse1", "mouse1", "mouse2", "mouse2"],
                "sex": ["M", "M", "F", "F"],
                "condition": ["saline", "drug", "saline", "drug"],
                "start_time": [
                    "2018-10-30T10:33:32-05:00",
                    "2018-10-31T10:41:07-05:00",
                    "2018-10-30T11:52:15-05:00",
                    "2018-10-31T12:03:48-05:00",
                ],
            }
        ),
    )
    column_mapping = {
        "NWBFile": {"session_start_time": "start_time"},
        "Subject": {"subject_id": "subject", "sex": "sex"},
    }
    metadata = build_metadata_dict(
        devices=devices,
        channel_rows=channel_rows,
        scalars=scalars,
        channels=channels,
        session_table_columns=column_mapping,
    )
    table = read_session_table(output_root_folder=str(output_root_folder)).set_index("session")
    for name in session_names:
        (output_root_folder / name / "output_1").mkdir(parents=True)
        dump_yaml(
            metadata=session_file(
                metadata=metadata, session=name, channels=channels, session_values=table.loc[name].to_dict()
            ),
            path=metadata_yaml_path(run_folder=str(output_root_folder / name / "output_1")),
        )
    Path(metadata_columns_path(output_root_folder=str(output_root_folder))).write_text(json.dumps(column_mapping))
    sessions = [
        MetadataSession(
            session_path=str(output_root_folder / name),
            key=name,
            run_folder=str(output_root_folder / name / "output_1"),
            label=f"{name} (1)",
            channels=channels,
            require_session_start_time=True,
        )
        for name in session_names
    ]
    return build_metadata_template(
        sessions=sessions, input_root_folder=str(output_root_folder), output_root_folder=str(output_root_folder)
    )


def _card_top(page: Page, title: str) -> float:
    """Y coordinate of a Panel Card's header, located by its title.

    Matched on the header element rather than the title text, because the form's intro
    paragraph names several of the cards in bold and would otherwise match first.
    """
    header = page.locator(".card-header").filter(has_text=title).first
    header.wait_for(timeout=15000)
    return header.bounding_box()["y"]


def screenshot_input_metadata(page: Page) -> None:
    """How-to: the top of the Step 6 form, down to the end of the Core NWB Metadata card."""
    pn.extension(notifications=True)
    url = _serve(_metadata_template())
    page.set_viewport_size({"width": VIEWPORT["width"], "height": 2200})
    page.goto(url)
    page.get_by_text("NWB Metadata").first.wait_for()
    page.wait_for_timeout(1500)
    page.screenshot(
        path=OUTPUT_DIR / "input_metadata.png",
        clip={
            "x": 0,
            "y": 0,
            "width": VIEWPORT["width"],
            "height": _card_top(page, "Optical Hardware") - 8,
        },
    )
    print("Saved input_metadata.png")

    page.set_viewport_size(VIEWPORT)
    pn.state.kill_all_servers()


def screenshot_input_metadata_channels(page: Page) -> None:
    """How-to: the Step 6 channel section.

    The channel card sits well below the fold, so the card element is screenshotted
    directly: that scrolls it into view and sizes the image to the card, where a clipped
    page screenshot would have to address a point outside the viewport.
    """
    pn.extension(notifications=True)
    url = _serve(_metadata_template())
    page.set_viewport_size({"width": VIEWPORT["width"], "height": 1400})
    page.goto(url)
    page.get_by_text("NWB Metadata").first.wait_for()
    page.wait_for_timeout(1500)
    card = page.locator(".card").filter(has_text="Fiber Photometry Channels").first
    card.wait_for(timeout=15000)
    card.screenshot(path=OUTPUT_DIR / "input_metadata_channels.png", timeout=30000)
    print("Saved input_metadata_channels.png")

    page.set_viewport_size(VIEWPORT)
    pn.state.kill_all_servers()


def main() -> None:
    """Launch a headless browser and regenerate every tutorial screenshot in order."""
    import tempfile

    from playwright.sync_api import sync_playwright

    with sync_playwright() as p, tempfile.TemporaryDirectory() as tmp:
        browser = p.chromium.launch()
        tmp_path = Path(tmp)
        # The root folders GuPPy remembers decide whether the Root Folder Selection
        # card opens itself, so point the settings at the temp dir: every shot is then
        # of a first-time page rather than of whoever ran the script last.
        os.environ[SETTINGS_PATH_VARIABLE] = str(tmp_path / "settings.json")
        shots = [
            lambda page: screenshot_homepage(page),
            lambda page: screenshot_sidebar(
                page,
                "import_custom_events_button.png",
                top_label="Import Custom Events (optional)",
                bottom_label="Step 2: Read Raw Data",
            ),
            lambda page: screenshot_import_custom_events(page),
            lambda page: screenshot_data_selection(page, tmp_path),
            lambda page: screenshot_parameters(page, tmp_path),
            lambda page: screenshot_dandi_source_selection(page, tmp_path),
            lambda page: screenshot_dandi_catalog_search(page),
            lambda page: screenshot_dandi_dataset_preview(page),
            lambda page: screenshot_dandi_asset_browser(page),
            lambda page: screenshot_label_stores(page, tmp_path),
            lambda page: screenshot_label_stores_configured(page, tmp_path),
            lambda page: screenshot_sidebar(
                page,
                "04_read_progress.png",
                top_label="Step 1: Label Stores",
                bottom_label="Select Artifact Windows (optional)",
                running="read_rawData",
                opened=("open_label_stores",),
            ),
            lambda page: screenshot_raw_data_view(page, tmp_path),
            lambda page: screenshot_sidebar(
                page,
                "05_preprocess_progress.png",
                top_label="Step 1: Label Stores",
                bottom_label="Select Artifact Windows (optional)",
                running="preprocess",
                done=("read_rawData",),
                opened=("open_label_stores",),
            ),
            lambda page: screenshot_sidebar(
                page,
                "06_psth_progress.png",
                top_label="Step 4: PSTH Computation",
                bottom_label="Run Steps 2–4 (optional)",
                running="psth_computation",
                viewport_height=1200,
            ),
            lambda page: screenshot_sidebar(
                page,
                "select_artifact_windows_button.png",
                top_label="Step 3: Preprocess",
                bottom_label="Step 4: PSTH Computation",
                include_bottom_label=True,
                viewport_height=1200,
            ),
            lambda page: screenshot_select_artifact_windows(page, tmp_path),
            lambda page: screenshot_sidebar(
                page,
                "tonic_analysis_button.png",
                top_label="Step 3: Preprocess",
                bottom_label="Run Steps 2–4 (optional)",
                viewport_height=1200,
            ),
            lambda page: screenshot_tonic_analysis(page, tmp_path),
            lambda page: screenshot_tonic_results(page, tmp_path),
            lambda page: screenshot_covariate_label_stores(page),
            lambda page: screenshot_covariate_correlations(page, tmp_path),
            lambda page: screenshot_visualization(page, tmp_path),
            lambda page: screenshot_run_name_section(
                page, run_name="filter_250", filename="compare_parameters_run_name.png"
            ),
            lambda page: screenshot_run_name_section(page, run_name="1", filename="combine_data_run_name.png"),
            lambda page: screenshot_compare_parameters_existing_runs(page),
            lambda page: screenshot_sidebar(
                page,
                "group_analysis_button.png",
                top_label="Label Groups (optional)",
                bottom_label="Step 5: Visualization",
                viewport_height=1800,
            ),
            lambda page: screenshot_group_session_table(page, tmp_path),
            lambda page: screenshot_group_significance_testing(page, tmp_path),
            lambda page: screenshot_group_comparison(page, tmp_path),
            lambda page: screenshot_sidebar(
                page,
                "export_to_nwb_button.png",
                top_label="Step 5: Visualization",
                bottom_label=None,
                viewport_height=1800,
            ),
            lambda page: screenshot_sidebar(
                page,
                "export_to_nwb_progress.png",
                top_label="Step 5: Visualization",
                bottom_label=None,
                running="export_nwb",
                viewport_height=1800,
            ),
            lambda page: screenshot_input_metadata(page),
            lambda page: screenshot_input_metadata_channels(page),
        ]
        # Each shot gets its own browser page: a page left on a heavy view (the DANDI browser,
        # the datashaded traces) can stall the next navigation past Playwright's timeout.
        for shot in shots:
            page = browser.new_page(viewport=VIEWPORT)
            shot(page)
            page.close()

        browser.close()

    print(f"\nAll screenshots saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    # Each page is served from a background thread, so an error part-way through would leave
    # the process running; stopping the servers lets it exit with the traceback instead.
    try:
        main()
    finally:
        pn.state.kill_all_servers()
