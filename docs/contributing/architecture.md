# Architecture

GuPPy is organized into seven packages under `src/guppy/`, each owning one concern. Reading raw
acquisition files, computing a z-score, drawing a trace, and deciding what happens when you click
**Preprocess** are four separate jobs, and they live in four separate places. Once you know which
package owns the thing you want to change, you usually only need to read one of them.

```{image} ../_static/images/guppy_architecture_light.svg
:alt: A tree diagram rooted at the GuPPy name, branching to seven cards, one per package under src/guppy. The top row holds orchestration (the five-step pipeline: label stores, read raw data, preprocess, compute PSTH, visualize), extractors (acquisition readers for TDT, Doric, Neurophotometrics, CSV, NWB/DANDI, plus format auto-detection), analysis (signal processing: artifact removal, control-channel fit, delta-F-over-F and z-score, PSTH and peak/AUC, transient detection, cross-correlation), and visualization (HoloViews overlays: control and signal traces, artifact window spans, transient peak overlays, datashaded rendering). The bottom row holds frontend (the Panel GUI: sidebar and folder select, parameter forms, store-label selector, artifact editor, visualization dashboard), utils (shared substrate: HDF5 read/write, run-folder discovery, progress reporting, input validation), and testing (the headless API: step1 through step5, consistency checks, mock extractors).
:class: only-light
:align: center
```

```{image} ../_static/images/guppy_architecture_dark.svg
:alt: A tree diagram rooted at the GuPPy name, branching to seven cards, one per package under src/guppy. The top row holds orchestration (the five-step pipeline: label stores, read raw data, preprocess, compute PSTH, visualize), extractors (acquisition readers for TDT, Doric, Neurophotometrics, CSV, NWB/DANDI, plus format auto-detection), analysis (signal processing: artifact removal, control-channel fit, delta-F-over-F and z-score, PSTH and peak/AUC, transient detection, cross-correlation), and visualization (HoloViews overlays: control and signal traces, artifact window spans, transient peak overlays, datashaded rendering). The bottom row holds frontend (the Panel GUI: sidebar and folder select, parameter forms, store-label selector, artifact editor, visualization dashboard), utils (shared substrate: HDF5 read/write, run-folder discovery, progress reporting, input validation), and testing (the headless API: step1 through step5, consistency checks, mock extractors).
:class: only-dark
:align: center
```

Dependencies run one way. `frontend` and `orchestration` sit at the top and call down into
`extractors`, `analysis`, and `visualization`, which never call back up. `utils` sits underneath
everything. Nothing in `analysis` knows that a GUI exists.

## The packages

### `orchestration/`

Coordinates the pipeline. One module per step, each exposing a worker function that takes a single
`inputParameters` dictionary — the same dictionary that gets snapshotted to
`GuPPyParamtersUsed.json` in every output folder.

[`home.py`](https://github.com/LernerLab/GuPPy/blob/main/src/guppy/orchestration/home.py) is the
entry point: `build_homepage()` assembles the Panel template, collects parameters from the form, and
wires each sidebar button to its worker. It also exposes `template._hooks` and `template._widgets`,
which is how the test suite drives the app without a browser.

Orchestration is also where **pre-execution validation** belongs — the checks that depend on several
parameters at once, or on what is already on disk (store-labeling consistency, peak-window ordering,
whether step 4 actually produced the metric you asked to plot). Running them upfront in the worker
means a user sees the error before a progress bar starts moving.

A failure in one session must not stop the others. Preprocess, Remove Artifacts and PSTH
Computation get this from `run_for_each_session()` in their `run_*_step` entry point, which calls
the worker once per session; Read Raw Data instead isolates each session's pre-flight and pool tasks
inside its worker, so its pool keeps reading several sessions at once. Parameter checks that do not
depend on a session's data run once before the sessions do.

### `extractors/`

Reads raw acquisition data. Every reader subclasses `BaseRecordingExtractor` and implements the same
five required methods — `discover_events_and_flags()`, `read()`, `save()`, `count_samples()`, and
`stub()` — so the rest of the codebase never branches on acquisition format.

Supported formats: `TdtRecordingExtractor`, `DoricRecordingExtractor`, `NpmRecordingExtractor`,
`PyPhotometryRecordingExtractor`, `CsvRecordingExtractor`, `NwbRecordingExtractor`, and
`DandiNwbRecordingExtractor` for streaming straight from the DANDI Archive.

A session folder does not have to be a single format. `detect_acquisition_formats()` reports every
format present, and
[`read_raw_data.py`](https://github.com/LernerLab/GuPPy/blob/main/src/guppy/orchestration/read_raw_data.py)
maps each event to the extractor that owns it, then issues one batched `read()` per extractor — which
is how a TDT recording with TTLs in a sidecar CSV works.

### `analysis/`

The signal processing itself: timestamp correction, control-channel fitting, ΔF/F and z-score,
artifact removal, PSTH computation, peak and AUC metrics, cross-correlation, transient detection, and
group averaging.

These are plain functions over NumPy arrays. They take data and parameters, return data, and know
nothing about Panel, progress bars, or which step invoked them. Validation here is limited to the
checks that need a loaded signal — for example, that a baseline window falls inside the recording's
timespan. If you are adding a new computation, this is where the maths goes.

`standard_io.py` and `io_utils.py` sit alongside them and know the pipeline's on-disk conventions:
which HDF5 file a corrected trace lives in, how channel paths map to recording sites.

### `visualization/`

HoloViews overlays for the interactive views: the control/signal/fitted-control traces, the shaded
spans that mark artifact windows, and the detected-peak overlays. These are builder functions that
return HoloViews objects; the page they land on is assembled in `frontend/`.

`shading.py` handles display-time rendering. `shade_trace` wraps a curve in a datashader aggregation
so a multi-million-sample trace stays server-side and re-renders on zoom, which is what keeps
full-length recordings plottable.

`labels.py` names what the plots show. `TIME_LABEL` is the one time axis every trace and PSTH is
drawn against, so plots that share it link their x-axes, and `trace_title` turns a trace's file
name into its plot title, `"Z-Score (dms)"` for `z_score_dms`.

### `frontend/`

The Panel widget components: the sidebar, the folder and run selectors, the parameter form, the
store-label configuration page, the artifact-window editor, the three DANDI panels (see [How the
DANDI browser works](dandi.md)), and the Visualization page, which builds one output folder's
dashboard at a time and follows it with the Across Runs and Group Comparisons tabs. Each is a class
that builds its own widgets and exposes their values.

Validation at this layer covers only what the form can judge by itself — a required folder that was
not selected, a missing DANDI URI. Anything needing cross-parameter context belongs in orchestration
instead.

A few modules hold the pieces the pages share, so every page is laid out and set the same way:

- `typography.py` sets the type: the bundled Inter and JetBrains Mono fonts, the four text sizes
  and two weights, and `title_case` for labels, buttons and options.
- `plot_card.py` lays out a plot: a short note, one toolbar of labeled fields (`toolbar_field`)
  that wraps in a narrow window, then the plot. A Run Folder dropdown takes its width from its
  longest label (`run_folder_width`). A tab or page with several plots puts each in a
  homepage card (`plot_card`), and one with a single plot uses the same layout with no card
  (`plot_page`). A picker that chooses what a plot shows sits beside it (`plot_with_side_panel`).
- `side_panel_split.py` is that side panel: a handle between the plot and the panel drags to
  resize the panel and hides it with its button.
- `row_controls.py` holds the column headings and delete button of the editable tables, such as
  the artifact windows, the tonic epochs and the custom events.
- `spreadsheet.py` is the spreadsheet grid of the Label Groups page, a Panel `JSComponent` over
  the jspreadsheet CE library, restyled to match the app in `spreadsheet_assets/spreadsheet.css`.
  Its source is `spreadsheet_assets/spreadsheet.js`, and the app loads
  the compiled `spreadsheet_assets/spreadsheet.bundle.js`, which carries the library so the grid
  works offline. After changing the source, rebuild the bundle with
  `panel compile src/guppy/frontend/spreadsheet.py`, which needs Node.js and `esbuild`.
- `tile_toggle.py` draws a choice between a few options as tiles, each with an icon and the color
  it takes when selected: full tiles with a one-line description for the homepage's Data Source,
  and compact one-line tiles at dropdown height for a toolbar, such as the Drag Gesture toggle.

The folder and run selectors start in the user's home directory. Choosing an input root folder
re-points the session selector into it, which is how the testing API and the screenshot scripts
land the pickers on their own data.

### `utils/`

The shared substrate. `_hdf5_io.py` holds the low-level HDF5 read and write primitives; `utils.py`
handles run-folder discovery and naming; `progress.py` provides the step progress reporter and the
`@step_error_handler` decorator that surfaces a failed step in the GUI; `session_failures.py` lets a
step run past a failing session, collecting each failure and raising one `SessionFailureError` that
names them all once the other sessions are done; `validation.py` holds the
validation helpers reused across layers (`validate_window_bounds`, `validate_peak_windows`,
`validate_required_folder_selection`, and friends).

Three DANDI modules sit here too, as the archive-side counterpart to the DANDI extractor, forming
a pipeline in which each imports only the one before it. `dandi_search.py` reports what the archive
says about dandisets and their assets; `dandi_filter.py` reads those assets' bytes to decide which
of them, and which whole dandisets, hold photometry GuPPy can read; `dandi_preview.py` opens one
asset and reports what it holds in detail. The split is forced by the archive: DANDI's structured
metadata carries no notion of fiber photometry, so the search can only propose candidates and
anything authoritative has to be read out of the files. See [DANDI browser](dandi.md)
for the reading strategy that makes that affordable.

### `testing/`

The harness the test suite uses to run the pipeline without a browser.
[`api.py`](https://github.com/LernerLab/GuPPy/blob/main/src/guppy/testing/api.py) exposes `step1()`
through `step5()` plus `save_parameters_snapshot()` and `import_custom_events()`, each keyword-only.
They mirror the production call chain — build the page context, collect input parameters, call the
worker — so a test exercises the same code path a click does. Alongside them, `consistency.py`
handles regression comparisons and `mock_recording_extractor.py` provides a reader for tests that
have no real recording.

### The package root

Three modules sit directly under `src/guppy/`: `main.py` (the `guppy` console entry point),
`app.py` (serves the Panel application), and `logging_config.py` (log setup, including the
`guppy --export-logs` bundle).

## Where each step lives

| Step | Module | Worker |
|---|---|---|
| 1 — Label Stores | `orchestration/store_labeling.py` | `orchestrate_store_labeling_page` |
| 2 — Read Raw Data | `orchestration/read_raw_data.py` | `orchestrate_read_raw_data` |
| 3 — Preprocess | `orchestration/preprocess.py` | `extractTsAndSignal` |
| 4 — PSTH Computation | `orchestration/psth.py`, `orchestration/transients.py` | `orchestrate_psth`, `executeFindFreqAndAmp` |
| 5 — Visualization | `orchestration/visualize.py` | `visualizeResults` |
| *optional* — Import Custom Events | `orchestration/import_custom_events.py` | `orchestrate_custom_events_page` |
| *optional* — Select Artifact Windows | `orchestration/select_artifact_windows.py` | `orchestrate_select_artifact_windows` |
| *optional* — Remove Artifacts | `orchestration/preprocess.py` | `removeArtifactsFromSignal` |
| *optional* — Tonic Analysis | `orchestration/tonic_analysis.py` | `orchestrate_tonic_analysis` |
| *optional* — Run Steps 2–4 | `orchestration/run_through.py` | `run_steps_2_to_4` (steps 2–4 over every selected run) |
| *optional* — Label Groups | `orchestration/group_labeling.py` | `orchestrate_group_labeling_page` |
| *optional* — Group Analysis | `orchestration/group_analysis.py` | `orchestrate_group_analysis` |

Saving the parameters is not a step of its own. `orchestration/save_parameters.py` is called by each
worker, so `GuPPyParamtersUsed.json` in an output folder always reflects the configuration that
produced it. When the Parameter Selection card is set to Run From Assignments
(`parameter_mode == "assigned"`), `split_by_assigned_parameters` in
`orchestration/assigned_parameters.py` reads each selected run's `GuPPyAssignedParameters.json`
and divides the step's input parameters into one copy per distinct set. `save_parameters` and the
Preprocess, Remove Artifacts, transient and PSTH workers then run once per copy. In Assign to Runs
(`parameter_mode == "assign"`) the sidebar's step buttons are turned off and the split refuses to run.

Each step that leaves results on disk also records when it finished in the `completed_steps.json` of
every folder it worked on, through `utils/completed_steps.py`. A worker clears its entry when it
starts and writes it when it succeeds, and the pages that save from the main area write theirs on
save. `UPSTREAM_STEPS` in that module says which steps read each step's outputs. The sidebar reads
the records of the selected run and group folders whenever the selection changes or a step finishes,
and marks a step out of date when any step upstream of it finished more recently. The homepage's
Session Status card (`frontend/session_status.py`) reads the same records one run at a time, for
every run of the selected sessions, and re-reads them when the sessions, the roots or the run
selection change or a step finishes.

## Adding a new acquisition format

The most common extension is a new reader. See
[Adding a new acquisition format](new_recording_format.md) for the full extractor contract and the
end-to-end registration checklist.
