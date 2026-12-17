# Input parameter reference

Every parameter the GuPPy GUI exposes, organized to match what you see on screen. The page mirrors the homepage top to bottom: the four cards that hold parameters (**Root Folder Selection**, **Input Folder Selection**, **Output Folder Selection**, **Parameter Selection**) and the titled sections inside each card. The **Session Status** card after them holds no parameters; it shows which steps each run has finished, read from [`completed_steps.json`](outputs.md#step-record-completed_stepsjson). The GUI answers what a single parameter does, through the **?** beside each control; this page is where they are documented together, in relation to each other and in more detail. Each row gives the parameter as it appears in the GUI, a one-line description of what it does, the data type, the default value, and the accepted values or range. Prose paragraphs underneath cover the parameters that need more than a single line. If this is your first time using GuPPy, follow the [Your First Analysis](../tutorials/first_analysis.md) tutorial instead.

The pipeline-step numbering used in this page matches the steps in [Your First Analysis](../tutorials/first_analysis.md): Step 2 (Load the raw data), Step 3 (Preprocess the signal), Step 4 (Compute the PSTH), Step 5 (Visualize the results).

---

## Root Folder Selection

The first card on the homepage. Holds the two folders a project keeps for the life of its analyses, and opens itself while either is unset.

*Used by: Step 1 (which creates the run folders) and every later step that reads them.*

| Parameter | Description | Type | Default | Options / range |
|-----------|-------------|------|---------|-----------------|
| (input root folder browser) | The directory your session folders live under. | path | remembered from the last launch | any directory containing every selected session |
| Output root folder is the same as the input root folder | Point both roots at one folder, so each session's runs are written inside it. | bool | `False` | `True`, `False` |
| (output root folder browser) | The directory the mirrored output tree is written into. | path | remembered from the last launch | any directory |

Both roots rarely change between analyses, so GuPPy remembers them between launches and `guppy --input-root <path> --output-root <path>` sets them at launch, leaving only the session folders to pick each time. Each must name a folder that already exists; GuPPy refuses to start otherwise. Once both are known the card folds away.

**Input Root Folder** is the directory your session folders live under. GuPPy mirrors each session's path below it into the output root folder, so `<input root folder>/subject1/session1` writes its runs to `<output root folder>/subject1/session1`. Naming the root yourself is what makes that mapping predictable — you can read a run folder's path straight off the session's, without knowing what else was selected alongside it. Every selected session has to sit under the root; a session outside it has no place in the mirror, and GuPPy refuses the run rather than guessing one.

**Output Root Folder** is where that mirror is written. Because the mapping depends only on the session and the two roots, two sessions sharing a folder name never collide, and a session's runs stay put however you change the selection between steps. Choosing one is required; GuPPy refuses to start rather than picking a location for you.

**Output root folder is the same as the input root folder** points both roots at one folder, which makes each session mirror onto itself: its run folders are created inside the session folder, so the session travels as one self-contained directory. It also means GuPPy writes into your raw data, which is why it is off by default. Ticking it hides the output-root browser, since there is nothing left to choose.

Only local sessions use the input root folder. A session streamed from DANDI has no local raw data to sit under, so its session folder is created inside the output root folder instead, or inside the input root folder when the two are set to match.

---

## Input Folder Selection

The second card on the homepage, open by default. Selects the session data the pipeline reads.

*Used by: Step 2 (Load the raw data); **Combine Data?** is also read by Steps 3-7.*

| Parameter | Description | Type | Default | Options / range |
|-----------|-------------|------|---------|-----------------|
| Data Source | Local-folder mode vs DANDI streaming. | radio | `Local Folder` | `Local Folder`, `DANDI Archive` |
| Saved Selection / Load Selection | Replaces Selected files with a saved selection. | dropdown | first saved selection | selections saved in the output root folder |
| (session folders browser) | Session folders to analyze. | list of paths | empty | absolute paths to session directories under the input root folder |
| Smart Select Filter (❯❯+) | Limits Smart Select to sessions whose path contains this text. | text | empty | plain text, or a pattern with `*` |
| Smart Select (❯❯+) | Adds the session folders inside the highlighted folders to Selected files. | button | | |
| ❮❮❮ | Empties Selected files. | button | | |
| Save Selection As / Save Selection | Saves Selected files under a name. | text | empty | a plain file name |
| (DANDI selector) | DANDI assets to materialize as sessions. | dict | `None` (local mode) | per-session mapping of `dandi://` URIs |
| Combine Data? | Concatenate two split files into one trace. | bool | `False` | `True`, `False` |

**Data Source** is the pair of tiles at the top of the card. It picks between selecting local session folders from the file browser (the common case) and streaming NWB sessions directly from DANDI, and swaps the card's browser to match. See [Analyze data streamed from the DANDI Archive](../how-to/analyze-dandi-data.md) for the DANDI workflow.

**Session folders** holds the list of session folder paths the pipeline will analyze. Multiple folders are allowed for batch runs, and they do not have to sit side by side: sessions kept in different sub-directories of the input root folder can be analyzed together in a single run, and their differing depths carry straight through into the output tree.

**Smart Select** (`❯❯+`) adds every session folder inside the folders highlighted in File Browser, at any depth, to Selected files; a highlighted folder with no session folder inside it is added as it is. A session folder holds a `.tsq`, `.doric`, `.ppd`, `.nwb`, or `.csv` file and has no session folder inside it; run, group, and hidden folders are not searched. **Smart Select Filter** limits what it adds to sessions whose path below the input root folder contains the text, or matches it when the text has a `*`. `❮❮❮` empties Selected files.

**Save Selection** and **Load Selection** keep named lists of session folders as text files in `guppy_input_folder_selections/` in the output root folder, one session path per line. Loading one replaces Selected files. See [Select many sessions at once](../how-to/select-many-sessions.md).

**DANDI selector** replaces the session-folder browser in DANDI mode. Each selected DANDI asset URI is materialized into a session directory inside the output root folder, and the pipeline records the URI that backed each session.

**Combine Data?** is for the unusual case where one recording session was split across two data files (for example a system that wrote separate files for two halves of a recording). When `True`, the pipeline concatenates the matching channels across both files into a single trace before preprocessing.

---

## Output Folder Selection

The third card on the homepage, collapsed by default. Selects which existing per-session run the later steps read and write. Where those runs live is set in Root Folder Selection, not here.

*Used by: Steps 2–5 (every step that operates on an existing output run: Load the raw data, Preprocess the signal, Compute the PSTH, Visualize the results).*

| Parameter | Description | Type | Default | Options / range |
|-----------|-------------|------|---------|-----------------|
| Run Names for All Sessions | Run names to select across every selected session at once. | list of run names | empty | run names found in any selected session |
| Existing Runs (Steps 2–5) | Existing run directories the later steps act on. | list of paths | empty | one or more run directories, at least one per selected session |

**Existing Runs (Steps 2–5)** lists the run directories that already exist for the selected sessions and lets you pick which run each later step acts on. A run directory is created when you configure channels on the Label Stores page (Step 1); every step from loading the raw data onward then reads and writes the run you select here.

**Run Names for All Sessions** reaches those same directories by name instead of by browsing to them, so one choice covers a whole batch. Step 1 names each run: the run directory `output_1` has the run name `1`. Naming a run selects it in every selected session that has one by that name, and removing the name deselects exactly those — directories you ticked in the browser yourself are left alone either way. The picker offers every run name found in *any* selected session, so a name only some of them have still works; the sessions without it are yours to fill in from the browser.

Changing which sessions are selected does not discard these choices: sessions that stay selected keep the runs you picked for them, and a session you add picks up the run names currently named above.

Steps 2-4 need at least one run per session that has output directories on disk, or they raise a descriptive error before any work starts. Step 5 is the exception: it can visualize groups on their own, so it accepts an empty selection here as long as a column is chosen to group by on the Label Groups page. This is a UI selector, not a saved analysis parameter, so it has no internal name in the index below. To analyze one session under two different parameter sets and compare the results, see [Comparing Two Parameter Sets](../tutorials/compare_parameters.md).

---

## Parameter Selection

The fourth card on the homepage, and the largest, collapsed by default. It holds one column of titled sections, each named for the operation its parameters configure and each stating the pipeline steps that read it, ordered by the step that consumes them. The card is not specific to a single analysis level: several of its sections are read by the Group Analysis step as well.

### Parallel Execution

*Used by: Steps 2 and 4, and the Group Analysis step.*

| Parameter | Description | Type | Default | Options / range |
|-----------|-------------|------|---------|-----------------|
| Number of Cores | How many CPU workers run the pipeline's per-channel steps in parallel. | int | `2` | positive integer, kept below the host's core count |

**Number of Cores** controls the parallelism used during raw-data reading, preprocessing, and PSTH computation, where the pipeline can process channels independently and in parallel. Setting it equal to the number of physical cores on the machine is usually fine; setting it higher than the number of cores does not help.

### Control Channel Fitting

*Used by: Step 3 (Preprocess the signal).*

| Parameter | Description | Type | Default | Options / range |
|-----------|-------------|------|---------|-----------------|
| Isosbestic Control Channel? | Use the isosbestic control channel to remove motion artifacts. | bool | `True` | `True`, `False` |
| Control Channel Fitting Method | How the control channel is fit to the signal before subtraction. | str | `IRWLS` | `IRWLS`, `OLS` |
| Control Fit Window | Whether the control-to-signal fit is estimated over the full trace or a baseline epoch. | str | `Full Trace` | `Full Trace`, `Baseline Epoch` |
| Control Fit Window Start Time (s) | Start of the baseline epoch used to estimate the fit. | int | `0` | seconds, must be `< Control Fit Window End Time` and within the signal's recorded timespan |
| Control Fit Window End Time (s) | End of the baseline epoch used to estimate the fit. | int | `0` | seconds, must be `> Control Fit Window Start Time` and within the signal's recorded timespan |
| Photobleaching Detrend? | Add an exponential decay term to the control fit. | bool | `False` | `True`, `False` |
| Timestamps for Each Control/Signal Pair | Which channel's sample times a control/signal pair is analyzed on. | str | `Signal` | `Signal`, `Control` |

**Isosbestic Control Channel?** declares whether the recording includes an isosbestic control channel. When `True`, preprocessing fits the isosbestic control channel to the signal trace and subtracts the fitted control to remove motion artifacts and photobleaching that affect both wavelengths equally. When `False`, GuPPy synthesizes a stand-in control channel by fitting an exponential decay curve (`a + b·exp(-x/c)`) to the signal itself, then runs the same fit-and-subtract step using this synthetic trace as the control channel that gets fitted and subtracted. Because a synthetic control carries no motion information, this mode removes the photobleaching trend but not motion artifacts. See the [isosbestic correction explainer](../explanation/isosbestic_correction.md) for the underlying biology and math.

**Control Channel Fitting Method** chooses how the control channel is rescaled onto the signal before subtraction. `IRWLS` (the default) uses Iteratively Re-Weighted Least Squares with a Tukey bisquare weighting, a robust regression that down-weights outlier samples (transients, brief wavelength-dependent artifacts) so they do not distort the fit. It is equivalent to ordinary least squares on clean data and more reliable when outliers are present, so it is almost always equal to or better than a plain least-squares fit. `OLS` selects ordinary least-squares regression instead. See the [isosbestic correction explainer](../explanation/isosbestic_correction.md) for details.

**Control Fit Window** chooses which part of the recording the control-to-signal fit is estimated from. `Full Trace` (the default) estimates the fit coefficients over the whole recording, matching prior behavior. `Baseline Epoch` estimates the coefficients from only the window set by **Control Fit Window Start Time (s)** and **Control Fit Window End Time (s)**, then applies those fixed coefficients across the entire recording. Use it when a sustained step-change in the signal — such as a drug injection — would otherwise distort a full-trace fit: fitting on the clean pre-injection window keeps the coefficients stable while the measured control channel continues to correct motion and photobleaching after the injection. This mode requires an isosbestic control channel (**Isosbestic Control Channel?** set to `True`). Both time bounds are in seconds; the validator enforces start < end and that both fall within the signal's recorded timespan, and it reports an error if the window contains no data after artifact removal.

**Photobleaching Detrend?** extends the control fit with an exponential decay term, for the photobleaching the isosbestic control channel does not see. Fitting and subtracting the control cancels the bleaching the two wavelengths share, but the indicator bleaches by its own kinetics as well, and no rescaling of the control can remove that part — on long recordings it survives into the corrected ΔF/F as a slow drift, which confounds any comparison between an early part of the session and a late one. When `True`, the fitted baseline becomes `slope·control + intercept + b·exp(-x/c)` instead of `slope·control + intercept`, and ΔF/F is computed against that. The decay term is part of the fit, so it appears in `cntrl_sig_fit_<recording site>` and in the preprocessing review page. Its time constant is held within the length of the recording, since a decay slower than the recording cannot be measured from it. This parameter requires an isosbestic control channel (**Isosbestic Control Channel?** set to `True`), and requires **Control Channel Fitting Method** to be `OLS` — the decay term makes the fit nonlinear, and the nonlinear fit has no robust variant.

**Timestamps for Each Control/Signal Pair** chooses whose sample times a control/signal pair is analyzed on. It matters for systems that do not sample the two channels at the same moments — Neurophotometrics lights one LED per camera frame, so a 415 nm control and a 470 nm signal sit one frame apart, and pyPhotometry reads its inputs one timer tick apart. Preprocessing puts both channels of a pair on one timeline before fitting, so one channel's sample times stand in for the other's. `signal` (the default) keeps the signal's own sample times, so ΔF/F and z-score are placed where the signal was measured; `control` uses the control's, which reproduces Neurophotometrics results from GuPPy 1.3.0. When the two channels hold different numbers of samples, the longer one is trimmed to the length of the shorter. The choice sets the pair's `timeCorrection_<recording site>` timeline, and every event time downstream is measured against it.

### Signal Filtering

*Used by: Step 3 (Preprocess the signal); the moving-average window is also read by the Group Analysis step when it computes PSTH significance.*

| Parameter | Description | Type | Default | Options / range |
|-----------|-------------|------|---------|-----------------|
| Eliminate First Few Seconds (s) | Drop the LED-warmup transient at the start. | int | `1` | non-negative seconds |
| Window for Moving Average Filter | Width of the smoothing kernel. | int | `100` | positive integer, in samples (not seconds) |

**Eliminate First Few Seconds (s)** drops this many seconds from the start of every recording. The first second or two of fiber-photometry data is usually contaminated by the bright transient when the LED first turns on; this parameter exists to discard that. Default `1` is conservative. It applies the same trim to every session in the batch; to cut deeper into a single recording, mark its opening as an artifact period instead, as described in [Select Artifact Windows](pages/select-artifact-windows.md#period-rows).

**Window for Moving Average Filter** is the width of the moving-average smoothing kernel applied to both control and signal traces during preprocessing, expressed in **samples**, not seconds. The default `100` is appropriate for recordings sampled around 1 kHz; lower it proportionally for slower acquisition rates (for example use `10` for a 100 Hz recording).

### Z-Score Normalization

*Used by: Step 3 (Preprocess) writes the z-score files.*

| Parameter | Description | Type | Default | Options / range |
|-----------|-------------|------|---------|-----------------|
| Z-Score Computation Method | Normalisation formula. | str | `Standard Z-Score` | `Standard Z-Score`, `Baseline Z-Score`, `Modified Z-Score` |
| Baseline Window Start Time (s) | Start of the baseline window for `Baseline Z-Score`. | int | `0` | seconds, must be `< Baseline Window End Time` and within the signal's recorded timespan |
| Baseline Window End Time (s) | End of the baseline window for `Baseline Z-Score`. | int | `0` | seconds, must be `> Baseline Window Start Time` and within the signal's recorded timespan |

**Z-Score Computation Method** picks the normalization formula. `Standard Z-Score` uses the mean and standard deviation across the entire trace. `Baseline Z-Score` uses the mean and standard deviation of a user-specified window (the baseline window parameters below). `Modified Z-Score` uses the median and median absolute deviation, which is robust to outliers and to long tonic shifts. See the [z-score normalization explainer](../explanation/zscore.md) for the formulas and trade-offs.

**Baseline Window Start Time (s)** and **Baseline Window End Time (s)** define the baseline window in seconds. Both default to `0`, which is the sentinel meaning "no window set"; you only need non-zero values when the z-score method is `Baseline Z-Score`. The validator enforces start < end, both finite numbers, and both within the signal's actual timespan, surfacing a descriptive error if any of those conditions fail.

### PSTH Computation

*Used by: Step 4 (Compute the PSTH).*

See the [PSTH explainer](../explanation/psth.md) for what these parameters configure (the peri-event window, event-timestamp deduplication, binning across events) and the reasoning behind the default values.

| Parameter | Description | Type | Default | Options / range |
|-----------|-------------|------|---------|-----------------|
| Z-Score and/or ΔF/F (PSTH) | Metric Step 4 aligns events on. | str | `Z-Score` | `Z-Score`, `ΔF/F`, `Both` |
| Seconds Before 0 | Pre-event window edge. | int | `-10` | typically negative; defines the pre-event window |
| Seconds After 0 | Post-event window edge. | int | `20` | typically positive; defines the post-event window |
| Compute Cross-Correlation? | Cross-correlate PSTHs across recording sites. | bool | `False` | `True`, `False`. Requires at least two distinct signal recording sites; raises `ValueError` otherwise. |
| Time Interval (s) | Minimum spacing for accepted event timestamps. | int | `2` | seconds; bursts of event timestamps closer than this are discarded as duplicates |
| Bin PSTH Trials By | Binning unit (time vs count). | str | `Time (min)` | `Time (min)`, `Number of Trials` |
| Bin Size (min or Trials) | Bin size; `0` disables binning. | int | `0` | `0` disables binning; positive values use the unit selected above |
| Baseline Correction Start Time (s) | Start of the per-event baseline subtraction window. | int | `-5` | seconds, within `[Seconds Before 0, Seconds After 0]` |
| Baseline Correction End Time (s) | End of the per-event baseline subtraction window. | int | `0` | seconds, within `[Seconds Before 0, Seconds After 0]` and `> Baseline Correction Start Time (s)` |

**Z-Score and/or ΔF/F (PSTH)** chooses which metric Step 4 uses to align events. Selecting `Both` writes two complete sets of PSTH outputs, one per metric. See the [z-score normalization explainer](../explanation/zscore.md) for what the z-score is and how it differs from ΔF/F.

**Seconds Before 0** and **Seconds After 0** define the peri-event window. Defaults give a 30-second window from 10 s before to 20 s after each event timestamp.

**Compute Cross-Correlation?** turns on cross-correlation between PSTHs of two distinct signal recording sites, useful for detecting coordinated activity between brain areas. The pipeline raises a descriptive `ValueError` when this is `True` but only one signal recording site is configured. See the [cross-correlation explainer](../explanation/cross_correlation.md) for interpretation guidance.

**Time Interval (s)** suppresses bursts of event timestamps. If two event timestamps in the input are closer than this number of seconds, the second one is dropped before PSTH alignment, preventing double-counted overlapping windows.

**Bin PSTH Trials By** and **Bin Size (min or Trials)** together control binning of the resulting PSTH. With **Bin PSTH Trials By** set to `Time (min)` and the bin size set to `5`, the PSTH is averaged into 5-minute bins along the trial axis; with `Number of Trials` and bin size `10`, bins of 10 trials each. Setting the bin size to `0` disables binning entirely.

**Baseline Correction Start Time (s)** and **Baseline Correction End Time (s)** define a baseline window inside the PSTH window. The mean of each event-aligned trace within this baseline is subtracted from that trace before averaging, removing per-event offsets so that all event-aligned traces are centered on the same baseline.

Set both to `0` to disable baseline correction. If the first event timestamp in the recording is closer to the start of the trace than `Baseline Correction Start Time (s) - Seconds Before 0` seconds, that event is rejected because its baseline window would fall outside the recording.

### Peak and AUC Measurement

*Used by: Step 4 (Compute the PSTH) computes peak amplitude and area under the curve for each window.*

| Parameter | Description | Type | Default | Options / range |
|-----------|-------------|------|---------|-----------------|
| Peak Start Time (s) | Start times for the peak/AUC windows. | list of int | `[-5, 0, 5]` (rows 1-3 of the table; rows 4-10 are NaN) | one or more start times in seconds, within `[Seconds Before 0, Seconds After 0]` |
| Peak End Time (s) | End times paired with the starts. | list of int | `[0, 3, 10]` (rows 1-3 of the table; rows 4-10 are NaN) | one or more end times in seconds, paired with starts |
| AUC Units | Time unit the area under the curve is integrated against. | str | `Samples` | `Samples`, `Seconds` |

The peak / AUC widget is a small table with rows of (start, end) pairs. Each row defines a window inside the PSTH within which GuPPy computes the peak amplitude and area under the curve of the trial-mean trace. Multiple rows let you measure the same PSTH across multiple windows in a single run (for example, an early `[-5, 0]` baseline window, an immediate post-event `[0, 3]` window, and a later `[5, 10]` window). The tabulator widget accepts up to ten rows; rows whose start or end value is NaN are ignored.

**AUC Units** controls the spacing used to integrate each window. `Seconds` reports the area in z-score × seconds (or ΔF/F × seconds), the unit commonly reported in the literature. `Samples` integrates with one-sample spacing instead, so the same response reads larger the faster it was sampled; a 1017 Hz recording gives a value roughly 1000× that of a 1 Hz recording. The choice applies to every `area_*` column in the `peak_AUC_*` outputs and is recorded in `GuPPyParamtersUsed.json`.

---

### Transient Detection

*Used by: Step 4 (Compute the PSTH) runs the transient detector on the corrected signal; Step 5 reads the metric and the transients-as-events switch.*

| Parameter | Description | Type | Default | Options / range |
|-----------|-------------|------|---------|-----------------|
| Z-Score and/or ΔF/F (Transients) | Metric the transient detector operates on. | str | `Z-Score` | `Z-Score`, `ΔF/F`, `Both` |
| Use Transients as Events? | Use each recording site's detected transients as its event timestamps. | bool | `False` | `True`, `False` |
| Transient Detection Method | How a peak qualifies as a transient. | str | `MAD Threshold` | `MAD Threshold`, `Minimum Rise` |
| Minimum Rise | Smallest rise above the preceding local minimum that counts as a transient (`Minimum Rise` only). | float | `2.0` | positive, in the units of the metric |
| Moving Window for Transient Detection (s) | Rolling window for the detector (`MAD Threshold` only). | int | `15` | positive seconds |
| HAFT | Drop excursions above this multiple of MAD before detection (`MAD Threshold` only). | int | `2` | positive integer |
| TD Thresh | Detection threshold, in multiples of MAD above the median (`MAD Threshold` only). | int | `3` | positive integer |

**Z-Score and/or ΔF/F (Transients)** chooses which metric the transient detector operates on. Same `Both` semantics.

**Transient Detection Method** chooses how a peak qualifies as a transient. `MAD Threshold` counts peaks whose height above the median of their moving window exceeds a multiple of that window's noise, using the three parameters below it. `Minimum Rise` counts peaks that rise more than **Minimum Rise** above the local minimum just before them, and ignores the moving window, HAFT and TD Thresh. The [transient detection explainer](../explanation/transient_detection.md) describes both.

**Minimum Rise** is the smallest rise above the preceding local minimum that the `Minimum Rise` method counts as a transient. It is in the units of the metric the detector runs on: percent ΔF/F when **Z-Score and/or ΔF/F (Transients)** is `ΔF/F`, and z-score units when it is `Z-Score`. With `Both`, the same value is applied to each metric.

**Moving Window for Transient Detection (s)** is the rolling window used by the detector, in seconds.

**HAFT** (High Amplitude Filtering Threshold) filters out events whose amplitude exceeds this multiple of the trace MAD above the median. The intent is to drop unrealistically large excursions before transient detection, since those are typically motion or recording artifacts that survived preprocessing.

**TD Thresh** (Transients Detection threshold) is the detection threshold proper: local maxima exceeding this multiple of MAD above the median (computed after the high-amplitude filter) are flagged as transients.

**Use Transients as Events?** is for spontaneous activity, where there is no external event to align to. With it on, the transients detected in each recording site become that recording site's event timestamps, and the PSTH, peak and AUC are computed against them exactly as they would be against a TTL train — no manual export and re-import of an artificial TTL file. One event is produced per metric the detector runs on, named `transients_z_score` and/or `transients_dff` depending on **Z-Score and/or ΔF/F (Transients)**. The peak and AUC windows are then measured relative to each transient's peak, and **Time Interval (s)** in [PSTH Computation](#psth-computation) de-bursts the transient train the same way it de-bursts a TTL train. Cross-correlation is skipped for these events, since each recording site has its own transient times and the two sites therefore share no trials.

### Metric Binning

*Used by: Step 4 (Compute the PSTH), after transient detection.*

| Parameter | Description | Type | Default | Options / range |
|-----------|-------------|------|---------|-----------------|
| Compute Binned Metrics? | Reduce the whole session to one row per fixed time bin. | bool | `False` | `True` / `False` |
| Bin Width (s) | Width of those bins. | int | `120` | positive seconds |

**Compute Binned Metrics?** divides the whole recording into equal time bins and reports, for each bin and each recording site, the mean z-score, the mean ΔF/F and the number of transients detected in it. Use it when you want to relate the signal to something measured on its own fixed schedule across the session — a behavior score rated every couple of minutes, say — rather than to discrete events. The results are written as `binned_metrics_<site>.csv` and `.h5`, and shown on the **Binned** tab in Step 5. Off by default; see the [output data model](outputs.md#step-4-compute-the-psth) for the exact table.

**Bin Width (s)** is how wide each bin is. Bins start at the first corrected timestamp; the last bin is kept even when the session does not divide evenly, so it can be shorter than the rest. Whole seconds only.

If the thing measured on its own schedule was recorded as data rather than watched by eye, label it as a **Behavioral Covariate** in Step 1 and GuPPy will bin it onto the same bins and correlate it against every per-bin metric. That needs no additional parameter — labeling the store is what turns it on — but it does require **Compute Binned Metrics?** to be enabled. See [Correlate a behavioral covariate](../how-to/correlate-behavioral-covariates.md).

### Significance Testing

*Used by: Step 4 (Compute the PSTH), Group Analysis, and Step 5 (Visualization).*

| Parameter | Description | Type | Default | Options / range |
|-----------|-------------|------|---------|-----------------|
| Group By | Columns whose values split the selected sessions into groups. | list | none | `run name` and the session-table columns |
| Unit of Analysis | What one independent sample in a group is. | str | `Session` | `Session` and the session-table columns not grouped by |
| Compute PSTH Significance? | Bootstrap which stretches of the PSTH window are significant. | bool | `False` | `True` / `False` |
| Significance Level (α) | Two-sided threshold the confidence interval is computed at. | float | `0.05` | strictly between 0 and 1 |
| Bootstrap Resamples | How many resamples each interval is built from. | int | `1000` | positive |
| Event A / Event B | Pairs of events to compare against each other. | table | one blank row | event labels from Step 1 |

**Group By** names the columns Group Analysis makes groups by: the selected sessions sharing a value in a column form one group, and each column makes its own groups. The columns come from the session table edited on the Label Groups page, plus `run name`, which makes one group per selected run name. Step 5 opens the groups of the chosen columns alongside the selected runs. See [Analyze a group of sessions](../how-to/group-analysis.md).

**Unit of Analysis** sets what each group treats as one independent sample. With `Session`, each member session is its own unit. With a column such as `subject`, the sessions sharing a value are averaged into one trace before the group's mean and standard error, so the group's *n* is the number of subjects. Groups holding the same units are compared paired. See [Pseudoreplication](../explanation/pseudoreplication.md) for how to choose it.

A group's members must share their values of **Seconds Before 0**, **Seconds After 0**, **Bin PSTH Trials By**, **Bin Size (min or Trials)**, **Compute Binned Metrics?**, **Bin Width (s)**, **Use Transients as Events?**, **Time Interval (s)**, and both **Z-Score and/or ΔF/F** selectors. Group Analysis averages with the members' values of these, not the card's, and refuses a group whose members differ. Every other parameter of Steps 2 to 4, such as the control fit, the filter window or the z-score method, may differ between members. From the card, Group Analysis reads only this section and **Window for Moving Average Filter**. To move a parameter from one list to the other, open an [issue](https://github.com/LernerLab/GuPPy/issues).

**Compute PSTH Significance?** turns on bootstrap significance testing. With it on, every event is tested against zero — "is there a response at all, and when?" — for each recording site and metric. The results are written into `psth_significance_output/` and shown on the **PSTH Comparisons** tab in Step 5. In Group Analysis it also puts a confidence interval on the difference between each pair of groups, shown in that tab's **Group A vs Group B** card. Off by default, since the test adds several seconds per comparison. See the [explainer](../explanation/psth_significance.md) for what the test does and how to read it.

**Significance Level (α)** is the two-sided threshold: `0.05` gives a 95% interval, `0.01` a 99% one. A stricter alpha widens the interval, so fewer stretches clear zero. The value is recorded in each result file alongside the significance flags, since the flags mean nothing without it.

**Bootstrap Resamples** is how many times the trials are resampled to build each interval. More resamples means less run-to-run variation and a proportionally longer run; the default of 1000 is the usual choice for confidence intervals. Note that resolving a two-sided alpha needs at least `2 / alpha` resamples — 40 at `0.05`, 200 at `0.01` — below which the interval comes back narrower than the alpha you asked for, and GuPPy logs a warning saying so.

**Event A / Event B** is the table of pairs to compare against each other, using the event labels assigned in Step 1 (Label Stores). It starts with one blank row; **+ Add Comparison** appends another, and the ✕ beside a row removes it. There is no limit on the number of pairs. Testing against zero needs no configuration because there is only one sensible version of it; which two events are worth contrasting is a scientific judgement, so you name those. Each pair is compared within every recording site and metric present. Leave the table blank to run only the tests against zero.

Comparisons run **inside a single output folder**. In a session run folder the trials are resampled. In a group folder the group's units of analysis, its sessions or subjects, are resampled, and two events are compared paired over the units both hold. Group Analysis also compares every pair of groups made from the same Group By column.

Requires a non-zero **Window for Moving Average Filter**, since the minimum duration of a significant stretch is derived from it.

### Artifact Removal

Artifact removal is not configured from this form. It is handled by two optional steps that run after Step 3 — **Select Artifact Windows** and **Remove Artifacts** — and the removal method is chosen on the Select Artifact Windows page. See [Remove artifacts from a recording](../how-to/artifact-removal.md).

Both settings still appear in `GuPPyParamtersUsed.json` as a record of what was applied to each run:

| Internal name | Meaning | Written by |
|---------------|---------|------------|
| `removeArtifacts` | Whether artifacts were removed from this run. | `False` after Step 3; `True` after Remove Artifacts. |
| `artifactsRemovalMethod` | How the marked periods were applied. | Select Artifact Windows records the method chosen on the page. |

`replace with NaN` (the default) keeps the trace at its original length and masks the marked samples with NaN, which downstream code treats as missing. `concatenate` drops the marked sections and stitches the surviving ones together, so the resulting trace is shorter than the input; it re-times the kept samples onto a new timeline, is unsupported by NWB export, and cannot be combined with cross-correlation.

---

## Internal name index

This index is for readers who arrive with an internal parameter name in hand and need to find the corresponding GUI parameter. That happens in four situations:

- **Reproducing or auditing a past analysis** by reading the `GuPPyParamtersUsed.json` snapshot that GuPPy writes after every run; the JSON is keyed by internal names. Selecting a finished output run in the Output Folder Selection card also reloads this snapshot back into the form, so you can resume a run without the defaults silently overwriting the parameters the earlier steps used.
- **Writing a headless or scripted analysis** against the API in `src/guppy/testing/api.py`, which takes a dict keyed by these names.
- **Debugging a validator or pipeline error**, since error messages cite the internal name (for example `baselineWindowEnd=120 exceeds signal duration 90.5s`).
- **Reading or contributing to the source code**, where parameter accesses go through the internal names.

The table is sorted alphabetically by internal name. Each row links to the section above where the parameter is documented in full. Internal-only keys that have no GUI counterpart (`abspath`) are listed too.

| Internal name | Parameter | Section |
|---------------|-----------|---------|
| `abspath` | (auto-derived; not user-set) | [Input Folder Selection](#input-folder-selection) |
| `artifactsRemovalMethod` | (recorded provenance; set on the Select Artifact Windows page) | [Artifact Removal](#artifact-removal) |
| `auc_units` | AUC Units | [Peak and AUC Measurement](#peak-and-auc-measurement) |
| `baselineCorrectionEnd` | Baseline Correction End Time (s) | [PSTH Computation](#psth-computation) |
| `baselineCorrectionStart` | Baseline Correction Start Time (s) | [PSTH Computation](#psth-computation) |
| `baselineWindowEnd` | Baseline Window End Time (s) | [Z-Score Normalization](#z-score-normalization) |
| `baselineWindowStart` | Baseline Window Start Time (s) | [Z-Score Normalization](#z-score-normalization) |
| `bin_psth_trials` | Bin Size (min or Trials) | [PSTH Computation](#psth-computation) |
| `binnedMetricsWidth` | Bin Width (s) | [Metric Binning](#metric-binning) |
| `combine_data` | Combine Data? | [Input Folder Selection](#input-folder-selection) |
| `computeBinnedMetrics` | Compute Binned Metrics? | [Metric Binning](#metric-binning) |
| `computeCorr` | Compute Cross-Correlation? | [PSTH Computation](#psth-computation) |
| `computePsthSignificance` | Compute PSTH Significance? | [Significance Testing](#significance-testing) |
| `control_fit_method` | Control Channel Fitting Method | [Control Channel Fitting](#control-channel-fitting) |
| `controlFitWindowEnd` | Control Fit Window End Time (s) | [Control Channel Fitting](#control-channel-fitting) |
| `controlFitWindowMode` | Control Fit Window | [Control Channel Fitting](#control-channel-fitting) |
| `controlFitWindowStart` | Control Fit Window Start Time (s) | [Control Channel Fitting](#control-channel-fitting) |
| `dandi_uri_map` | (DANDI selector) | [Input Folder Selection](#input-folder-selection) |
| `filter_window` | Window for Moving Average Filter | [Signal Filtering](#signal-filtering) |
| `group_by` | Group By | [Significance Testing](#significance-testing) |
| `highAmpFilt` | HAFT | [Transient Detection](#transient-detection) |
| `input_root_folder` | (input root folder browser) | [Root Folder Selection](#root-folder-selection) |
| `isosbestic_control` | Isosbestic Control Channel? | [Control Channel Fitting](#control-channel-fitting) |
| `mode` | Data Source | [Input Folder Selection](#input-folder-selection) |
| `moving_window` | Moving Window for Transient Detection (s) | [Transient Detection](#transient-detection) |
| `nSecPost` | Seconds After 0 | [PSTH Computation](#psth-computation) |
| `nSecPrev` | Seconds Before 0 | [PSTH Computation](#psth-computation) |
| `numberOfCores` | Number of Cores | [Parallel Execution](#parallel-execution) |
| `output_root_folder` | (output root folder browser) | [Root Folder Selection](#root-folder-selection) |
| `pair_timestamps_channel` | Timestamps for Each Control/Signal Pair | [Control Channel Fitting](#control-channel-fitting) |
| `peak_endPoint` | Peak End Time (s) | [Peak and AUC Measurement](#peak-and-auc-measurement) |
| `peak_startPoint` | Peak Start Time (s) | [Peak and AUC Measurement](#peak-and-auc-measurement) |
| `psthComparisonsA` | Event A (comparison table) | [Significance Testing](#significance-testing) |
| `psthComparisonsB` | Event B (comparison table) | [Significance Testing](#significance-testing) |
| `psthBootstrapResamples` | Bootstrap Resamples | [Significance Testing](#significance-testing) |
| `psthSignificanceAlpha` | Significance Level (α) | [Significance Testing](#significance-testing) |
| `photobleaching_detrend` | Photobleaching Detrend? | [Control Channel Fitting](#control-channel-fitting) |
| `removeArtifacts` | (recorded provenance; not user-set) | [Artifact Removal](#artifact-removal) |
| `selectForComputePsth` | Z-Score and/or ΔF/F (PSTH) | [PSTH Computation](#psth-computation) |
| `selectForTransientsComputation` | Z-Score and/or ΔF/F (Transients) | [Transient Detection](#transient-detection) |
| `session_folders` | (session folders browser) | [Input Folder Selection](#input-folder-selection) |
| `timeForLightsTurnOn` | Eliminate First Few Seconds (s) | [Signal Filtering](#signal-filtering) |
| `timeInterval` | Time Interval (s) | [PSTH Computation](#psth-computation) |
| `transient_detection_method` | Transient Detection Method | [Transient Detection](#transient-detection) |
| `transient_minimum_rise` | Minimum Rise | [Transient Detection](#transient-detection) |
| `transientsThresh` | TD Thresh | [Transient Detection](#transient-detection) |
| `unit_of_analysis` | Unit of Analysis | [Significance Testing](#significance-testing) |
| `use_time_or_trials` | Bin PSTH Trials By | [PSTH Computation](#psth-computation) |
| `useTransientsAsEvents` | Use Transients as Events? | [Transient Detection](#transient-detection) |
| `zscore_method` | Z-Score Computation Method | [Z-Score Normalization](#z-score-normalization) |
