# Output data model

Every file GuPPy writes to disk: where it lands, what its name means, and what is inside it. `store_id`, `store_label`, `recording_site`, `session_folder`, `input_root_folder`, `output_root_folder`, `run` and `run_folder` are used here as the [Glossary](glossary.md) defines them.

---

## Where outputs go

Every output of a run lives in a single directory, the run folder. Each session's path below the `input_root_folder` is mirrored inside the `output_root_folder`, and the run folders are created in that mirror:

```
<output_root_folder>/<session path under the input root folder>/output_<run_name>/
```

With roots of `/data` and `/data_analysis`, a session at `/data/subject1/session1` gets its run folders at `/data_analysis/subject1/session1/output_1`. Both roots are set in the **Root Folder Selection** card and both are required.

Nothing is written into a session folder except a custom event you import yourself, which Step 1 discovers beside the acquisition files.

`<run_name>` is either the name you type on the Label Stores page or, when you leave it to GuPPy, the lowest integer for which no such directory exists yet — `output_1` on the first run, `output_2` on the second. Re-running Step 1 over an existing run folder with the overwrite option deletes its entire contents first. Each run folder is self-contained, so one session can have several runs under different parameters — see [Comparing Two Parameter Sets](../tutorials/compare_parameters.md).

Ticking **Output root folder is the same as the input root folder** points both roots at one folder, so each session mirrors onto itself and its run folders are created inside the session folder.

Run folders written before version 2.0.0-beta4 are named `<session_name>_output_<run_name>`. They are still found and still opened, and they occupy their run name so a new run never collides with one; GuPPy never creates the older name, and reading it is deprecated and will be removed in a future release.

Three further directories can appear:

| Directory | Location | Written by |
|-----------|----------|------------|
| `cross_correlation_output/` | inside a run folder | Step 4, when **Compute Cross-Correlation?** is enabled |
| `psth_significance_output/` | inside a run or group folder | Step 4 and Group Analysis, when **Compute PSTH Significance?** is enabled |
| `<value>_group/` | in `groups/<column>/` under the output root folder | the Group Analysis step |
| `<valueA>_vs_<valueB>_comparison/` | beside the groups, in `groups/<column>/` | the Group Analysis step, when the group-by column has two or more values |

A group directory is not inside any session folder. Group Analysis creates one for each value of each session-table column chosen with **Group by** on the Label Groups page, in `groups/<column>/` under the output root folder, or one for each selected run name, in `groups/run name/`.

Two files sit directly in the `output_root_folder`:

| File | Written by |
|------|------------|
| `guppy_session_table.csv` | the Label Groups page |
| `guppy_metadata_columns.json` | Step 6 (Input Metadata), optional; see [Step 6](#step-6-input-metadata) |

The session table has one row per session folder selected for the project, now or on an earlier visit to the Label Groups page. Its `session` column names each session by its path below the `input_root_folder`, written with forward slashes (`subject1/session1`). Every other column is one you added. Values are stored as text, an empty cell meaning no value. GuPPy adds rows for new sessions and removes a row only when you delete it. The Label Groups page shows only the selected sessions' rows, but renaming, adding or deleting a column there changes every row.

---

## File formats

GuPPy's two HDF5 extensions are **not** interchangeable: `.hdf5` and `.h5` are written by different libraries and have to be read by different ones. [Custom Plots from GuPPy Outputs](../tutorials/custom_plots.md) works through loading each of them in Python.

### `.hdf5`

Raw HDF5 written with h5py, following GuPPy's convention of one file per store with several named datasets inside it. Array datasets are one-dimensional and chunked; scalars (a store's name, its sample count) are zero-dimensional datasets. **No HDF5 attributes are set anywhere** — `sampling_rate` and the other scalars are datasets, not attributes.

### `.h5`

A pandas DataFrame written with `DataFrame.to_hdf`, holding exactly one DataFrame under the key `df`, and read back with `pandas.read_hdf` rather than h5py. These are the PSTH, peak/AUC, transient-summary, binned-metrics, covariate, cross-correlation and tonic tables.

`to_hdf` stores the frame in pandas' fixed format, which mirrors its in-memory layout: the column labels in `axis0`, the row index in `axis1`, and the values in one or more `block<N>_values` arrays with columns grouped by dtype. None of that is hidden from h5py, but it is the frame taken apart rather than the assembled table, and `axis0` order does not follow the block grouping — putting it back together by hand means matching each block against its own `block<N>_items`.

### `.csv`

Flat text. Inside a run folder: the store mappings (`storesList.csv`, `combine_storesList.csv`), the synthetic control trace `cntrl<i>.csv`, tables that also exist as an `.h5` (peak/AUC, transient frequency and amplitude, binned metrics, binned covariates and covariate correlations), and the two tables written as CSV only — `transientsOccurrences_<metric>.csv` and `tonic_epochs_<site>.csv`. Imported custom events are CSV too.

### `.npy`

A raw NumPy array, used only for the artifact keep-windows in `coordsForPreProcessing_<site>.npy`.

### `.json`

Provenance and configuration: `GuPPyParamtersUsed.json`, `completed_steps.json` and `.npm_params.json`.

### `.yaml`

Plain text, written only by Step 6: each run's NWB metadata `nwb_metadata.yaml`, ready to pass to NeuroConv. It is meant to be read, edited and copied between sessions by hand.

### `.nwb`

HDF5 written through pynwb, holding the whole session — raw traces, events and every GuPPy product — as typed NWB objects rather than named arrays. Written only by Step 7. The file carries the `ndx-fiber-photometry`, `ndx-ophys-devices` and `ndx-guppy` schema extensions inside it, so it stays readable without them installed. See [Fiber photometry data in NWB](../explanation/nwb.md).

---

## Filename vocabulary

The placeholders used in the filename patterns:

| Placeholder | Meaning | Example |
|-------------|---------|---------|
| `<store_id>` | The store name as it appears in the acquisition system's own files | `Dv1A`, `405R`, `Sample_Signal_Channel` |
| `<store_label>` | The analytic label you assigned in Step 1 | `signal_DMS`, `control_DMS`, `port_entries` |
| `<site>` | A recording site — the suffix shared by a `signal_`/`control_` label pair | `DMS`, `region` |
| `<metric>` | A preprocessed trace name, always `z_score_<site>` or `dff_<site>` | `z_score_DMS` |
| `<metric-prefix>` | The metric without its recording site | `z_score`, `dff` |
| `<event>` | The `store_label` of an event store | `port_entries`, `RewardPort` |

Because `<metric>` already ends in the recording site, filenames that combine an event with a metric carry the site twice: `port_entries_DMS_z_score_DMS.h5` is the PSTH of the event `port_entries` at site `DMS`, computed on the `z_score_DMS` trace.

Backslashes and forward slashes in a store or event name are replaced with underscores before the name reaches a filename, so a TDT store named `PAB/` produces files beginning `PAB_`.

---

## Step 1: Label your channels

| File | Contents |
|------|----------|
| `storesList.csv` | The store id → store label mapping for the run |
| `.npm_params.json` | Neurophotometrics decomposition settings (NPM sessions only) |

**`storesList.csv`** is a headerless CSV of exactly two rows and one column per store. Row 0 holds the `store_id` values, row 1 the `store_label` values you assigned, column by column. Every later step reads it, and a run folder without it is not a valid run.

```
Dv1A,Dv2A,PrtN
control_DMS,signal_DMS,port_entries
```

**`.npm_params.json`** is written only for Neurophotometrics sessions and holds the settings Step 2 uses to demultiplex the interleaved channels: `npm_split_events`, `npm_time_unit` (always stored resolved, never null), `npm_timestamp_column_name` and `noChannels`.

---

## Step 2: Load the raw data

| File | Contents |
|------|----------|
| `<store_id>.hdf5` | One file per store, holding that store's raw samples and timestamps |

These files are named after the **store id**, not the store label — `Dv1A.hdf5`, not `signal_DMS.hdf5`. Step 3 writes a second, separate set of files named after the store labels; see [Two sets of per-store HDF5 files](#two-sets-of-per-store-hdf5-files).

Which datasets a file carries depends on the acquisition format and on whether the store is a continuous trace or an event stream. Event stores have timestamps but no `data`.

| Dataset | Shape | Contents | Written by |
|---------|-------|----------|------------|
| `timestamps` | 1-D float | Sample or event times on the acquisition clock | every format |
| `data` | 1-D float | The samples (continuous stores only) | every format |
| `sampling_rate` | 0-D float (TDT, NWB); 1-D float, length 1 (CSV, Doric, NPM, pyPhotometry) | Samples per second (continuous stores only) | every format |
| `store_id` | 0-D string | The store's own name | TDT, NWB |
| `npoints` | 0-D int | Samples per acquisition block | TDT, NWB |
| `channels` | 1-D int | Per-block channel number | TDT |

For TDT stores, `data` is longer than `timestamps`: the acquisition writes samples in blocks of `npoints` and timestamps one per block, so the two arrays only line up after Step 3 has expanded the timebase. For every other format they are the same length.

TDT epoc stores whose strobe values encode several distinct behaviors are split at discovery time into one store per strobe value, named by appending the formatted value to the store id — `PAB/` with strobe `16` becomes `PAB16.hdf5`. Each split store gets its own file, with `timestamps` filtered to that strobe value.

---

## Step 3: Preprocess the signal

| File | Contents |
|------|----------|
| `timeCorrection_<site>.hdf5` | The corrected timebase for one recording site |
| `<store_label>.hdf5` | The trimmed and filtered samples for one labeled store |
| `<event>_<site>.hdf5` | Event timestamps mapped onto the corrected timebase |
| `z_score_<site>.hdf5` | The z-scored trace |
| `dff_<site>.hdf5` | The ΔF/F trace |
| `cntrl_sig_fit_<site>.hdf5` | The control channel after fitting it to the signal |
| `cntrl<i>.hdf5` | Placeholder store, non-isosbestic recordings only |
| `combine_storesList.csv` | Merged store mapping, **Combine Data?** runs only |

**`timeCorrection_<site>.hdf5`** carries five datasets: `timestampNew` (the corrected timestamp array, the timebase every other trace at this site is on), `correctionIndex` (the index array applied to the raw timestamps to produce it), `sampling_rate` (length-1 array), `timeRecStart` (the raw first timestamp, before correction) and `recordingStart` (the instant the corrected timebase treats as the recording start — `0.0` for TDT, the raw first timestamp for every other format).

**`<store_label>.hdf5`** holds a single dataset `data`: the store's samples after the warm-up seconds have been trimmed and the moving-average filter applied. One file per labeled store, so `signal_DMS.hdf5` and `control_DMS.hdf5`.

**`<event>_<site>.hdf5`** holds a single dataset `ts`: the event's timestamps on the corrected timebase. There is one file per (event, recording site) pair, each carrying that site's own corrected timestamps — an event store labeled `port_entries` in a two-site recording produces both `port_entries_DMS.hdf5` and `port_entries_DLS.hdf5`. Step 4 rewrites `ts` in place with the subset of timestamps the PSTH actually used.

**`z_score_<site>.hdf5`, `dff_<site>.hdf5` and `cntrl_sig_fit_<site>.hdf5`** each hold a single dataset `data`. `cntrl_sig_fit_<site>.hdf5` is the trace the preprocessing and artifact-removal views overlay on the signal.

**`cntrl<i>.hdf5` and the synthesized control** appear when **Isosbestic Control Channel?** is off. GuPPy first copies the signal store's file to `cntrl<i>.hdf5` as a placeholder and appends a `cntrl<i>` → `control_<site>` column to `storesList.csv`, then writes the synthetic exponential-decay control it fits to the signal into `control_<site>.hdf5` under the key `data`. In this mode `control_<site>.hdf5` is a GuPPy-generated trace, not a recorded one.

**`combine_storesList.csv`** appears only when **Combine Data?** is on. It has the same two-row shape as `storesList.csv` and holds the union of the store mappings across all sessions in the combined group. The combined traces themselves are written into the first run folder of the group, overwriting its `timeCorrection_<site>.hdf5`, `<store_label>.hdf5` and `<event>_<site>.hdf5` files.

### Two sets of per-store HDF5 files

A run folder ends up with two overlapping sets of HDF5 files. Step 2 writes one per **store id** (`Dv1A.hdf5`) holding the raw samples straight from the acquisition files. Step 3 writes one per **store label** (`signal_DMS.hdf5`) holding the same channel after trimming and filtering. Nothing renames or replaces the Step 2 files; both sets sit side by side, and `storesList.csv` is what connects them.

---

## Artifact windows and removal

*Written by: Select Artifact Windows and Remove Artifacts (both optional, between Steps 3 and 4).*

| File | Contents |
|------|----------|
| `coordsForPreProcessing_<site>.npy` | The periods of the recording to **keep** |

**`coordsForPreProcessing_<site>.npy`** is a float array of shape `(2M, 2)`. Column 0 holds the keep-window bounds interleaved as `[start_0, end_0, start_1, end_1, …]`; column 1 is an unused placeholder of zeros. The file records what survives, not the artifact periods you marked in the GUI. A recording site with no marked artifacts gets no file at all, and the pipeline then treats the whole recording as one keep window.

Remove Artifacts does not create new files. It rewrites the Step 3 outputs in place: `data` in each `<store_label>.hdf5`, and `ts` in each `<event>_<site>.hdf5`. The `Concatenate` method additionally rewrites `timestampNew` and sets `recordingStart` to `0.0` in `timeCorrection_<site>.hdf5`. See [Remove artifacts from a recording](../how-to/artifact-removal.md).

---

## Tonic analysis

*Written by: Tonic Analysis (optional, between Remove Artifacts and Step 4).*

| File | Contents |
|------|----------|
| `tonic_epochs_<site>.csv` | The epoch windows defined for one recording site |
| `tonic_<site>.h5` | Each epoch's mean z-score and mean ΔF/F |

Both files are written per recording site, and only for sites that have at least one epoch window. Saving with a site's windows cleared deletes that site's pair.

**`tonic_epochs_<site>.csv`** has a header row and one row per epoch, with columns `label`, `start` and `end`. `start` and `end` are in seconds of absolute session time, on the same timebase as `timestampNew`. There is no index column.

**`tonic_<site>.h5`** holds a DataFrame under the key `df`, indexed by the epoch labels from the CSV (index name `epoch`), with columns `mean_zscore` and `mean_dff` — the mean of `z_score_<site>.hdf5` and of `dff_<site>.hdf5` over that epoch's window. Windows are clamped to the recording's timespan and NaN samples are excluded from the mean.

The means are computed at save time from the traces then on disk, and the differences between epochs shown in the visualization are derived at view time from a selectable baseline epoch — only the absolute means are stored. See [Measure tonic signal levels across a session](../how-to/tonic-analysis.md).

---

## Step 4: Compute the PSTH

| File | Contents |
|------|----------|
| `<event>_<site>_<metric>.h5` | The PSTH: one column per trial, plus summary columns |
| `<event>_<site>_baselineUncorrected_<metric>.h5` | The same PSTH before baseline correction |
| `peak_AUC_<event>_<site>_<metric>.h5` and `.csv` | Peak amplitude and area under the curve |
| `freqAndAmp_<metric>.h5` and `.csv` | Transient frequency and mean amplitude, one row |
| `transientsOccurrences_<metric>.csv` | One row per detected transient |
| `transient_outputs_<metric>.hdf5` | The trace and peak indices behind the transient results |
| `transients_<metric>.hdf5` | The transient times as an event train, **Use Transients as Events?** runs only |
| `binned_metrics_<site>.h5` and `.csv` | One row per fixed-width time bin, when **Compute Binned Metrics?** is enabled |
| `binned_covariates_<site>.h5` and `.csv` | One row per time bin, holding the behavioral covariate means |
| `covariate_correlations_<site>.h5` and `.csv` | One row per metric–covariate pair |
| `cross_correlation_output/corr_<event>_<metric-prefix>_<siteA>_<siteB>.h5` | Cross-correlation between two recording sites |
| `psth_significance_output/significance_<comparison>.h5` and `.csv` | Which stretches of the PSTH window are significant |

**The PSTH files** hold a `float32` DataFrame under the key `df`, with one row per time point in the peri-event window. The columns, in order: one column per trial, labeled with that trial's event timestamp as a string; then, when trial binning is enabled, a `bin_(<label>)` and `bin_err_(<label>)` pair per bin; then `timestamps` (the peri-event time axis, running from `-nSecPrev` to `+nSecPost`); then `mean` and `err`, the mean and standard error across the single-trial columns only. The `_baselineUncorrected_` file is the same table before the baseline correction was subtracted.

**The peak/AUC files** hold a DataFrame with one row per trial, per bin, and one for `mean` — matching the PSTH columns — and one column per configured peak window: `peak_pos_<N>`, `peak_neg_<N>` and `area_<N>` for the Nth window. The row index is the session folder name joined to the column label, so a trial row reads `<session_name>_<event timestamp>`. A window that falls outside the PSTH yields `peak_<N>` and `area_<N>` set to `NaN`; when no peak windows are configured at all, the columns are a single `peak` and `area` pair, both `NaN`. Whether `area_<N>` is in metric-seconds or in metric-samples depends on the **AUC Units** parameter. The `.h5` and `.csv` hold the same table.

**The significance files** appear when **Compute PSTH Significance?** is enabled, one per comparison, holding a DataFrame under the key `df` with one row per time point. Two comparison kinds share the directory, distinguished by their filename:

| Filename | Comparison |
|------|----------|
| `significance_<event>_<site>_<metric>_<site>.h5` | That event's mean PSTH against zero |
| `significance_<eventA>_vs_<eventB>_<site>_<metric>_<site>.h5` | Event A's mean PSTH against event B's |

The columns are `timestamps` (the same peri-event axis as the PSTH), `estimate` (the mean PSTH, or the A minus B difference), `ci_lower` and `ci_upper` (the bootstrap confidence bounds on `estimate`), `significant` (`1` inside a significant stretch, `0` elsewhere), `alpha` (the two-sided threshold the interval was computed at), and `n` — the number of columns resampled, which is a trial count in a run folder and a count of units of analysis in a group folder. Two-sample files carry an additional `n_b` for the second event, and `paired`: `1` when each unit's difference between the events was resampled, as in a group folder, and `0` when each event's columns were resampled on their own, as in a run folder.

`ci_lower` and `ci_upper` are `NaN` at timepoints where too few trials overlap to bootstrap, which happens at the window edges and wherever artifact removal blanked a stretch. Those timepoints are reported as not significant. A comparison whose event has fewer than three trials or sessions is skipped entirely rather than written. The `.h5` and `.csv` hold the same table. See the [explainer](../explanation/psth_significance.md) for how the test works and what it does not tell you.

**`freqAndAmp_<metric>.h5` and `.csv`** hold a single row indexed by the session folder name, with columns `freq (events/min)` and `amplitude` — the transient rate and the mean transient amplitude for that trace.

**`transientsOccurrences_<metric>.csv`** has one row per detected transient, with columns `timestamps` and `amplitude` and a plain integer index. There is no `.h5` companion. With the `MAD threshold` detection method, `amplitude` is the peak's height above the median of its moving window, computed after the high-amplitude filter; with `minimum rise`, it is the peak's rise above the local minimum just before it.

**`transient_outputs_<metric>.hdf5`** holds the inputs the transient plot is drawn from: `z_score` (the NaN-free trace the detector ran on), `timestamps`, and `peaksInd` (the integer indices of the detected peaks within that trace).

**`transients_<metric>.hdf5`** appears only when **Use Transients as Events?** is on. It holds a single dataset `ts` — the detected transient times — in exactly the shape of an `<event>_<site>.hdf5` event file, which is how the transients stand in for a TTL train. The event label is `transients_z_score` (or `transients_dff`), so the recording site is the metric's own site: `transients_z_score_DMS.hdf5` is the DMS transient train, and the PSTH computed from it lands in `transients_z_score_DMS_z_score_DMS.h5` with a matching `peak_AUC_` pair. As with any event file, Step 4 rewrites `ts` in place with the subset of transients the PSTH actually used.

**`binned_metrics_<site>.h5` and `.csv`** are written only when **Compute Binned Metrics?** is enabled. They hold the same table: one row per fixed-width time bin, indexed `0..n-1` (index name `bin`). The columns are `bin_start` and `bin_end` (seconds of absolute session time, on the same timebase as `timestampNew`), `n_samples`, `mean_zscore`, `mean_dff`, and a `transient_count_z_score` and/or `transient_count_dff` column.

Bins start at the first corrected timestamp and run in **Bin Width (s)** steps to the last. The final bin is kept even when the session does not divide evenly, so it may be shorter than the rest — compare `bin_end - bin_start` against the others to spot it. Bins are half-open, `[bin_start, bin_end)`, except the last, which includes its own end; the transient counts follow the same convention. `n_samples` counts the samples behind the means, so a bin lost entirely to artifact removal reads `0` with `NaN` means.

Which count columns appear depends on **Z-Score and/or ΔF/F (Transients)**: the detector only runs on the metrics you select, and only those get a count column. The two mean columns are always present.

Two cases where a bin does not correspond to a fixed stretch of wall-clock time: with **Combine Data?** enabled the sessions are re-timed onto one synthetic timeline, so a bin can straddle the boundary between two of them; and with the `concatenate` artifact-removal method the time axis is compressed where artifacts were cut, so a 60-second bin spans more than 60 seconds of the original recording.

**`binned_covariates_<site>.h5` and `.csv`** are written only when the session carries a store labeled **Behavioral Covariate** and **Compute Binned Metrics?** is enabled. They hold one row per time bin, on exactly the bins of the matching `binned_metrics_<site>` table, indexed `0..n-1` (index name `bin`). The columns are `bin_start` and `bin_end`, then one column per covariate holding its mean over that bin, then one `n_samples_<covariate>` column per covariate. A bin holding no score reads `NaN` with a count of `0`. Scores timestamped outside the binned span are dropped rather than folded into the first or last bin.

**`covariate_correlations_<site>.h5` and `.csv`** hold one row per (metric, covariate) pair, indexed `0..n-1` (index name `pair`), with columns `metric`, `covariate`, `pearson_r`, `spearman_rho` and `n_bins`. Every column of `binned_metrics_<site>` that is not bin geometry is correlated, so both means and any transient counts appear. `n_bins` is the number of bins where the metric and the covariate are both present — the sample size actually behind the two coefficients, which is usually much smaller than the number of samples in the recording. Coefficients read `NaN` when either series is constant across the paired bins, or when fewer than three bins pair up.

**There is no p-value column, by design.** Pearson r and Spearman rho are reported as descriptive statistics only. Both the per-bin photometry values and a behavioral score vary slowly across a session, so successive bins are correlated with each other — and the standard significance tests for r and rho assume the opposite, that every sample is independent. A p-value computed from these numbers would therefore be far too small, and this holds whether GuPPy computes it or you compute it yourself from the reported columns. Treat the coefficients as a description of this one session, and see the [how-to guide](../how-to/correlate-behavioral-covariates.md) for what you can do with them.

**The cross-correlation files** hold a `float32` DataFrame under the key `df`, one row per lag. Columns are the trial labels the two recording sites have in common, then `timestamps`, then `mean` and `err`. Despite its name, the `timestamps` column holds **lag values in seconds**, not times. Cross-correlation cannot run on a recording processed with the `concatenate` artifact-removal method; Step 4 raises instead.

---

## Step 5: Visualize the results

Step 5 writes no data. The **Save As…** buttons deliver the figure to the browser as a PNG or SVG download, so exported figures land wherever your browser saves downloads.

---

## Step 6: Input Metadata

*Written by: Step 6 (Input Metadata), optional.*

| File | Contents |
|------|----------|
| `nwb_metadata.yaml` | The session's NWB metadata |
| `<output_root_folder>/guppy_metadata_columns.json` | Which metadata fields are read from which session-table columns |

**`nwb_metadata.yaml`** holds everything the NWB export needs that the data itself cannot supply. Its top-level keys are `NWBFile` (session description, identifier, start time, lab, institution, experimenter), `Subject`, `DeviceModels` and `Devices` (the optical hardware, models and instances), and `FiberPhotometry` — which nests `FiberPhotometryViruses`, `FiberPhotometryVirusInjections`, `FiberPhotometryIndicators`, the `FiberPhotometryTable` and its `rows` (one per channel, keyed `<recording_site>_<role>`), and the per-role `signal` and `control` entries naming which rows each response series covers. The table has a row for each of the session's channels. The file holds the session's values resolved: those entered for all sessions, its session-table cells for the linked fields, and those entered for it alone. Step 7 passes it to NeuroConv as it is, as an overlay applied on top of what GuPPy and the acquisition files already supply, so it only ever adds or replaces. It applies only to sessions read from raw acquisition files; a session GuPPy processed out of an NWB file is exported without it, because its source already carries this information.

**`guppy_metadata_columns.json`** names the session-table column each linked field is read from, as `{"NWBFile" | "Subject": {field: column}}`. Step 7 refuses a session whose saved value for a linked field no longer matches its cell, since the session table has changed since the metadata was saved. See [Export a session to NWB](../how-to/export-to-nwb.md).

---

## Step 7: Export to NWB

*Written by: Step 7 (Export to NWB), optional.*

| File | Contents |
|------|----------|
| `<session_name>_output_<run_name>.nwb` | The whole session as one NWB file |

**The NWB file** is named after the run folder rather than the session, so exports from several runs or sessions can be pooled into one directory without renaming. It holds three top-level groups: `acquisition` (the raw photometry response series), `events` (one table per raw event store, plus the `GuppyEvents` table of the onsets GuPPy analyzed), and `processing/guppy` (the derived traces, transients, PSTHs, peak/AUC summaries, cross-correlations, valid-signal intervals and the parameters used). Re-running Step 7 overwrites the file; each export rebuilds from the run folder rather than adding to what is there.

For a session GuPPy read from an NWB file — a local `.nwb` or a DANDI asset — the output is a **copy of that source** with the GuPPy outputs added, written on the extension versions the source used. The source file is never modified.

See [Fiber photometry data in NWB](../explanation/nwb.md) for what each object holds.

---

## Group analysis: group directories

*Written by: the Group Analysis step, which records its completion in each member run's `completed_steps.json`.*

A group directory is named `<value>_group` after a value of the session-table column the groups were made by, and sits in `groups/<column>/` under the output root folder. It holds the same filename patterns as a run folder, with the per-member values combined:

| File | Contents |
|------|----------|
| `group_members.json` | The run folders this group averaged, in averaging order |
| `GuPPyParamtersUsed.json` | The parameters the averaging ran under, without the members' own preprocessing parameters |
| `storesList.csv` | The store mapping, listing only the events the group holds a PSTH for |
| `<event>_<site>_<metric>.h5` | Group PSTH: one column per unit of analysis |
| `peak_AUC_<event>_<site>_<metric>.h5` and `.csv` | Every member's peak/AUC rows concatenated |
| `freqAndAmp_<metric>.h5` and `.csv` | One row per member run |
| `cross_correlation_output/corr_<event>_<metric-prefix>_<siteA>_<siteB>.h5` | One column per member run, or per unit |
| `psth_significance_output/significance_<comparison>.h5` and `.csv` | Significance over the group, resampling the group PSTH's columns |
| `group_tonic_<site>.h5` and `.csv` | Every member's tonic epoch means |
| `group_tonic_summary_<site>.h5` and `.csv` | Tonic epoch means summarized across members or units |
| `group_covariate_correlations_<site>.h5` and `.csv` | Every member's covariate correlations |
| `group_covariate_correlations_summary_<site>.h5` and `.csv` | Covariate correlations summarized across members or units |

The group PSTH has the same shape as a per-session PSTH, but its trial columns are replaced by one column per unit of analysis, followed by the same `timestamps`, `mean` and `err` columns. With the session as the unit, each column is one member run, labeled by its session's path below the input root folder (for example `subject1/session1`), in the order of `group_members.json`.

When the group's unit of analysis is a session-table column, each column is labeled by the unit's value (for example `m1`), in the order the units first appear among the members, and holds the average of that unit's member runs. The binned-trial columns `bin_(<a>-<b>)` and `bin_err_(<a>-<b>)` hold each bin's mean and standard error across the same columns.

`group_members.json` holds `member_run_folders`, the absolute paths of the runs the group averages. Group Analysis writes it from the selected sessions that share the group's value, one selected run per session, before averaging those runs. It also holds `unit_of_analysis`, the **Unit of Analysis** chosen in the Home tab's Significance Testing section: `Session`, or the session-table column the group's statistics treat as independent, usually the subject. `member_units` maps each member run folder to its unit: its session's path below the input root folder for `Session`, or its session's value in the chosen column. Group Analysis averages the runs sharing a value with equal weight, leaving one value per unit.

Because the step averages what its members already hold, `storesList.csv` lists only the events a PSTH was actually written for. An event that no member recorded is dropped rather than listed.

**`group_tonic_<site>`** stacks each member's `tonic_<site>.h5`, indexed by `member` (the member's path below the output root folder) and `epoch`, with columns `mean_zscore` and `mean_dff`. **`group_covariate_correlations_<site>`** stacks each member's `covariate_correlations_<site>.h5`, indexed by `member`, `metric` and `covariate`, with columns `pearson_r`, `spearman_rho` and `n_bins`. These per-member tables are the input for statistics across sessions.

Each **`_summary_`** table has one row per epoch, or per metric and covariate pair, and three columns for each value: `<value>_mean`, `<value>_sem` (sample standard deviation over the square root of the count) and `<value>_n` (the number of members, or units when the group averages within units, with a finite value). Members whose value is NaN, such as a correlation over a constant series, are left out of that row's mean, standard error and count, and out of their unit's average.

A group gets these tables only when its members hold the matching results, and Group Analysis refuses a group where some members hold them for a recording site and others do not. It also refuses members whose tonic epoch labels differ at a recording site, or whose covariate correlations used different `binnedMetricsWidth` values or different metric and covariate pairs. Binned metrics and binned covariates are not combined across members.

---

## Group analysis: comparison directories

*Written by: the Group Analysis step, for every pair of values of the group-by column.*

A comparison directory is named `<valueA>_vs_<valueB>_comparison`, after the two groups' values in alphabetical order, and sits beside the groups in `groups/<column>/`. Differences are taken as A minus B.

| File | Contents |
|------|----------|
| `group_comparison.json` | The two group directories compared, under the keys `group_a` and `group_b` |
| `significance_<event>_<site>_<metric>_<site>.h5` and `.csv` | One table per event, recording site and metric both groups hold a PSTH for |

Each table has one row per time point and the columns `timestamps`, `mean_a` and `err_a` (group A's mean PSTH and its standard error), `mean_b` and `err_b` (the same for group B), `estimate` (the difference between the groups), `ci_lower` and `ci_upper` (the bootstrap confidence bounds on `estimate`), `significant`, `alpha`, `n` and `n_b` (the units each group contributed), and `paired` (`1` when the groups were compared within shared units, `0` when they were compared as independent samples). The group means and errors are computed over the units that entered the comparison, so in a paired comparison they leave out any unit only one group holds.

`ci_lower` and `ci_upper` are `NaN` throughout when **Compute PSTH Significance?** is off, or when either group has fewer than three units to resample. The two group means are written either way.

---

## Provenance: `GuPPyParamtersUsed.json`

*Written by: Steps 2, 3 and 4, and by Select Artifact Windows.*

A JSON snapshot of the analysis parameters, written into every run folder the step operated on. Each of Steps 2, 3 and 4 rewrites it, so the file always reflects the most recent step to touch that run. When a session has no run folder yet, the snapshot is written at the session folder root instead. The Group Analysis step writes one into the group directory too, recording the parameters the averaging ran under.

The first key is `guppy_version`, the installed version of the `guppy-neuro` package that produced the run. The rest are the analysis parameters themselves: `combine_data`, `isosbestic_control`, `control_fit_method`, `pair_timestamps_channel`, `controlFitWindowMode`, `controlFitWindowStart`, `controlFitWindowEnd`, `photobleaching_detrend`, `timeForLightsTurnOn`, `filter_window`, `removeArtifacts`, `artifactsRemovalMethod`, `zscore_method`, `baselineWindowStart`, `baselineWindowEnd`, `nSecPrev`, `nSecPost`, `computeCorr`, `useTransientsAsEvents`, `timeInterval`, `bin_psth_trials`, `use_time_or_trials`, `baselineCorrectionStart`, `baselineCorrectionEnd`, `peak_startPoint`, `peak_endPoint`, `computePsthSignificance`, `psthComparisonsA`, `psthComparisonsB`, `psthSignificanceAlpha`, `psthBootstrapResamples`, `group_by`, `unit_of_analysis`, `auc_units`, `selectForComputePsth`, `selectForTransientsComputation`, `moving_window`, `highAmpFilt`, `transientsThresh`, `transient_detection_method`, `transient_minimum_rise`, `computeBinnedMetrics` and `binnedMetricsWidth`. See the [Input parameter reference](parameters.md) for what each one controls.

`removeArtifacts` and `artifactsRemovalMethod` describe what was applied to that run rather than what the form currently holds: each step carries them forward from whatever the run folder already records. Saving artifact windows patches these two keys in place and leaves everything else untouched.

A group directory's snapshot holds fewer keys: `guppy_version`, the parameters every member must share (`nSecPrev`, `nSecPost`, `useTransientsAsEvents`, `timeInterval`, `bin_psth_trials`, `use_time_or_trials`, `selectForComputePsth`, `selectForTransientsComputation`, `computeBinnedMetrics` and `binnedMetricsWidth`), recorded with the members' values, and the parameters Group Analysis reads from the card (`filter_window`, `computePsthSignificance`, `psthComparisonsA`, `psthComparisonsB`, `psthSignificanceAlpha`, `psthBootstrapResamples`, `group_by` and `unit_of_analysis`). Each member's own snapshot records the rest. See [Combine Data and groups](../how-to/different-parameter-sets.md#combine-data-and-groups).

---

## Assigned parameters: `GuPPyAssignedParameters.json`

*Written by: Assign to Selected Runs, in the Parameter Selection card's Assign to Runs mode.*

The parameters assigned to one run folder, with the same keys as `GuPPyParamtersUsed.json` except `guppy_version`, `removeArtifacts` and `artifactsRemovalMethod`. Steps read it only while the card is set to Run From Assignments, and no step rewrites it; Unassign Selected Runs deletes it. See [Run sessions that need different parameters](../how-to/different-parameter-sets.md).

---

## Step record: `completed_steps.json`

*Written by: every step except Import Custom Events and Visualization.*

A JSON object mapping each step that has finished in the folder to the time it last finished, as an ISO 8601 timestamp with its UTC offset. A step removes its entry when it starts and writes it again only when it succeeds, so a step that failed partway has no entry. The keys are `label_stores`, `read_raw_data`, `preprocess`, `select_artifact_windows`, `remove_artifacts`, `tonic_analysis`, `psth`, `label_groups`, `group_analysis`, `input_metadata` and `export_nwb`.

The sidebar reads this file from the selected run folders to show which steps have finished. A step reads as out of date when a step whose outputs it uses finished after it did, so editing the session table after Group Analysis marks Group Analysis out of date. The **Session Status** card on the homepage reads it from every run of the selected sessions, selected or not, and shows each run's steps on a row of their own.

---

## Files written outside the run folder

| File | Location | Contents |
|------|----------|----------|
| `<name>.csv` | session folder | An imported custom event: one column, header `timestamps` |
| `.storesList.json` | your home directory | Cache of previously used store labels |
| `guppy.log` | platform log directory | Application log |

**Custom events** imported through the Import Custom Events step are written into the session folder as a single-column CSV, where Step 1 discovers them alongside the acquisition system's own stores. See [Import custom events](../how-to/import-custom-events.md).

**`.storesList.json`** in your home directory maps each `store_id` you have ever labeled to the labels you gave it, and is used to pre-populate the Label Stores dropdowns. It is shared across all sessions and projects, and is not part of any run's output.

**`guppy.log`** is written to the platform log directory (`~/Library/Logs/guppy/guppy.log` on macOS, the equivalent under `%LOCALAPPDATA%` on Windows and `~/.local/state` on Linux). `guppy --export-logs` copies it to your desktop as `guppy_log_<timestamp>.log`, ready to attach to a bug report.

---

## Complete run folder map

```
<session_folder>/
  <name>.csv                                       imported custom event

<output_root_folder>/
  guppy_metadata_columns.json                      step 6, optional

<output_root_folder>/<session path under the input root folder>/
  output_<run_name>/
    storesList.csv                                 step 1
    .npm_params.json                               step 1, NPM only
    GuPPyParamtersUsed.json                        steps 2, 3, 4
    GuPPyAssignedParameters.json                   Assign to Selected Runs
    completed_steps.json                           every step that records its completion
    <store_id>.hdf5                                step 2   store_id, timestamps, data,
                                                            sampling_rate, npoints, channels
    timeCorrection_<site>.hdf5                     step 3   timestampNew, correctionIndex,
                                                            sampling_rate, timeRecStart,
                                                            recordingStart
    signal_<site>.hdf5                             step 3   data
    control_<site>.hdf5                            step 3   data
    cntrl<i>.hdf5                                  step 3   non-isosbestic placeholder
    cntrl<i>.csv                                   step 3   non-isosbestic only
    <event>_<site>.hdf5                            step 3   ts   (rewritten by step 4)
    z_score_<site>.hdf5                            step 3   data
    dff_<site>.hdf5                                step 3   data
    cntrl_sig_fit_<site>.hdf5                      step 3   data
    combine_storesList.csv                         step 3, Combine Data? only
    coordsForPreProcessing_<site>.npy              Select Artifact Windows
    tonic_epochs_<site>.csv                        Tonic Analysis   label, start, end
    tonic_<site>.h5                                Tonic Analysis   DataFrame, key "df"
    <event>_<site>_<metric>.h5                     step 4   DataFrame, key "df"
    <event>_<site>_baselineUncorrected_<metric>.h5 step 4   DataFrame, key "df"
    peak_AUC_<event>_<site>_<metric>.h5            step 4   DataFrame, key "df"
    peak_AUC_<event>_<site>_<metric>.csv           step 4
    freqAndAmp_<metric>.h5                         step 4   DataFrame, key "df"
    freqAndAmp_<metric>.csv                        step 4
    transientsOccurrences_<metric>.csv             step 4
    transient_outputs_<metric>.hdf5                step 4   z_score, timestamps, peaksInd
    binned_metrics_<site>.h5                       step 4   DataFrame, key "df"
    binned_metrics_<site>.csv                      step 4
    binned_covariates_<site>.h5                    step 4   DataFrame, key "df"
    binned_covariates_<site>.csv                   step 4
    covariate_correlations_<site>.h5               step 4   DataFrame, key "df"
    covariate_correlations_<site>.csv              step 4
    cross_correlation_output/
      corr_<event>_<metric-prefix>_<siteA>_<siteB>.h5   step 4   DataFrame, key "df"
    psth_significance_output/
      significance_<comparison>.h5                      step 4   DataFrame, key "df"
      significance_<comparison>.csv                     step 4
    nwb_metadata.yaml                              step 6, optional
    <session_name>_output_<run_name>.nwb           step 7, optional

<output_root_folder>/groups/<column>/
  <value>_group/                                   Group Analysis step
    group_members.json
    GuPPyParamtersUsed.json
    storesList.csv
    <event>_<site>_<metric>.h5
    peak_AUC_<event>_<site>_<metric>.h5 and .csv
    freqAndAmp_<metric>.h5 and .csv
    cross_correlation_output/
      corr_<event>_<metric-prefix>_<siteA>_<siteB>.h5
    psth_significance_output/
      significance_<comparison>.h5 and .csv
    group_tonic_<site>.h5 and .csv
    group_tonic_summary_<site>.h5 and .csv
    group_covariate_correlations_<site>.h5 and .csv
    group_covariate_correlations_summary_<site>.h5 and .csv
  <valueA>_vs_<valueB>_comparison/                 Group Analysis step, two or more values
    group_comparison.json
    significance_<event>_<site>_<metric>_<site>.h5 and .csv
```
