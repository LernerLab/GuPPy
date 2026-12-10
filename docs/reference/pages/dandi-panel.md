# DANDI source panel

Finds a dandiset on the [DANDI Archive](https://dandiarchive.org) and selects the NWB files in it to stream through the pipeline. For the task from start to finish, see [Analyze data streamed from the DANDI Archive](../../how-to/analyze-dandi-data.md).

The panel replaces the session folder browser in the homepage's **Input Folder Selection** card when **Data Source** is set to `DANDI Archive`. Where the selected files' session folders are created is set in the **Root Folder Selection** card; see [Input parameter reference](../parameters.md#root-folder-selection) for both cards. A public dandiset needs no DANDI API key.

The panel has three screens: a list of dandisets, one dandiset's page, and that dandiset's files.

```{image} ../../_static/images/dandi_source_selection.png
:alt: The Input Folder Selection card with its DANDI Archive tile selected and the DANDI source panel below it with its search box holding the word photometry, the filter checkbox beneath it, and a table of matching dandisets
:width: 100%
```

## Dandiset list

The first time the panel is shown, it searches the archive for `photometry`.

| Control | Description | Options |
|---------|-------------|---------|
| Search the DANDI Archive | The text searched for. Enter runs the search. | a word, or a six-digit Dandiset ID; default `photometry` |
| Search | Runs the search. Disabled while the filter is reading. | |
| Filter dandisets for GuPPy-readable fiber photometry (slow) | Reads the listed dandisets' NWB files and hides those with no `FiberPhotometryResponseSeries`. | off (default), on |
| Stop | Shown while the filter reads. Stops it after the dandiset it is on. | |

The search runs the archive's full-text search over each dandiset's metadata (title, abstract, keywords and so on), so it matches what the authors wrote about a dataset. It returns up to 200 dandisets, ordered by identifier, and leaves out dandisets with no files. An empty search box shows a warning.

The table has one row per dandiset, with the columns **Dandiset**, **Name**, **Species**, **Subjects**, **Files** and **Size**. Clicking a column header sorts by it. Clicking a row opens that dandiset's page. The status line above the table gives the number of dandisets listed.

**Filter dandisets for GuPPy-readable fiber photometry (slow)** reads the dandisets listed when it is ticked, with a progress bar and a status line counting the dandisets read and the ones holding fiber photometry. While it reads, the table shows only the dandisets confirmed so far. A dandiset that cannot be read in full is left out of the table and counted in the status line; ticking the box again retries it. Unticking the box shows every search result again and keeps the verdicts. A new search unticks the box and drops the verdicts.

A dandiset that records fiber photometry under a type other than `FiberPhotometryResponseSeries` is dropped by the filter.

## Dandiset page

Shows the selected dandiset's identifier and name, a link to its page on dandiarchive.org, the version its metadata was read from (the newest published version, or `draft`), license, species, subject and file counts, size, approaches, keywords, the first four contributors, and the abstract.

| Control | Description |
|---------|-------------|
| ← Back to Results | Returns to the dandiset list with the search and filter as they were. |
| Analyze This Dandiset | Lists the dandiset's NWB files and opens the files screen. |

## Files screen

Lists the `.nwb` assets of the dandiset's `draft` version as a folder tree. The heading gives the dandiset ID, the number of NWB assets and their size range. If the dandiset is not on the archive, the panel stays on the list and shows a warning.

| Control | Description | Options |
|---------|-------------|---------|
| ← Back to Dandisets | Returns to the dandiset list. The files screen keeps its state for the next visit. | |
| Scan for Fiber Photometry | Reads every listed file's header and records which hold a `FiberPhotometryResponseSeries`. | |
| Show only files GuPPy can read | Limits the tree to the files the scan found fiber photometry in. Disabled until a scan finishes. | off (default), on |
| NWB Assets | The folder tree. Double-click a folder to open it; select files in **File Browser** and move them to **Selected files** with ❯❯. | the dandiset's `.nwb` assets |

**Scan for Fiber Photometry** shows a progress bar while it runs. When it finishes it ticks **Show only files GuPPy can read**, and the status line above the tree reads `Showing N of M NWB asset(s)` followed by how many files were scanned and how many hold fiber photometry.

Ticking or unticking **Show only files GuPPy can read** rebuilds the tree, which empties **Selected files** and hides the preview. **Analyze This Dandiset** drops any earlier scan.

Each file in **Selected files** becomes one session. Its session folder is named after the file, without `.nwb`. Selecting a file whose session folder already exists reuses that folder, and **Step 1: Label Stores** adds a new run beside the existing ones.

The tree holds zero-byte placeholder files under the system temp directory, in `guppy_dandi_mirror/<dandiset ID>/`.

## Preview

Streams one selected file's header and the first 60 seconds of its traces.

| Control | Description | Options |
|---------|-------------|---------|
| File to Preview | Which selected file the preview reads. Changing it leaves **Selected files** as it is. | the files in **Selected files**, in path order |
| Preview Selected File | Streams the file named in **File to Preview** and shows the preview. | |
| Traces from Series | Which response series the plot shows. Shown only when the file holds more than one; changing it streams the file again. | the file's `FiberPhotometryResponseSeries` |
| Hide Preview | Hides the preview. Shown while a preview is open. | |

**File to Preview** keeps its choice while that file stays selected, and otherwise moves to the first selected file. **Preview Selected File** with no file selected shows a warning.

The preview has three parts:

- A summary naming the file and giving, for each response series, its channel count, sample count, sampling rate (or `irregular timestamps`) and duration, followed by the file's event objects, the subject (ID, species, sex, age, strain, genotype) and the session description.
- A channel table, one row per channel, with the columns below.
- A plot overlaying every channel of one series from the recording's first sample. A series with no sampling rate is plotted whole.

| Column | Description |
|--------|-------------|
| Store name | The store ID **Step 1: Label Stores** lists for this channel: `<series name>_<column index>` for a 2-D series, the series name for a 1-D one. |
| Brain region | The channel's recording location. |
| Indicator | The channel's indicator. |
| Excitation (nm), Emission (nm) | The channel's wavelengths. |
| Suggested label | `control_<brain region>` when the excitation wavelength is 420 nm or less, `signal_<brain region>` otherwise. Blank when either is missing. |

A file with no `FiberPhotometryResponseSeries` shows a warning in place of the table and plot, and lists the event objects it does hold.

## Cached verdicts

The filter's and the scan's verdicts are stored in GuPPy's user cache directory and shared between the two, so reading the same dandiset or file again is immediate. A dandiset's verdict is reused while its version and modification time on the archive are unchanged. GuPPy also ships with dandiset verdicts for the whole archive as of the release, which the filter consults after the user cache.

| Command | Effect |
|---------|--------|
| `guppy --clear-dandi-cache` | Deletes the user cache and exits. |
| `guppy --no-bundled-dandi-cache` | Launches without the shipped verdicts, for that session only. |

No recording data is cached. Step 2 streams each selected file into its run folder; see [Output data model](../outputs.md) for what it writes.
