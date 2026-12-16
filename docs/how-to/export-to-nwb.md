# Export a session to NWB

[NWB](https://nwb.org) is a common data format for neurophysiology, and the one
the [DANDI Archive](https://dandiarchive.org) publishes. GuPPy can package a
finished run — the raw traces, the events, and every derived result — into a
single `.nwb` file.

Two **optional** steps handle this, and they follow *Step 5: Visualization* in
the sidebar:

- **Step 6: Input Metadata** — describe the hardware, the reagents and the
  subjects, once for every selected session. Writes `nwb_metadata.yaml` into
  the output root folder.
- **Step 7: Export to NWB** — write the file.

If you only need GuPPy's plots and tables, skip both.

These steps cover a session whose data GuPPy read. If the same experiment also
produced electrophysiology, video, or anything else GuPPy does not ingest, that
data belongs in the *same* NWB file — see
[Beyond the GUI](#beyond-the-gui-combining-with-other-data).

For what an exported file holds and why, see
[Fiber photometry data in NWB](../explanation/nwb.md).

## Before you start

Run **Step 1: Label Stores**, **Step 2: Read Raw Data** and **Step 3:
Preprocess** on the sessions you want to export. **Step 4: PSTH Computation**
is optional, but PSTHs, transients, peak/AUC summaries, cross-correlations,
binned metrics and bootstrap significance results reach the file only if it ran,
and the same holds for **Tonic Analysis** and the epoch means it writes.

Both steps read the run folder, so select the session folder(s) **and** the
output run(s) on the homepage before clicking either.

Two pipeline choices make a run unexportable. Both steps check before writing
anything and refuse the whole batch:

- **Combine Data? = True.** Combining collapses a run group into one output
  directory, so there is no single session the outputs belong to. Re-run the
  pipeline with **Combine Data?** set to false.
- **Artifacts removed with `Concatenate`.** That method re-times the surviving
  samples onto a fresh timeline, which breaks alignment to the acquisition
  clock. Re-run **Remove Artifacts** after choosing *Replace with NaN* on the
  **Select Artifact Windows** page, or re-run *Step 3: Preprocess* to drop the
  removal entirely. See
  [Choosing a removal method](artifact-removal.md#choosing-a-removal-method).

## Step 6: Input Metadata

GuPPy knows the shape of your recording — how many recording sites, which store
is signal and which is control — but nothing about what produced it. NWB needs
the rest, and no analysis output can supply it. This step collects it.

Click **Input Metadata**. An Input Metadata tab opens beside the form with one
page for all the selected sessions. Selecting one
session and run is enough to try the form out; select the rest of the
experiment when you are ready, and the same page and the same saved file cover
them all.

```{image} ../_static/images/export_to_nwb_button.png
:alt: The bottom of the sidebar showing Step 6, Input Metadata, and Step 7, Export to NWB, each with its status line, positioned below Step 5, Visualization
:width: 50%
```

1. Fill in **Core NWB Metadata**: the *Session*, *Experimenter* and *Subject*
   fields. Required fields are marked with a red asterisk, and the `?` beside a
   field explains what it expects.

   **Session Start Time** is required for every acquisition format except TDT
   and NWB, whose files record it themselves. Give it in ISO 8601, e.g.
   `2018-10-30T10:33:32-05:00`. It differs for every session, so with more than
   one session selected, read it from the session table (step 2).

   ```{image} ../_static/images/input_metadata.png
   :alt: The top of the NWB metadata page for four sessions: the strip for reusing saved metadata, the Session dropdown with All sessions picked, and the Core NWB Metadata card with its Session, Experimenter and Subject sections, where each field has a link button and Session Start Time, Subject ID and Sex are read from the start_time, subject and sex columns
   :width: 100%
   ```

2. Give each session what is its own. The **Session** dropdown at the top of
   the page, shown when more than one session is selected, picks whose values
   the form shows. With **All sessions** picked, what you enter applies to every
   session. Pick one session to change a value for it alone: the changed field
   is outlined, and the button beside it returns the field to the value shared
   by all sessions. A session's devices and channels can be changed the same
   way. Once they are, the session keeps its own copy of all of them, and a
   button above **Optical Hardware** returns it to the shared ones.

   Values that differ across many sessions, such as the subject or the start
   time, are easier to read from the session table: the project's
   `guppy_session_table.csv` in the output root folder, one row per session,
   with columns of your own such as the subject, its sex and its date of birth
   (see [Record what each session is](session-table.md)). Click the link button
   beside a field and pick a column. Every single-value field can be read from
   a column, and columns added to the table appear the next time you open Input
   Metadata. With one session picked, a field read from a column shows that
   session's cell and is locked; change it in the table. A session whose cell
   is empty uses the value entered for all sessions, so a value that is nearly
   always the same, such as the species, can be entered once and filled in the
   table only for the exceptions.

3. Define your **Optical Hardware**. Each category holds *models* (the part as
   the manufacturer sells it — a fiber model, an LED model) and *instances* (the
   one in your rig, pointing at its model). Add each model first, then the
   instances that use it. The fields come from the NWB fiber-photometry schema
   itself, so they match what the format expects.

4. Define your **Biological Reagents** in order: a **Virus**, then a **Virus
   Injection** that references it, then an **Indicator** that references the
   injection. Each link is a dropdown listing what you have already defined.

5. Link everything under **Fiber Photometry Channels**. These rows are *fixed* —
   they come from the selected sessions' `storesList.csv` files, one group per
   recording site found in any of them, each with its control and signal
   channel. A session exports only the channels it has. For every channel, give the **Excitation Wavelength (nm)**
   and **Emission Wavelength (nm)**, and choose its indicator, optical fiber,
   excitation source and photodetector. The dichroic mirror and the two filters
   are optional.

   ```{image} ../_static/images/input_metadata_channels.png
   :alt: The Fiber Photometry Channels card showing one recording site section containing a control and a signal channel card, each with excitation and emission wavelength fields and dropdowns linking the indicator, optical fiber, excitation source and photodetector
   :width: 100%
   ```

6. Click **Build & Preview YAML**, then **Save Metadata**. Every selected
   session is checked on the values it will be exported with. The alert pane
   above the buttons turns red and names every missing field; a problem that
   only some sessions have is followed by the sessions it affects, such as an
   empty `sex` cell with no shared value to fall back on. **Save Metadata**
   refuses until it is clean. On success the file lands at
   `<output_root_folder>/nwb_metadata.yaml` and the path appears below the
   buttons.

## The saved metadata

The YAML is the authoritative artifact, and it is plain text — readable,
diffable, and editable outside GuPPy:

```yaml
NWBFile:
  session_description: Recording during RI60 training.
Subject:
  subject_id: Photo_63_207
  sex: M
  species: Mus musculus
SessionTableColumns:
  NWBFile:
    session_start_time: start_time
  Subject:
    subject_id: subject
    sex: sex
SessionOverrides:
  mouse2/day2:
    NWBFile:
      session_description: Recording during RI60 training, after a missed day.
```

`SessionTableColumns` names the column each linked field is read from, and
`SessionOverrides` holds the values entered for one session alone, by the
session's path below the input root folder.

Opening Input Metadata again, for the same sessions or for sessions added
later, starts from this file. To start another project from it, use the
**Reuse metadata from another session** strip at the top of the page to load
any `nwb_metadata.yaml` on disk.

The **Raw YAML (advanced)** card at the bottom of the page shows the same
document live. Edit it directly if the form cannot express something, then save.

## Step 7: Export to NWB

Click **Export to NWB**. A progress bar appears in the sidebar directly below
the button and advances once per session.

```{image} ../_static/images/export_to_nwb_progress.png
:alt: The bottom of the sidebar during an export, with the progress bar below the Export to NWB button partly filled
:width: 50%
```

Each session is exported with the shared metadata, its own session-table
values, the values entered for it alone, and its own channels, and written to its own run folder as
`<session_name>_output_<run_name>.nwb` — named after the session and run, so exports
from several runs can be pooled into one directory without renaming.

A session that fails is skipped and the batch continues; the notification at the
end names which ones failed and why. A clean batch reports
*Export to NWB complete.*

The file holds the raw photometry under `acquisition`, the behavioral events
under `events`, and everything GuPPy computed under `processing/guppy`. See
[Fiber photometry data in NWB](../explanation/nwb.md) for the full layout, and
the [Output data model](../reference/outputs.md) for the on-disk entry.

## Sessions GuPPy read from an NWB file

If GuPPy analyzed a session out of an NWB file — a local `.nwb` in the session
folder, or a DANDI asset — **Step 6 opens no form at all**. It tells you so and
stops: that file already carries the devices, the fiber-photometry chain and the
session start time, which is everything the form would ask for.

Run **Step 7** directly. It adds GuPPy's outputs to a copy of the source file,
written to the run folder under the usual name. **The source file is never
modified**, and the copy keeps the extension versions the source was written
with.

## Beyond the GUI: combining with other data

The export above handles one session's photometry: the traces GuPPy read, the
events it aligned to, and the results it computed. That is the whole story for a
photometry-only experiment.

It is not the whole story if the same session also produced electrophysiology,
behavioral video, pose estimates, or anything else GuPPy never sees. NWB's value
is that one file holds one session — splitting a session across a GuPPy export
and a second file assembled some other way gives up most of the point. GuPPy's
export is built on [NeuroConv](https://neuroconv.readthedocs.io), and the same
`GuppyInterface` behind Step 7 can be combined with NeuroConv's interfaces for
every other stream to write a single file. Reach for NeuroConv directly when
that is what you need.

- [GuPPy Fiber Photometry](https://neuroconv.readthedocs.io/en/main/conversion_examples_gallery/fiberphotometry/guppy_fp.html)
  — using `GuppyInterface` and `GuppyConverter` on the outputs Step 7 exports.
- [Annotating fiber photometry metadata](https://neuroconv.readthedocs.io/en/main/how_to/annotate_fiber_photometry_metadata.html)
  — the hardware chain Step 6 collects, in its native form.
- [Combining data interfaces](https://neuroconv.readthedocs.io/en/main/conversion_examples_gallery/combinations/spikeglx_and_phy.html)
  — running several interfaces into one NWB file.

Notes:

- Re-running Step 7 overwrites the `.nwb` in place. Each export rebuilds from
  the run folder, so exports do not compound.
- The metadata you enter in Step 6 is applied *on top of* what GuPPy and the
  acquisition files already supply — it only ever adds or replaces, and never
  removes what was read from the data.
- Group averaging is not exported. A group directory is a group product
  with no session behind it, and combined runs are refused outright.
- Export errors name both the session and the run, so a partial batch tells you
  exactly which run folder to fix.
- `guppy --export-logs` copies the full log, including the traceback behind a
  failed export, to your desktop.
