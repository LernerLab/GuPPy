# Label Stores

Gives each store id in a session's acquisition files a store label, and saves the mapping as `storesList.csv` in a run folder that every later step reads. For the task from start to finish, see [Step 1 of the tutorial](../../tutorials/first_analysis.md#step-1-label-your-channels).

The page opens as a tab beside the homepage when you click **Label Stores** in the sidebar, under **Step 1: Label Stores**. It needs at least one session selected under **Input Folder Selection**.

Sessions with the same store ids share one page, and saving it labels all of them at once. For Neurophotometrics sessions, sharing a page also needs the same timestamp columns and the same stores after splitting every event file by TTL value. When the selected sessions form more than one group, the Label Stores tab holds one inner tab per group, named after its first session and how many more it holds. The page heading names the session, or counts the sessions and lists their names below, showing the first four and a **Show all** toggle for the rest.

```{image} ../../_static/images/02b_label_stores_configured.png
:alt: The Label Stores page after Select Stores, with the three sample CSV stores in the right-hand list of Store Selection, a table of Store, Type and Name or Signal rows below it, the Show Selected Configuration button, the Selected Stores list and the empty JSON editor
```

The page's left column holds instructions and, for Neurophotometrics sessions, the configuration form below. The right column holds the controls described in the remaining sections, top to bottom.

## Neurophotometrics configuration

Shown only for Neurophotometrics (NPM) sessions. The store ids depend on these settings, so **Store Selection** stays empty until you click **Confirm NPM Configuration**.

| Control | Description | Options |
|---------|-------------|---------|
| File *i*: Create Multiple Files for Each Behavior Type? | Splits the event file into one store per TTL value. Shown once for each file that holds more than one TTL value, numbered from 0. | unchecked (default), checked |
| Select Which Timestamps to Use | The timestamp column to read. Shown only when the files offer more than one. | the files' timestamp columns |
| Select the Unit of the Timestamps | The unit the timestamps are recorded in. | `Seconds` (default), `Milliseconds`, `Microseconds` |
| Number of Channels Used While Recording | How many interleaved channels the recording cycles through. | integer, default `2` |
| Confirm NPM Configuration | Splits the first session's data with these settings and fills **Store Selection** with the resulting store ids. | |

After **Confirm NPM Configuration**, **Select Channel to See Corresponding Channels** picks one of the first session's `chev`, `chod` or `chpr` channels to plot below it, so you can tell signal from control. The settings apply to every session on the page and are saved beside the labels in `.npm_params.json`.

## Store Selection

| Control | Description |
|---------|-------------|
| Stores to Repeat | Shows **Stores Used More Than Once** and **Times Each Store Is Used**, for giving one store id more than one label. |
| Stores Used More Than Once | The store ids to repeat. |
| Times Each Store Is Used | One count per store above, in the same order, as a list such as `[2, 3]`. |
| Store Selection | Move the store ids to label from the left list to the right list with the arrow buttons. Each list has a filter box. |
| Select Stores | Builds the store table from the right list, followed by each repeated store as many times as its count. |

When the session holds no store ids the page shows an alert saying none were found.

## Store table

One row per store, under the headings **Store**, **Type** and **Name or Signal**. The tooltip beside **Name or Signal** summarizes what each type takes.

| Type | Name or Signal | Store label |
|------|----------------|-------------|
| `Signal` | The recording site, such as `DMS` | `signal_DMS` |
| `Control` | The signal row it belongs to, picked from a list of the signal rows shown as `<store id> – <recording site>` | `control_DMS`, taking the recording site from that signal |
| `Event TTLs` | The event name, such as `RewardPort` | `RewardPort` |
| `Behavioral Covariate` | The name of the measured variable, such as `grooming` | `covariate_grooming` |

A control's list starts on a `select signal` placeholder. A signal row with no name yet shows as `(unnamed)`.

A store id labeled before, in any session, starts with the type and name of its earlier label, read from `.storesList.json` in your home directory (see [Files written outside the run folder](../outputs.md#files-written-outside-the-run-folder)).

## Show Selected Configuration

**Show Selected Configuration** checks the rows and writes the labeling into the JSON editor below as two lists, `store_ids` and `store_labels`, in table order. **Selected Stores** above the editor lists the store ids the table was built from.

The check stops with an alert below the editor when:

- a `Signal`, `Event TTLs` or `Behavioral Covariate` row has no name, or a name containing whitespace
- a `Control` row has no signal picked
- two signal rows share a name, or two rows produce the same store label, such as two controls picked for one signal
- **Isosbestic Control Channel?** is `True` on the homepage and a signal has no control

A row with no **Type** passes this check and is refused by **Save**.

## Save

| Control | Description | Options |
|---------|-------------|---------|
| Create New Run / Overwrite Existing Run | Whether **Save** writes a new run or replaces an existing one. | `Create New Run` (default), `Overwrite Existing Run` |
| Run Name | The run to create. Shown for `Create New Run`. | starts at the lowest integer no session on the page uses yet |
| Run to Overwrite | The run to replace. Shown for `Overwrite Existing Run`. | every run in the page's sessions; with several sessions, each followed by how many of them hold it |
| Save | Writes the labeling the JSON editor holds to every session on the page. | |

**Run Name** shows an alert while it holds leading or trailing whitespace, `/`, `\`, `:`, `..` or `_output_`. Left blank, **Save** uses the lowest integer no session uses yet.

**Save** writes the JSON editor's contents, so click **Show Selected Configuration** first, and any edit made in the editor is saved as written. Each session gets the run folder `output_<run name>` in its mirror under the output root folder, holding `storesList.csv`, the Step 1 entry in `completed_steps.json`, and `.npm_params.json` for Neurophotometrics sessions. The labels are also added to `.storesList.json`. See [Output data model](../outputs.md#step-1-label-your-channels) for these files.

With `Create New Run`, a session that already has a run of that name is left unchanged, and an alert lists those sessions. With `Overwrite Existing Run`, the chosen run folder is deleted with everything in it, including the outputs of later steps, and written fresh; a session without that run gets it created. When no session has a run, choosing `Overwrite Existing Run` and clicking **Save** shows an alert. A store left with an empty label stops the save with an alert naming the store id.

When at least one session is saved, a notification that stays until dismissed names the run folder, or with several sessions the run name and how many sessions were saved. The new run appears under **Existing Runs (Steps 2–5)** on the homepage, and the sidebar marks Step 1 done.
