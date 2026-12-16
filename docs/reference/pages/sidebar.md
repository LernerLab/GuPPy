# Sidebar and step status

The homepage sidebar lists every step in pipeline order, each with a button and a status line under it. The **Session Status** card on the homepage shows the same record run by run.

## Steps

Each button carries its step's name, except Step 5's, which reads **Open Visualization**.

| Step | What the button does |
|------|----------------------|
| Import Custom Events (optional) | Opens a page for saving event timestamps recorded outside the acquisition system as event CSVs in a session folder. |
| Step 1: Label Stores | Opens a page for naming each store in a session's acquisition files and saving the names as a run. |
| Step 2: Read Raw Data | Reads each labeled store from the acquisition files into the run folder, one HDF5 file per store. |
| Step 3: Preprocess | Trims the start of each recording, smooths both channels, fits the control channel to the signal, and computes the z-score and ΔF/F for each recording site. |
| Select Artifact Windows (optional) | Opens the [artifact marking page](select-artifact-windows.md). |
| Remove Artifacts (optional) | Reruns Step 3 on the selected runs with their marked periods removed. Stops if a selected run has no periods saved. |
| Tonic Analysis (optional) | Opens a page for naming epoch windows and averaging the z-score and ΔF/F over each one. |
| Step 4: PSTH Computation | Aligns the z-score, ΔF/F or both to each event and averages across trials. It also measures peak and area under the curve, detects transients, and cross-correlates recording sites when that is turned on. |
| Run Steps 2–4 (optional) | Runs Read Raw Data, Preprocess and PSTH Computation on the selected runs. See [Run a whole experiment through Steps 2 to 4](../../how-to/run-whole-experiment.md). |
| Label Groups (optional) | Opens a page for recording facts about each session, such as treatment or sex. Which of them to group sessions by is chosen in the Home tab's Significance Testing section. |
| Group Analysis (optional) | Averages the PSTH results of the sessions in each group. |
| Step 5: Visualization | Opens the visualization dashboard. |
| Step 6: Input Metadata | Opens a page for entering the session, subject and hardware details an NWB file needs. |
| Step 7: Export to NWB | Writes an NWB file for each selected run. |

A page opens as a tab beside the homepage. A step that computes something shows a progress bar under its button while it runs, and a notification when it finishes or fails. When Read Raw Data, Preprocess, Remove Artifacts or PSTH Computation fails on one of several selected runs, it still finishes the others and then names each run that failed.

## Status line

The status line under each button reads one of the following.

| Status | Meaning |
|--------|---------|
| Not run yet | No selected run records the step. |
| Running… | The step is running. **Run Steps 2–4** names the part in progress, as in `Running Preprocess (2 of 4)…`. |
| Done for 2 of 5 runs | Some of the selected runs record the step and others do not. |
| ✓ Done at 14:05 | Every selected run records the step. The date is added when it was not today. |
| ⚠ Out of date: Preprocess ran after it | An earlier step finished after this one in at least one selected run, so this step's results predate its inputs. The step named is the most recent such one. |
| ✗ Failed at 14:05 | The last run of the step in this browser session failed. |
| ✓ Opened at 14:05 | Import Custom Events and Open Visualization, which record nothing on disk, show when their page was last opened. |

Steps that record their completion read it from each run's [`completed_steps.json`](../outputs.md#step-record-completed_stepsjson), so the status reflects past sessions too. Label Groups records itself in the selected runs when its page opens and each time the session table is saved, and Group Analysis in every run it averages. The status updates when the selected runs change and when a step finishes.

## View Results

Read Raw Data, Preprocess, Remove Artifacts and PSTH Computation have a **View Results** link beside their status. It appears once every selected run records the step, and opens that step's results tab. Starting the step again hides it until the new run finishes.

## Session Status card

The **Session Status** card at the bottom of the homepage has one row per run of each selected session, with columns **Session** (its path below the input root folder), **Run**, **Selected**, and one column per step. A step's cell reads `–` when the run does not record it, a check mark with the date and time it finished (`✓ Nov 30, 09:10`), or `⚠ Out of date` under the same rule as the status line. A session with no runs yet gets one row reading `No runs yet`.
