# Sidebar and step status

The homepage sidebar lists every step in pipeline order, each with a button and a status line under it. The **Session Status** card on the homepage shows the same record run by run. For which step to run when, follow [Your First Analysis](../../tutorials/first_analysis.md).

## Steps

| Step | Button | What the button does |
|------|--------|----------------------|
| Import Custom Events (optional) | Import Custom Events | Opens the event import page. |
| Step 1: Label Stores | Label Stores | Opens the store labeling page, which creates or overwrites a run. |
| Step 2: Read Raw Data | Read Raw Data | Runs in the background on the selected runs. |
| Step 3: Preprocess | Preprocess | Runs in the background on the selected runs. |
| Select Artifact Windows (optional) | Select Artifact Windows | Opens the [artifact marking page](select-artifact-windows.md). |
| Remove Artifacts (optional) | Remove Artifacts | Reruns Step 3 on the selected runs with their marked periods removed. Stops if a selected run has no periods saved. |
| Tonic Analysis (optional) | Tonic Analysis | Opens the tonic epochs page. |
| Step 4: PSTH Computation | PSTH Computation | Runs in the background on the selected runs. |
| Label Groups (optional) | Label Groups | Opens the group labeling page. |
| Group Analysis (optional) | Group Analysis | Runs in the background on the selected groups. |
| Run Steps 2–4 (optional) | Run Steps 2–4 | Runs Read Raw Data, Preprocess and PSTH Computation on the selected runs, then Group Analysis on the selected groups. See [Run a whole experiment through Steps 2 to 4](../../how-to/run-whole-experiment.md). |
| Step 5: Visualization | Open Visualization | Opens the visualization dashboard. |
| Step 6: Input Metadata | Input Metadata | Opens the NWB metadata page. |
| Step 7: Export to NWB | Export to NWB | Runs in the background on the selected runs. |

A page opens as a tab beside the homepage. A step that runs in the background shows a progress bar under its button while it runs, and a notification when it finishes or fails.

## Status line

The status line under each button reads one of the following.

| Status | Meaning |
|--------|---------|
| Not run yet | No selected run or group records the step. |
| Running… | The step is running. **Run Steps 2–4** names the part in progress, as in `Running Preprocess (2 of 4)…`. |
| Done for 2 of 5 runs | Some of the selected runs (or groups) record the step and others do not. |
| ✓ Done at 14:05 | Every selected run records the step. The date is added when it was not today. |
| ⚠ Out of date: Preprocess ran after it | An earlier step finished after this one in at least one selected run, so this step's results predate its inputs. The step named is the most recent such one. |
| ✗ Failed at 14:05 | The last run of the step in this browser session failed. |
| ✓ Opened at 14:05 | Import Custom Events and Open Visualization, which record nothing on disk, show when their page was last opened. |

Steps that record their completion read it from each run's [`completed_steps.json`](../outputs.md#step-record-completed_stepsjson), or each group's for Label Groups and Group Analysis, so the status reflects past sessions too. It updates when the selected runs or groups change and when a step finishes.

## View Results

Read Raw Data, Preprocess, Remove Artifacts and PSTH Computation have a **View Results** link beside their status. It appears once every selected run records the step, and opens that step's results tab. Starting the step again hides it until the new run finishes.

## Session Status card

The **Session Status** card at the bottom of the homepage has one row per run of each selected session, with columns **Session** (its path below the input root folder), **Run**, **Selected**, and one column per step. A step's cell reads `–` when the run does not record it, a check mark with the date and time it finished (`✓ Nov 30, 09:10`), or `⚠ Out of date` under the same rule as the status line. A session with no runs yet gets one row reading `No runs yet`.
