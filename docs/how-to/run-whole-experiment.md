# Run a whole experiment through Steps 2 to 4

Once you have tried your parameters on a few sessions, **Run Steps 2–4** in the sidebar
finishes the rest of the experiment in one click. It runs **Read Raw Data**,
**Preprocess**, and **PSTH Computation** on every selected run, and then **Group Analysis**
when a **Compare By** column is chosen on the Define Groups page.

## Before you start

Every session needs its runs created in **Step 1: Label Stores**, and every selected
session needs a run picked under **Existing Runs (Steps 2–5)** in the **Output Folder
Selection** card, the same as for the individual step buttons.

## Which parameters each run uses

**Run Steps 2–4** follows the **Parameter Source** section of the **Parameter Selection** card,
the same as the individual step buttons. In **Live From Card** every selected run gets the values
on the card. In **Run From Assignments** each run gets the parameters assigned to it, so sessions
that need different settings can run together; see
[Run sessions that need different parameters](different-parameter-sets.md). The button is off
while the card is in **Assign to Runs**.

A typical experiment goes like this:

1. Select one or two sessions and run Steps 2 to 4 on them with the individual buttons, adjusting
   the card until the results look right.
2. Assign those parameters to the runs that should use them, and repeat for any runs that need
   other settings.
3. Switch to **Run From Assignments**, select every session and every run you want analyzed, and
   click **Run Steps 2–4**.

Before anything runs, the button checks the PSTH window and significance settings of every
parameter set, and in **Run From Assignments** that every selected run has an assignment.

## Artifact removal

Runs that have been through **Remove Artifacts** have their artifacts removed again after
**Preprocess**, using the artifact windows and method they saved. Runs that never had
artifacts removed skip that step.

## While it runs

The status under the button names the step in progress, for example `Preprocess (2 of 4)`.
Each step runs on every selected run before the next one starts.

A session that fails a step is left out of the steps after it, and the other sessions carry on
to the end. When the run finishes, one error message lists every step that had failures and, for
each, the sessions that failed and why. Group Analysis is skipped when any session failed, since
its groups would average results that are missing or out of date. Each step's status and **View
Results** button in the sidebar show the outcome across the selected runs.
