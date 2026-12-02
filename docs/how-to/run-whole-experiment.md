# Run a whole experiment through Steps 2 to 4

Once you have tried your parameters on a few sessions, **Run Steps 2–4** in the sidebar
finishes the rest of the experiment in one click. It runs **Read Raw Data**,
**Preprocess**, and **PSTH Computation** on every selected run, and then **Group Analysis**
on the selected groups, if any.

## Before you start

Every session needs its runs created in **Step 1: Label Stores**, and every selected
session needs a run picked under **Existing Runs (Steps 2–5)** in the **Output Folder
Selection** card, the same as for the individual step buttons.

## Which parameters each run uses

Sessions that need different parameters go under different run names. For example, most
sessions might use a run named `default`, while sessions that open with an artifact use a
run named `long_drop` with a longer **Eliminate First Few Seconds**.

**Run Steps 2–4** runs each step once per run name. A run name uses the parameters its runs
saved in `GuPPyParamtersUsed.json` the last time any step ran on them. That is how a
prototype carries over to the whole experiment:

1. Select one or two sessions, pick their `long_drop` run, set the parameters on the
   homepage, and run Steps 2 to 4 on them with the individual buttons until the results
   look right.
2. Do the same for one or two `default` sessions.
3. Select every session and every run you want analyzed, and click **Run Steps 2–4**.

Each run named `long_drop` now runs with the parameters you settled on for the `long_drop`
prototypes, and each run named `default` with those of the `default` prototypes. A run name
that has never been run on any session uses the parameters on the homepage form.

Changing the homepage form after prototyping does not change a run name that already has
saved parameters. To change them, run a step on one of its runs again with the new
parameters.

If runs that share a run name saved different parameters, for example because you reran
one prototype with a new value and not the other, **Run Steps 2–4** stops before doing
anything and names the runs that disagree. Rerun a step on all of them with the parameters
you want, or give the runs that need other parameters their own run name.

## Artifact removal

Runs that have been through **Remove Artifacts** have their artifacts removed again after
**Preprocess**, using the artifact windows and method they saved. Runs that never had
artifacts removed skip that step.

## While it runs

The status under the button names the step and run name in progress, for example
`Preprocess · default (3 of 7)`. The steps run in order across every run name: all of
Read Raw Data, then all of Preprocess, and so on.

If any step fails, the run stops there and the error message names the step and run name
that failed. The steps before it keep their results. When everything finishes, each step's
status and **View Results** button in the sidebar show the outcome across the selected runs.
