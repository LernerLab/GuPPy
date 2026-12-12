# Pseudoreplication

Photometry data is nested. Trials sit inside a session, sessions sit inside an animal, and animals sit inside an experimental group. A statistical test treats each of its samples as an independent observation of whatever the question is about. When the samples come from a lower level than the question, the test counts the same source several times over and reports more certainty than the data holds. This is pseudoreplication: the replicates are trials or sessions, while the question is about animals (Lazic, 2010).

## Why nested samples are not independent

Trials from one session resemble each other more than they resemble trials from another session. They share the fiber placement, the expression level and the animal's state that day. Sessions from one animal resemble each other in the same way, since they share the animal and its implant.

Treating them as independent overstates the sample size. Take a group of five animals, each recorded for ten sessions of twenty trials. Pooling every trial gives 1000 samples and pooling every session gives 50, but a claim about animals rests on five. A test run on the pooled samples produces an interval that is too narrow and reports effects more often than it should. McNabb and Murayama (2021) show in simulation that pooling nested data this way inflates the rate of false positives.

## Summarizing each level

The standard remedy is to summarize each level before moving up to the next. Each session's trials are averaged into one response, each animal's sessions are averaged into one response, and the test runs across those averages. It then has one sample per independent unit, and its n is the number of units. McNabb and Murayama (2021) found that this summary-statistics approach controls false positives for two-level data and is sufficiently powered in most circumstances, without needing a multilevel model.

## The unit of analysis

The level a test treats as independent is its {term}`unit of analysis <unit_of_analysis>`. There is no single right choice: the appropriate unit depends on the comparison being made, and choosing it well takes some thought about what the claim is about and what the samples share.

A comparison between two sessions, or between two events within one session, is a claim about those recordings, and their trials are a legitimate unit. A comparison between two groups of animals is a claim about the populations the animals were drawn from, so it needs at least one sample per animal, and the animal is often the right unit. When every session in a group comes from a different animal, sessions and animals coincide and both choices give the same n.

The animal is not always enough, though. Animals can be clustered too: littermates share genetics and early environment, and a cohort shares its housing, its surgery dates and the rig's condition over the weeks it was recorded. If the groups being compared were drawn litter by litter or cohort by cohort, animals within one litter or cohort are not independent samples of the population, and the unit has to move up to the litter or the cohort. Which clusters matter depends on how the experiment was designed and run, so it is a judgment about the study, not something the data can settle.

The unit of analysis also decides whether a within-animal design can be tested as one. When drug and saline sessions come from the same animals, each animal serves as its own control, and the question is whether the response changes within an animal. With the animal as the unit, both groups hold the same animals, so each animal's drug response can be paired with its saline response. With the session as the unit, every session belongs to only one of the two groups, so there is nothing to pair, and the comparison has to treat the groups as independent samples. That test is widened by how much the animals differ from each other, and it can miss a consistent within-animal effect that is small next to those differences.

## Costs of averaging

Averaging discards the spread between an animal's sessions, and every animal counts equally whether it contributed one session or ten. Lazic (2010) lists averaging as a remedy for pseudoreplication and names both drawbacks. McNabb and Murayama (2021) found that a test on subject averages stays close to a mixed-effects model when the number of sessions per subject varies moderately. When it varies substantially they suggest weighting each subject's average by its inverse variance, which GuPPy does not do. Their results cover two levels only.

## In GuPPy

Within a run, the unit of analysis is the trial. Group Analysis reduces each session to one average response per event, and the **Unit of Analysis** setting in the Home tab's Significance Testing section chooses the unit for each group. **Session**, the default, keeps every session as its own unit. Any session-table column can be chosen instead. A column such as `subject` averages each group's sessions into one response per subject before the group's mean, standard error and significance test are computed, so a group of five animals with ten sessions each has an n of five. A `litter` or `cohort` column works the same way, averaging each group's sessions into one response per litter or cohort, with every session counted equally within it.

[PSTH significance](psth_significance.md) describes how each comparison resamples these units, and when two groups are compared paired.

## Further reading

- Lazic SE (2010). The problem of pseudoreplication in neuroscientific studies: is it affecting your analysis? *BMC Neuroscience* 11:5. [doi:10.1186/1471-2202-11-5](https://doi.org/10.1186/1471-2202-11-5)
- McNabb CB, Murayama K (2021). Unnecessary reliance on multilevel modelling to analyse nested data in neuroscience: When a traditional summary-statistics approach suffices. *Current Research in Neurobiology* 2:100024. [doi:10.1016/j.crneur.2021.100024](https://doi.org/10.1016/j.crneur.2021.100024)
