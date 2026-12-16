# Pseudoreplication

Suppose you have collected some hierarchically organized fiber photometry data: you have 10 subjects, for each subject you recorded 10 sessions, and each session includes 10 trials. Five of your subjects received some experimental manipulation, let's say a gene knockout, and you want to know whether the knockout trials differ from the control trials. Naively, you might think that you can simply aggregate all the knockout trials and compare them against all the control trials. N = 1,000 trials, right? Wrong. If you were to analyze your data like this, you'd be falling right into the pitfall of pseudoreplication (Hurlbert, 1984).

It is a common pitfall: in one issue of *Nature Neuroscience*, 12% of papers pseudoreplicated their data and another 36% may have (Lazic, 2010). The trouble is that those 1,000 trials are not independent of each other. Trials from one session share that day's conditions: the animal's state, its motivation, and the signal quality of that recording. Sessions from one subject share that subject's fiber placement, sensor expression and physiology. So a trial resembles the other trials of its session more than trials from other sessions, and resembles the trials of its subject far more than trials from any other subject. Most statistical tests (including t-tests, Mann-Whitney U tests, and the non-parametric bootstrap) assume each sample is an independent draw from the population, and pooling all 1,000 trials breaks that assumption.

To see why that matters, take the extreme case: suppose you recorded a single trial and copied it 999 times. On paper you would have N = 1,000, and the standard error, which divides by the square root of N, would shrink by a factor of about 32, yet you would know exactly as much as you did from the one trial. Real trials from one subject fall between that extreme and true independence: each new trial from the same subject adds some information, but far less than a trial from a new subject would. The test cannot tell the difference. It counts every trial as an independent replicate, so it divides by the square root of a sample size you do not have, the error estimates come out too small, and the test reports many more false positives (type I errors) than its significance level promises.

## A worked example

Let's work through the knockout experiment from above, with a dopamine sensor in the nucleus accumbens and the peak z-scored reward response measured on every trial. Suppose the knockout does nothing. We simulate the data from the top down. Every subject's mean is drawn from a Gaussian centered on the population mean, every session's mean is drawn from a Gaussian centered on its subject's mean, and every trial is drawn from a Gaussian centered on its session's mean. Knockout and control subjects are drawn from the same population. By construction, then, trials from the same session resemble one another, and sessions from the same subject resemble one another.

```{figure} ../_static/images/pseudoreplication_explainer/fig1_generative_model.svg
:alt: Three stacked panels sharing one horizontal axis of peak reward response. The top panel shows a Gaussian for the population with ten subject means marked beneath it, three of them colored green, purple and brown. The middle panel shows a narrow Gaussian around each of those three subject means, with that subject's session means marked beneath it. The bottom panel shows a much wider Gaussian around one session mean from each of the three subjects, with that session's trials marked beneath it, so the three subjects' trials overlap heavily.

How the simulated data are generated. Top: subject means drawn around a population mean of 3 with a standard deviation of 1. Middle: session means drawn around three of those subjects' means with a standard deviation of 0.4. Bottom: trials drawn around one session mean from each of those subjects with a standard deviation of 3.
```

Running this simulation once gives one experiment: five wild-type and five knockout mice, each recorded for ten sessions of ten trials.

```{figure} ../_static/images/pseudoreplication_explainer/fig2_example_experiment.svg
:alt: Two panels. The left panel has ten columns, five wild-type mice in blue and five knockout mice in orange, each holding a cloud of faint trial dots, ten solid session dots and a black line at the mouse's average. Two of the wild-type mice sit higher than the rest and two of the knockout mice sit lower. The right panel shows each group's mean with standard error bars computed from every trial, where the bars are short and do not overlap.

One simulated experiment. Left: each column is one mouse, with its 100 trials as faint dots, its ten session averages as solid dots, and its overall average as a black line. Right: the mean and standard error of each group, computed from every trial.
```

If you pool every trial, a t-test on 500 trials against 500 gives p = 0.0005, and the knockout appears to blunt the reward response. Look at where the difference comes from, though. Two of the wild-type mice happen to respond strongly and two of the knockout mice weakly, and each brings 100 trials with it. The test treats every trial as a fresh draw from the population, so it believes it has seen many strong and weak responders when it has seen two of each.

Repeating the experiment 10,000 times, with the knockout still doing nothing, shows how often this happens.

```{figure} ../_static/images/pseudoreplication_explainer/fig3_false_positive_rate_pooled.svg
:alt: A line plot of the share of experiments called significant against trials per session. The red line for pooled trials starts at about 16% with one trial per session and climbs to about 79% at sixty, far above the dashed 5% line.

The share of 10,000 simulated experiments in which a t-test on pooled trials calls the knockout significant at p < 0.05, for different numbers of trials per session, with ten sessions per mouse. The dashed line marks 5%.
```

With 10 trials per session, pooling trials calls the knockout significant in 56% of the experiments, where the test promises 5%. Recording more trials makes it worse, reaching 79% at 60 trials per session, because each extra trial adds to N without adding a mouse.

## Avoiding pseudoreplication

The simplest remedy is to summarize the statistic of interest at each level of the hierarchy until you reach the appropriate unit of analysis. In our example, instead of pooling every trial into one big list, you average each session's trials, then each mouse's sessions, and treat the mouse averages as your data points. The test then has one sample per mouse, so its N is the number of mice and its error estimate is no longer artificially small.

Back in the example experiment, the test now has five numbers per group, one per mouse, and gives p = 0.33. With five mice per group, a gap this size between two random sets of mice is unremarkable.

```{figure} ../_static/images/pseudoreplication_explainer/fig4_pooled_versus_averaged.svg
:alt: Each group's mean with standard error bars for the example experiment, computed once from every trial, where the bars are short and do not overlap, and once from the five mouse averages, where the bars are long and overlap.

The mean and standard error of each group in the example experiment, computed from every trial and from the five mouse averages.
```

Across the 10,000 simulated experiments, testing the mouse averages calls the knockout significant in 5% of them, however many trials you record.

```{figure} ../_static/images/pseudoreplication_explainer/fig5_false_positive_rate.svg
:alt: The false positive plot from before with a second line added. The red line for pooled trials climbs from about 16% to about 79%. The black line for mouse averages stays on the dashed 5% line throughout.

The share of the same 10,000 simulated experiments called significant at p < 0.05, testing pooled trials and testing mouse averages. The dashed line marks 5%.
```

You might worry that dropping your N from 1,000 trials to 10 mice would defeat the point of recording so many trials. However, recording more trials still boosts statistical power through an indirect route. Averaging them makes each mouse's estimate less noisy, which helps most when single trials are noisy. The gain continues until the trial-to-trial noise left in each mouse's average is small next to the real differences between mice. In our simulation, where single trials vary three times as much as mice do, that takes about 100 trials per mouse. Beyond that, only more mice add power.

```{figure} ../_static/images/pseudoreplication_explainer/fig6_power.svg
:alt: A line plot of power against trials per mouse on a logarithmic axis from 1 to 1,000. The dark blue line for five mice per group rises from about 15% at one trial to about 75% at 100 trials and levels off near 80%. The gray line for ten mice per group rises from about 26% at one trial to about 97% at 50 trials and levels off near 98%.

Power to detect a knockout that lowers the mean response by 2, twice the spread between mice, testing mouse averages over 4,000 simulated experiments per point. Trials are recorded ten per session, so 1,000 trials per mouse means 100 sessions. The gray line, with twice as many mice, is shown for comparison.
```

## Hierarchical models

The main limitation of summarizing is imbalance. An average gives every mouse equal weight, whether it was recorded for one session or twenty, so when mice contribute very different amounts of data, the test makes less use of the better-measured mice and loses some power. Hierarchical (mixed-effects) models avoid this by modeling every level of the data directly, at the cost of a more complex model to specify, fit and check. With balanced data, the two approaches give the same answer, and even with moderate imbalance, McNabb and Murayama (2021) found that the simpler summarizing approach effectively controls false positives while maintaining sufficient power in many situations.

## Choosing the unit of analysis

The appropriate {term}`unit of analysis <unit_of_analysis>` is the smallest unit that can be treated as statistically independent in an experiment. Often, this is simply the subject due to reasons discussed above, but depending on the experimental setup, it might be the litter, cage, or something else. In general, the appropriate unit of analysis is the unit for which experimental conditions are assigned or computed. When mice are sorted into learners and non-learners, learner status is computed from each mouse's performance, so the unit is the mouse. When knockout and wild-type mice come from separate litters, every mouse in a litter has the same genotype, so the unit is the litter. When a drug is given in the drinking water, every mouse in a cage receives it together, so the unit is the cage. When two events are compared within a single session and the conclusion is about that session, the unit is the trial.

## In GuPPy

In GuPPy, pseudoreplication is avoided by the summarizing approach, which is described in detail above. The appropriate unit of analysis depends on how the experiment was designed, so GuPPy leaves that choice to you and averages down to whatever unit you pick. Within a single run, the units are trials: the run's mean PSTH, its standard error and its significance tests treat each trial as one sample, so their results describe that session. Within a group, the units are sessions by default, or any column of the {term}`session table <session_table>` you choose as the **Unit of Analysis**, such as subject, litter or cage. GuPPy then averages in nested steps, each session's trials into one response and each unit's sessions into one response, and computes the group's mean, standard error and significance tests across those units. GuPPy supports only one level of hierarchy above the session, so when mice are nested within litters and the litter is the unit, each litter's sessions are averaged together directly, without first averaging each mouse.

The unit you choose also decides how two groups are compared. Groups that hold the same units, such as drug and saline sessions from the same mice with the mouse as the unit, are compared paired, within each mouse, so the differences between mice drop out of the comparison. Groups that hold different units, such as knockout and wild-type mice, are compared unpaired. [PSTH significance](psth_significance.md) explains how the bootstrap resamples the units in each case, and [Group analysis](../how-to/group-analysis.md) walks through choosing the unit for a set of sessions.

## Further reading

- Hurlbert SH (1984). Pseudoreplication and the design of ecological field experiments. *Ecological Monographs* 54:187–211. [doi:10.2307/1942661](https://doi.org/10.2307/1942661)
- Lazic SE (2010). The problem of pseudoreplication in neuroscientific studies: is it affecting your analysis? *BMC Neuroscience* 11:5. [doi:10.1186/1471-2202-11-5](https://doi.org/10.1186/1471-2202-11-5)
- McNabb CB, Murayama K (2021). Unnecessary reliance on multilevel modelling to analyse nested data in neuroscience: When a traditional summary-statistics approach suffices. *Current Research in Neurobiology* 2:100024. [doi:10.1016/j.crneur.2021.100024](https://doi.org/10.1016/j.crneur.2021.100024)
