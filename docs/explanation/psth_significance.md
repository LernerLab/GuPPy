# PSTH significance

PSTH significance tests a [PSTH](psth.md) at every timepoint in its window, marking the stretches where the response differs from baseline, or from another event's response. Testing every timepoint means the window of interest does not have to be chosen in advance.

Three kinds of comparison are computed:

- **Against zero.** Is this event's response different from baseline? Computed for every event automatically.
- **Between two events.** Is the response to event A different from the response to event B? Computed for the event pairs listed under Event Comparisons in the Home tab's Significance Testing section.
- **Between two groups.** Is a group's response to an event different from another group's? Computed by Group Analysis for every pair of groups made from the same Group By column.

## The bootstrap

The figures in this section and the next are drawn from one example session, a single recording site with eighteen trials.

At each timepoint, GuPPy computes a confidence interval on the mean across trials — or, for a comparison between two events, on the difference between the two means. Timepoints whose interval excludes zero are candidates for significance.

The interval is built by resampling rather than from a formula:

1. Draw a resample of *n* trials, with replacement, from the *n* real trials. The resample is always the same size as the original, so some trials appear more than once and others not at all.
2. Average them into one synthetic mean waveform.
3. Repeat — 1000 times by default, set by **Bootstrap Resamples**.
4. At each timepoint there are now 1000 resampled means, one per repeat. Sorted, they form a distribution, and the interval's lower and upper bounds are two percentiles of it.

![A four-panel figure. Top left: eighteen individual trials as thin grey lines, a few of them responding far more strongly than the rest, with their mean overlaid in blue, and two dotted vertical lines marking a baseline timepoint at minus one second and a peak timepoint at one second. Top right: the same time axis with 150 resampled means drawn as faint blue lines, clustered tightly around the mean, showing how little the average moves from one resample to the next. Bottom left: a histogram of the resampled means at the baseline timepoint, spread across zero, with the two interval bounds drawn either side of zero so the interval contains it. Bottom right: a histogram of the resampled means at the peak timepoint, sitting well above one, with zero far to its left and both interval bounds above zero so the interval excludes it.](../_static/images/psth_significance_explainer/fig1_bootstrap_mechanism.svg)

The bottom row is where the test happens. At the baseline timepoint the resampled means straddle zero and the interval contains it, so that timepoint is not significant. At the peak they sit well clear of zero and the interval excludes it, so it is. This significance check is repeated for every timepoint, generating a time series of significance values.

Step 4 above leaves open *which* two percentiles to take. For a 95% interval the naive answer is the 2.5th and the 97.5th. That is the right answer only if the distribution of resampled means is centered on the observed mean and equally spread either side of it, and photometry data often satisfies neither condition.

GuPPy takes the **bias-corrected and accelerated (BCa)** percentiles instead of the plain 2.5th and 97.5th. The name is just the two corrections it makes:

- **Bias correction** handles a distribution that is off-center. If the resampled means do not fall half above and half below the observed mean, this measures how lopsided they are and moves both percentiles in that direction.
- **Acceleration** handles a spread that is not constant. How wide the resampling distribution comes out often depends on the value of the mean itself — a larger response tends to be a more variable one — and this measures how quickly the width changes with the mean and adjusts the percentiles to match.

Both corrections are zero when the distribution is centered and evenly spread, which is why the two sets of bounds sit on top of each other in the left panel below. The more lopsided it is, the further they move. The interval's coverage is set by **Significance Level (alpha)**, so the default `0.05` asks for 95%.

![The same two distributions as the bottom row above, now with both sets of bounds drawn on them: the naive 2.5th and 97.5th percentiles as grey dashed lines and the BCa percentiles as solid red lines. Left, at the baseline timepoint, the distribution is evenly spread and the two sets of bounds sit on top of one another. Right, at the peak, the few strongly responding trials make the distribution lopsided and the BCa bounds are visibly shifted to the right of the percentile ones at both ends.](../_static/images/psth_significance_explainer/fig2_bca_percentiles.svg)

## Minimum duration

Because each timepoint's interval is computed on its own, and because a PSTH window holds several thousand timepoints, some of them will clear zero by chance even when there is no real response to find. This is the multiple-comparisons problem, spread along the time axis. Those chance hits do not cluster in time, though: they land at scattered single timepoints, whereas a real response holds the interval clear of zero across a whole stretch of neighboring ones.

GuPPy separates them by duration, using a rule of thumb: consecutive significant timepoints form a run, and a run is kept only if it is longer than **twice the moving-average filter window** set in Step 3.

The threshold is twice the window because a run that long is the most that one or two chance deviations can produce between them. A moving average over N samples spreads each input sample across N output samples, so a single chance deviation comes out N samples wide, and two of them landing within N of each other merge into a run of at most 2N. Going beyond 2N takes three or more chance deviations falling in the right places at once, so a longer run is taken to come from the signal instead.

This is what controls the many comparisons. Instead of tightening the threshold each individual test has to clear, it requires neighboring tests to agree with each other, which chance hits do not do.

![The same kind of plot with two bars along the top. The upper grey bar marks every timepoint whose interval excludes zero, showing scattered isolated marks across the whole window alongside a solid block over the response. The lower red bar shows only the stretches longer than the filter window, which removes every isolated mark and leaves the block over the response.](../_static/images/psth_significance_explainer/fig3_minimum_duration.svg)

A filter window of zero leaves no shortest feature to compare against, which is why the significance test requires a non-zero one.

The **Event vs Baseline** card on the PSTH Comparisons tab in Step 5 plots all of this together: the mean PSTH, its confidence interval, and a bar over the stretches where the interval excluded zero for longer than the duration threshold. Below it, one trace per trial shows the responses the mean was taken from.

![A mean PSTH plotted as a blue line with its 95% bootstrap confidence interval shaded around it and a dashed line at zero. A red bar along the top of the plot spans the stretch where the interval excludes zero, running from shortly before the event to about two seconds after it.](../_static/images/psth_significance_explainer/fig4_significance_result.svg)

## Group analysis

Everything above describes a single session. The trials being resampled are that session's trials, and the interval they produce is a statement about that session.

A group asks a broader question: not what happened in one recording, but what holds across a set of them. Photometry data is nested — trials sit inside a session, and sessions sit inside a group — and by the time a group reaches the significance test, Group Analysis has already reduced each of its sessions to one average response per event. Those session averages are what the bootstrap resamples, so the interval it produces describes the group.

The level whose members the bootstrap resamples is the {term}`unit of analysis <unit_of_analysis>`. Within a run it is the trial. Within a group it is the session by default, or the subject when the subject column is chosen as **Unit of Analysis** in the Home tab's Significance Testing section.

![A five-panel figure. Across the top, three sessions are shown side by side in orange, green and purple, each panel holding that session's individual trials as faint lines with the session's average drawn boldly over them; the three respond with visibly different strength, weakest on the left and strongest on the right. Bottom left: every session's average on one axis, the three highlighted ones keeping their colors and the rest in grey, with the group mean over them in black. Bottom right: that same black group mean with its 95% confidence interval shaded around it and a red bar along the top spanning the stretch found significant.](../_static/images/psth_significance_explainer/fig5_group_significance.svg)

Summarizing each level of the hierarchy before moving up to the next is the standard treatment for nested data, and in many circumstances it is sufficient on its own. It is what makes the result a claim about the group rather than about the particular trials that happened to be recorded.

Trials from one session are not independent observations of the wider population; they resemble each other more than they resemble trials from another session. Analyzing them as though they were independent — pooling every trial from every session into a single sample — inflates the rate of false positives. See [Further reading](#further-reading) for the paper behind both points.

A comparison inside a group tests one event against zero, or two events against each other, using the group's units. Two events in a group are compared paired. Every unit holds a response to both events, so GuPPy takes each unit's difference between them and resamples those differences, and the interval reflects how consistent the difference is across units. Two events in a run are compared unpaired, since each trial belongs to one event only, and each event's trials are resampled on their own.

## Counting each animal once

The same reasoning applies one level up. The group test treats each column of a group's PSTH as an independent sample, which holds when every session comes from a different animal. An animal's sessions resemble each other more than they resemble another animal's, though, so when one animal contributes several sessions to a group, treating them as separate samples overstates the group's n, narrows its interval, and reports effects more often than it should. This is pseudoreplication: the replicates are sessions, while the question is about animals (Lazic, 2010).

Choosing the subject column as the unit of analysis applies the same remedy as before, summarizing the lower level first. Group Analysis averages each subject's sessions into one response, and the group's mean, standard error and significance test are computed across subjects, so a group of five animals with ten sessions each has an n of five.

Averaging has costs. The spread between a subject's sessions is discarded, and every subject counts equally whether it contributed one session or ten. Lazic (2010) lists averaging as a remedy for pseudoreplication and names both drawbacks. McNabb and Murayama (2021) found in simulation that a test on subject averages controls false positives for two-level data, and that it stays close to a mixed-effects model when the number of sessions per subject varies moderately. When it varies substantially they suggest weighting each subject's average by its inverse variance, which GuPPy does not do. Their results cover two levels only.

## Comparing two groups

When the column you group by has two or more values, Group Analysis also compares every pair of its groups, asking whether one group's mean PSTH differs from the other's. The interval is a BCa bootstrap interval on the difference between the two group means, computed at every timepoint and filtered by the same minimum duration as above. How the groups are resampled depends on whether they hold the same units.

A group's units are the columns its PSTH holds: one per member session, or one per subject when the subject is the unit of analysis. Groups such as males and females hold different animals, so no unit appears in both. Their comparison is unpaired: each group is resampled on its own, and the interval reflects how much the group means vary given the spread of units within each group.

Groups such as drug and saline sessions from the same animals hold the same units, as long as the subject is the unit of analysis. Each animal then serves as its own control, and the question is whether the response changes within an animal. Their comparison is paired: GuPPy takes each unit's difference between the two groups and resamples those differences, so the interval reflects how consistent the change is across animals and is not widened by how much the animals differ from each other. A consistent within-animal effect that is small next to the differences between animals can be detected by the paired comparison and missed by an unpaired one.

With the session as the unit of analysis, a session belongs to only one group, so two groups never share a unit and every comparison is unpaired. For a within-animal design this is the wrong test and gives up most of its power. Choosing the subject as the unit of analysis is what lets drug and saline be compared within each animal.

GuPPy reads the design off the unit names, so there is nothing else to choose. Groups that share any unit are compared paired. A unit that only one of the two groups holds, such as an animal with no saline session, has nothing to be paired with, so it is left out of the comparison and GuPPy warns which units were dropped.

The **Group A vs Group B** card on the PSTH Comparisons tab in Step 5 draws both group means with their standard-error bands on one plot, one trace per unit below it, and then the difference with its confidence interval and a bar over the stretches where the interval excluded zero for longer than the duration threshold. The **Event A vs Event B** card shows a comparison between two events the same way, in a run or a group.

## Limitations

**Sessions in a group are treated as independent when the session is the unit of analysis.** If several sessions come from the same animal they are not independent, and the interval will be too narrow in the same way. With the subject as the unit of analysis, each subject's sessions are averaged first and the subject averages are resampled instead; see [Counting each animal once](#counting-each-animal-once).

**A significant stretch does not pin down when the response started.** The result says the effect lies somewhere in that stretch, not that it begins at its left edge. Reading a precise onset off a boundary is the most common way this kind of analysis is over-read.

**A response shorter than the duration threshold is discarded.** The threshold cannot tell a brief real response from a chance hit, so it removes both. A wider moving-average filter window raises the threshold and discards more.

**The duration rule is not a calibrated false-positive rate.** The 2N threshold covers what the moving-average filter can build out of unstructured noise. A real recording carries noise structure of its own on top of that, which can hold the interval clear of zero for longer.

**Small samples give unreliable intervals.** Below three trials or sessions the bootstrap cannot run and the comparison is skipped. Between three and five it runs but is driven by a handful of distinct resamples; GuPPy logs a warning, and the sample count is recorded in the output.

**Some timepoints have no interval.** Trials near the start or end of a recording have their PSTH windows padded, and artifact removal blanks stretches of others. Where too few trials overlap at a timepoint, no interval can be computed there and that timepoint is reported as not significant. GuPPy warns when this affects a large fraction of a window.

## Outputs

Each comparison against zero or between two events is written as its own table under `psth_significance_output/` in the run or group folder. Each comparison between two groups is written to a `<a>_vs_<b>_comparison/` folder beside the groups. Every table gives the time axis, the estimate, both interval bounds, the significance flag, the alpha it was computed at, and the sample count. The bounds are kept alongside the flag so a reader can see how close a non-significant stretch came and how wide the interval is where the sample size is small.

See [Outputs](../reference/outputs.md) for the file layout and [Parameters](../reference/parameters.md) for the settings that control the test.

## Further reading

The bootstrap is computed by [`scipy.stats.bootstrap`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) with `method="BCa"`. Its documentation covers the method and its references in more detail.

On summarizing nested data: [McNabb and Murayama (2021), *Current Research in Neurobiology*](https://pmc.ncbi.nlm.nih.gov/articles/PMC9559079/) show that analyzing nested data as though the points were independent of one another — pooling — inflates Type I error. On the other hand, summarizing each level (ex. averaging) and analyzing the summaries is reliable, robust, and sufficiently powered in most circumstances.

On pseudoreplication and choosing the subject as the unit of analysis:

- Lazic SE (2010). The problem of pseudoreplication in neuroscientific studies: is it affecting your analysis? *BMC Neuroscience* 11:5. [doi:10.1186/1471-2202-11-5](https://doi.org/10.1186/1471-2202-11-5)
- McNabb CB, Murayama K (2021). Unnecessary reliance on multilevel modelling to analyse nested data in neuroscience: When a traditional summary-statistics approach suffices. *Current Research in Neurobiology* 2:100024. [doi:10.1016/j.crneur.2021.100024](https://doi.org/10.1016/j.crneur.2021.100024)
