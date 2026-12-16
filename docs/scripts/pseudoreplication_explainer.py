# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib",
#     "numpy",
#     "scipy",
# ]
# ///
"""Generate SVG figures for the pseudoreplication explanation page.

Every figure is drawn from simulated peak reward responses, generated top down: each
subject's mean is drawn from a Gaussian around the population mean, each session's mean
from a Gaussian around its subject's mean, and each trial from a Gaussian around its
session's mean. In Figures 1 to 5 both genotypes come from the same population, so every
significant result is a false positive. In Figure 6 the knockout lowers the mean response.

Run with:

    uv run docs/scripts/pseudoreplication_explainer.py

Outputs are written directly to docs/_static/images/pseudoreplication_explainer/.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent.parent / "_static" / "images" / "pseudoreplication_explainer"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.transparent": True,
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "axes.edgecolor": "#444444",
        "axes.labelcolor": "#444444",
        "xtick.color": "#444444",
        "ytick.color": "#444444",
        "text.color": "#222222",
        "axes.titlesize": 11,
    }
)

COLOR_WILD_TYPE = "#1f77b4"
COLOR_KNOCKOUT = "#ff7f0e"
LEVEL_COLORS = {"Trials": "#d62728", "Mice": "#222222"}
LEVEL_NAMES = {"Trials": "Trials pooled", "Mice": "Mouse averages"}

POPULATION_MEAN = 3.0
SUBJECT_SD = 1.0
SESSION_SD = 0.4
TRIAL_SD = 3.0
KNOCKOUT_EFFECT = 2.0
MICE_PER_GROUP = 5
SESSIONS_PER_MOUSE = 10
TRIALS_PER_SESSION = 10
NUMBER_OF_SIMULATED_EXPERIMENTS = 10_000


def simulate_group(*, rng: np.random.Generator, number_of_experiments: int, trials: int) -> np.ndarray:
    """Peak z-scores shaped (experiments, mice, sessions, trials) for one group of mice."""
    subject_means = rng.normal(POPULATION_MEAN, SUBJECT_SD, (number_of_experiments, MICE_PER_GROUP, 1, 1))
    session_means = rng.normal(
        subject_means, SESSION_SD, (number_of_experiments, MICE_PER_GROUP, SESSIONS_PER_MOUSE, 1)
    )
    return rng.normal(session_means, TRIAL_SD, (number_of_experiments, MICE_PER_GROUP, SESSIONS_PER_MOUSE, trials))


def samples_at_each_level(group: np.ndarray) -> dict[str, np.ndarray]:
    """The samples a test sees at each unit of analysis, shaped (experiments, samples)."""
    number_of_experiments = group.shape[0]
    return {
        "Trials": group.reshape(number_of_experiments, -1),
        "Mice": group.mean(axis=(2, 3)),
    }


def p_values_at_each_level(*, wild_type: np.ndarray, knockout: np.ndarray) -> dict[str, np.ndarray]:
    """Return the t-test p-value of every experiment, testing pooled trials and testing mouse averages."""
    wild_type_samples = samples_at_each_level(wild_type)
    knockout_samples = samples_at_each_level(knockout)
    return {
        level: stats.ttest_ind(wild_type_samples[level], knockout_samples[level], axis=1).pvalue
        for level in wild_type_samples
    }


def example_experiment() -> tuple[np.ndarray, np.ndarray]:
    """One experiment where pooled trials find a genotype effect and mouse averages do not.

    That outcome is a common one, and the knockout group happening to respond less makes it
    read as a result. Every mouse stays within the typical range of the population, so the
    example does not lean on an outlier.
    """
    for seed in range(5000):
        rng = np.random.default_rng(seed)
        wild_type = simulate_group(rng=rng, number_of_experiments=1, trials=TRIALS_PER_SESSION)
        knockout = simulate_group(rng=rng, number_of_experiments=1, trials=TRIALS_PER_SESSION)
        p_values = p_values_at_each_level(wild_type=wild_type, knockout=knockout)
        if (
            p_values["Trials"][0] < 1e-3
            and p_values["Mice"][0] > 0.3
            and knockout.mean() < wild_type.mean()
            and np.all(np.abs(np.concatenate([wild_type, knockout]).mean(axis=(2, 3)) - POPULATION_MEAN) < 1.6)
        ):
            return wild_type[0], knockout[0]
    raise RuntimeError("No seed gave the intended example.")


def mean_and_standard_error(values: np.ndarray) -> tuple[float, float]:
    """Return the mean of the values and its standard error."""
    return values.mean(), values.std(ddof=1) / np.sqrt(values.size)


def gaussian(x: np.ndarray, mean: float, sd: float) -> np.ndarray:
    """Return the Gaussian probability density at each x."""
    return np.exp(-0.5 * ((x - mean) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))


def figure_1_generative_model() -> None:
    """Draw how subject, session and trial values are generated."""
    rng = np.random.default_rng(3)
    x = np.linspace(-7, 13, 800)
    subject_means = np.sort(rng.normal(POPULATION_MEAN, SUBJECT_SD, 2 * MICE_PER_GROUP))
    shown_subjects = (1, 5, 8)
    subject_colors = ("#2ca02c", "#9467bd", "#8c564b")

    figure, axes = plt.subplots(3, 1, figsize=(8, 5.6), sharex=True)
    population_axes, session_axes, trial_axes = axes

    population_axes.plot(x, gaussian(x, POPULATION_MEAN, SUBJECT_SD), color="#222222", lw=1.8)
    population_axes.vlines(subject_means, 0, 0.06, color="#999999", lw=1.5)
    for subject_index, color in zip(shown_subjects, subject_colors, strict=False):
        population_axes.vlines(subject_means[subject_index], 0, 0.06, color=color, lw=2.5)
    population_axes.set_title("Subject means, drawn around the population mean", loc="left")

    for subject_index, color in zip(shown_subjects, subject_colors, strict=False):
        subject_mean = subject_means[subject_index]
        session_means = rng.normal(subject_mean, SESSION_SD, SESSIONS_PER_MOUSE)
        session_axes.plot(x, gaussian(x, subject_mean, SESSION_SD), color=color, lw=1.8)
        session_axes.vlines(session_means, 0, 0.12, color=color, lw=1.2, alpha=0.8)

        session_mean = session_means[0]
        trials = rng.normal(session_mean, TRIAL_SD, TRIALS_PER_SESSION)
        trial_axes.plot(x, gaussian(x, session_mean, TRIAL_SD), color=color, lw=1.8)
        trial_axes.vlines(trials, 0, 0.04, color=color, lw=1.2, alpha=0.8)
    session_axes.set_title("Session means, drawn around each subject's mean (three subjects shown)", loc="left")
    trial_axes.set_title("Trials, drawn around each session's mean (one session per subject shown)", loc="left")

    for panel in axes:
        panel.set_yticks([])
        panel.spines["left"].set_visible(False)
        panel.set_ylim(bottom=0)
    trial_axes.set_xlabel("Peak reward response (z-score)")
    figure.tight_layout()
    figure.savefig(OUT / "fig1_generative_model.svg", bbox_inches="tight")
    plt.close(figure)


def draw_group_summary(
    *, axes: plt.Axes, wild_type: np.ndarray, knockout: np.ndarray, levels: tuple[str, ...]
) -> None:
    """Draw each group's mean and standard error, computed from the samples at each of the levels."""
    wild_type_samples = samples_at_each_level(wild_type[None])
    knockout_samples = samples_at_each_level(knockout[None])
    tick_labels = []
    for level_index, level in enumerate(levels):
        wild_type_values, knockout_values = wild_type_samples[level][0], knockout_samples[level][0]
        p_value = stats.ttest_ind(wild_type_values, knockout_values).pvalue
        tick_labels.append(f"{LEVEL_NAMES[level]}\nn = {wild_type_values.size}\np = {p_value:.2g}")
        for offset, values, color in ((-0.15, wild_type_values, COLOR_WILD_TYPE), (0.15, knockout_values, COLOR_KNOCKOUT)):
            mean, standard_error = mean_and_standard_error(values)
            axes.errorbar(level_index + offset, mean, yerr=standard_error, fmt="o", color=color, ms=6, capsize=4, lw=1.6)
    axes.set_xticks(range(len(levels)), tick_labels)
    axes.tick_params(axis="x", length=0)
    axes.set_xlim(-0.6, len(levels) - 0.4)
    axes.set_title("Group mean ± standard error", loc="left")
    axes.set_ylabel("Peak reward response (z-score)")
    axes.legend(
        handles=[
            plt.Line2D([], [], marker="o", ls="", color=COLOR_WILD_TYPE, label="Wild-type"),
            plt.Line2D([], [], marker="o", ls="", color=COLOR_KNOCKOUT, label="Knockout"),
        ],
        frameon=False,
        loc="lower left",
    )


def figure_2_example_experiment(*, wild_type: np.ndarray, knockout: np.ndarray) -> None:
    """Draw one simulated experiment and its group means computed from pooled trials."""
    rng = np.random.default_rng(1)
    figure, (data_axes, summary_axes) = plt.subplots(
        1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [2.2, 0.7]}
    )

    for group_index, (group, color) in enumerate(((wild_type, COLOR_WILD_TYPE), (knockout, COLOR_KNOCKOUT))):
        for mouse_index, mouse in enumerate(group):
            position = group_index * (MICE_PER_GROUP + 1) + mouse_index
            trials = mouse.ravel()
            data_axes.scatter(
                position + rng.uniform(-0.3, 0.3, trials.size), trials, s=3, color=color, alpha=0.18, lw=0
            )
            data_axes.scatter(
                position + np.linspace(-0.2, 0.2, SESSIONS_PER_MOUSE),
                mouse.mean(axis=1),
                s=26,
                color=color,
                edgecolor="white",
                lw=0.8,
                zorder=3,
            )
            data_axes.hlines(mouse.mean(), position - 0.32, position + 0.32, color="#222222", lw=1.8, zorder=4)
    data_axes.set_xticks(
        [MICE_PER_GROUP / 2 - 0.5, MICE_PER_GROUP + 1 + MICE_PER_GROUP / 2 - 0.5], ["Wild-type mice", "Knockout mice"]
    )
    data_axes.tick_params(axis="x", length=0)
    data_axes.set_ylabel("Peak reward response (z-score)")
    data_axes.set_title("Faint dots: trials.  Solid dots: session averages.  Black line: mouse average", loc="left")

    draw_group_summary(axes=summary_axes, wild_type=wild_type, knockout=knockout, levels=("Trials",))

    figure.tight_layout()
    figure.savefig(OUT / "fig2_example_experiment.svg", bbox_inches="tight")
    plt.close(figure)


def figure_4_pooled_versus_averaged(*, wild_type: np.ndarray, knockout: np.ndarray) -> None:
    """Draw the example experiment's group means computed from pooled trials and from mouse averages."""
    figure, axes = plt.subplots(figsize=(4.4, 4.2))
    draw_group_summary(axes=axes, wild_type=wild_type, knockout=knockout, levels=tuple(LEVEL_COLORS))
    figure.tight_layout()
    figure.savefig(OUT / "fig4_pooled_versus_averaged.svg", bbox_inches="tight")
    plt.close(figure)


def false_positive_rates() -> tuple[np.ndarray, dict[str, list[float]]]:
    """Return the trials per session simulated and the false positive rate at each level for each."""
    rng = np.random.default_rng(0)
    trial_counts = np.array([1, 5, 10, 20, 30, 45, 60])
    rates = {level: [] for level in LEVEL_COLORS}
    for trials in trial_counts:
        wild_type = simulate_group(rng=rng, number_of_experiments=NUMBER_OF_SIMULATED_EXPERIMENTS, trials=trials)
        knockout = simulate_group(rng=rng, number_of_experiments=NUMBER_OF_SIMULATED_EXPERIMENTS, trials=trials)
        for level, p_values in p_values_at_each_level(wild_type=wild_type, knockout=knockout).items():
            rates[level].append((p_values < 0.05).mean())
    print("trials", trial_counts.tolist())
    for level, level_rates in rates.items():
        print(level, np.round(level_rates, 3).tolist())
    return trial_counts, rates


def draw_false_positive_rate(
    *, trial_counts: np.ndarray, rates: dict[str, list[float]], levels: tuple[str, ...], filename: str
) -> None:
    """Draw the false positive rate at each of the levels against trials per session."""
    figure, axes = plt.subplots(figsize=(7, 3.8))
    axes.axhline(0.05, color="#999999", ls="--", lw=1)
    for level in levels:
        color = LEVEL_COLORS[level]
        axes.plot(trial_counts, rates[level], "o-", color=color, lw=2, ms=5)
        label_offset = 0.09 if level == "Mice" else 0
        axes.text(trial_counts[-1] + 1.5, rates[level][-1] + label_offset, LEVEL_NAMES[level], va="center", color=color)
    axes.set_xlim(0, trial_counts[-1] + 22)
    axes.set_xticks(range(0, trial_counts[-1] + 1, 10))
    axes.set_ylim(0, 1)
    axes.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    axes.set_xlabel("Trials per session (ten sessions per mouse)")
    axes.set_ylabel("Experiments called significant")
    axes.set_title(
        f"{NUMBER_OF_SIMULATED_EXPERIMENTS:,} simulated experiments per point, genotype has no effect", loc="left"
    )
    figure.tight_layout()
    figure.savefig(OUT / filename, bbox_inches="tight")
    plt.close(figure)


def simulate_mouse_averages(
    *, rng: np.random.Generator, number_of_experiments: int, mice: int, trials_per_mouse: int, mean: float
) -> np.ndarray:
    """Each mouse's average over all its trials, recorded ten per session, shaped (experiments, mice)."""
    sessions = max(1, trials_per_mouse // TRIALS_PER_SESSION)
    trials_per_session = min(trials_per_mouse, TRIALS_PER_SESSION)
    subject_means = rng.normal(mean, SUBJECT_SD, (number_of_experiments, mice, 1, 1))
    session_means = rng.normal(subject_means, SESSION_SD, (number_of_experiments, mice, sessions, 1))
    trials = rng.normal(session_means, TRIAL_SD, (number_of_experiments, mice, sessions, trials_per_session))
    return trials.mean(axis=(2, 3))


def figure_6_power() -> None:
    """Draw the power of a test on mouse averages against trials per mouse."""
    rng = np.random.default_rng(11)
    number_of_experiments = 4000
    trial_counts = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000])
    mice_counts = (MICE_PER_GROUP, 2 * MICE_PER_GROUP)
    mice_colors = ("#08306b", "#999999")
    figure, axes = plt.subplots(figsize=(7, 3.8))
    for mice, color in zip(mice_counts, mice_colors, strict=False):
        power = []
        for trials in trial_counts:
            wild_type = simulate_mouse_averages(
                rng=rng, number_of_experiments=number_of_experiments, mice=mice, trials_per_mouse=trials, mean=POPULATION_MEAN
            )
            knockout = simulate_mouse_averages(
                rng=rng,
                number_of_experiments=number_of_experiments,
                mice=mice,
                trials_per_mouse=trials,
                mean=POPULATION_MEAN - KNOCKOUT_EFFECT,
            )
            power.append((stats.ttest_ind(wild_type, knockout, axis=1).pvalue < 0.05).mean())
        print(mice, np.round(power, 3).tolist())
        axes.plot(trial_counts, power, "o-", color=color, lw=2, ms=5)
        axes.text(trial_counts[-1] * 1.3, power[-1], f"{mice} mice per group", va="center", color=color)
    axes.set_xscale("log")
    axes.set_xlim(0.8, trial_counts[-1] * 8)
    axes.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    axes.set_ylim(0, 1)
    axes.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    axes.set_xlabel("Trials per mouse (ten per session)")
    axes.set_ylabel("Power")
    axes.set_title(
        f"Knockout lowers the mean by {KNOCKOUT_EFFECT:g}, tested on mouse averages", loc="left"
    )
    figure.tight_layout()
    figure.savefig(OUT / "fig6_power.svg", bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    figure_1_generative_model()
    example_wild_type, example_knockout = example_experiment()
    figure_2_example_experiment(wild_type=example_wild_type, knockout=example_knockout)
    trial_counts, rates = false_positive_rates()
    draw_false_positive_rate(
        trial_counts=trial_counts, rates=rates, levels=("Trials",), filename="fig3_false_positive_rate_pooled.svg"
    )
    figure_4_pooled_versus_averaged(wild_type=example_wild_type, knockout=example_knockout)
    draw_false_positive_rate(
        trial_counts=trial_counts, rates=rates, levels=tuple(LEVEL_COLORS), filename="fig5_false_positive_rate.svg"
    )
    figure_6_power()
