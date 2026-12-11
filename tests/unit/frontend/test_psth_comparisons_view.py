import numpy as np
import pytest

from guppy.frontend.psth_comparisons_view import (
    ComparisonRun,
    ComparisonSettings,
    PsthComparisonsView,
    describe_baseline,
    describe_difference,
    split_columns,
    unit_options,
)

SUBJECT_BASELINES = {"s1": 1.0, "s2": 2.0, "s3": 4.0}


def comparison_run(*, path: str, session: str, attributes: dict[str, str]) -> ComparisonRun:
    return ComparisonRun(
        path=path, session=session, attributes=attributes, events=["reward", "cue"], available_metrics=["z_score"]
    )


@pytest.fixture
def runs(make_psth_output_folder):
    """Three subjects, each with a saline session and a drug session whose response is 1 larger."""
    runs = []
    for subject, baseline in SUBJECT_BASELINES.items():
        for treatment, offset in (("saline", 0.0), ("drug", 1.0)):
            session = f"{subject}/{treatment}"
            value = baseline + offset
            folder = make_psth_output_folder(f"{session}/output_1", events=["reward", "cue"], mean=[value] * 3)
            runs.append(
                comparison_run(
                    path=str(folder),
                    session=session,
                    attributes={"subject": subject, "treatment": treatment, "note": "", "run name": "1"},
                )
            )
    return runs


@pytest.fixture
def view(runs, panel_extension):
    return PsthComparisonsView(
        runs=runs, settings=ComparisonSettings(significance_level=0.05, num_resamples=200, filter_window=1)
    )


class TestUnitOptions:
    def test_one_session_offers_only_the_trial(self, runs):
        assert unit_options(runs=runs[:1]) == ["Trial"]

    def test_many_sessions_offer_every_filled_column(self, runs):
        # "note" is empty and "run name" names an analysis, so neither is offered.
        assert unit_options(runs=runs) == ["Trial", "Session", "subject", "treatment"]

    def test_an_excluded_column_is_not_offered(self, runs):
        assert unit_options(runs=runs, excluded="treatment") == ["Trial", "Session", "subject"]


class TestSplitColumns:
    def test_columns_with_fewest_values_come_first(self, runs):
        assert split_columns(runs) == ["treatment", "subject"]


class TestCaptions:
    def test_baseline_names_the_unit_and_count(self):
        caption = describe_baseline(event="reward_dms", unit="subject", n=10, sessions=100, confidence=95)

        assert "Unit of analysis: subject, n = 10." in caption
        assert "pooled" not in caption

    def test_trials_from_many_sessions_carry_a_warning(self):
        caption = describe_baseline(event="reward_dms", unit="Trial", n=400, sessions=40, confidence=95)

        assert "Trials from 40 sessions are pooled as independent samples" in caption

    def test_a_paired_difference_says_so(self):
        caption = describe_difference(
            name_a="drug", name_b="saline", unit="subject", paired=True, n_a=10, n_b=10, sessions=100, confidence=95
        )

        assert "Paired: the same 10 subjects are on both sides" in caption

    def test_an_unpaired_difference_gives_both_counts(self):
        caption = describe_difference(
            name_a="drug", name_b="saline", unit="Session", paired=False, n_a=50, n_b=40, sessions=90, confidence=95
        )

        assert "Unpaired: no session is on both sides, so 50 and 40 sessions are resampled independently." in caption


class TestPsthComparisonsView:
    def test_cards_start_on_the_session_unit(self, view):
        assert view.baseline_card.unit_select.value == "Session"
        assert view.sets_card.unit_select.value == "Session"

    def test_the_events_card_starts_on_two_events_at_one_site(self, view):
        assert (view.events_card.event_a_select.value, view.events_card.event_b_select.value) == (
            "reward_dms",
            "cue_dms",
        )

    def test_sessions_split_by_treatment_are_unpaired_at_the_session_unit(self, view):
        card = view.sets_card

        assert card.column_select.value == "treatment"
        assert "Unpaired: no session is on both sides, so 3 and 3 sessions" in card.caption.object

    def test_sessions_split_by_treatment_are_paired_at_the_subject_unit(self, view):
        card = view.sets_card
        card.value_a_select.value = "drug"
        card.value_b_select.value = "saline"

        card.unit_select.value = "subject"

        assert "Paired: the same 3 subjects are on both sides" in card.caption.object
        # Every subject's drug response is 1 above its saline response.
        (result,) = [result for key, result in view._results.items() if key[0] == "difference" and key[-1] == "subject"]
        np.testing.assert_allclose(result["estimate"], [1.0, 1.0, 1.0])

    def test_too_few_units_show_a_message_and_no_plot(self, view):
        card = view.baseline_card

        card.unit_select.value = "treatment"

        assert "needs at least 3 units on each side; found 2" in card.caption.object
        assert not card.upper_pane.visible
