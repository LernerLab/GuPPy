import re

import numpy as np
import pytest

from guppy.frontend.psth_comparisons_view import (
    ComparisonRun,
    ComparisonSettings,
    PsthComparisonsView,
    comparison_facts,
    split_columns,
    unit_options,
)

SUBJECT_BASELINES = {"s1": 1.0, "s2": 2.0, "s3": 4.0}


def facts(html: str) -> dict[str, str]:
    """Read the labeled values out of a facts row."""
    return dict(re.findall(r"<div style='[^']*'>([^<]+)</div><div style='[^']*'>([^<]+)</div>", html))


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


class TestComparisonFacts:
    def test_lists_each_fact_under_its_label(self):
        html = comparison_facts(
            comparison="drug − saline", unit="subject", n="10 in both", design="Paired", sessions=100
        )

        assert facts(html) == {
            "Comparison": "drug − saline",
            "Unit of Analysis": "subject",
            "n": "10 in both",
            "Design": "Paired",
        }
        assert "pooled" not in html

    def test_a_single_side_has_no_design(self):
        html = comparison_facts(comparison="reward_dms vs zero", unit="Session", n="40", design=None, sessions=40)

        assert facts(html) == {"Comparison": "reward_dms vs zero", "Unit of Analysis": "session", "n": "40"}

    def test_trials_from_many_sessions_carry_a_warning(self):
        html = comparison_facts(comparison="reward_dms vs zero", unit="Trial", n="400", design=None, sessions=40)

        assert "Trials from 40 sessions are pooled as independent samples" in html

    def test_trials_from_one_session_carry_no_warning(self):
        html = comparison_facts(comparison="reward_dms vs zero", unit="Trial", n="10", design=None, sessions=1)

        assert "pooled" not in html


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
        assert facts(card.caption.object) == {
            "Comparison": "drug − saline",
            "Unit of Analysis": "session",
            "n": "3 and 3",
            "Design": "Unpaired",
        }

    def test_sessions_split_by_treatment_are_paired_at_the_subject_unit(self, view):
        card = view.sets_card
        card.value_a_select.value = "drug"
        card.value_b_select.value = "saline"

        card.unit_select.value = "subject"

        assert facts(card.caption.object)["n"] == "3 in both"
        assert facts(card.caption.object)["Design"] == "Paired"
        # Every subject's drug response is 1 above its saline response.
        (result,) = [result for key, result in view._results.items() if key[0] == "difference" and key[-1] == "subject"]
        np.testing.assert_allclose(result["estimate"], [1.0, 1.0, 1.0])

    def test_too_few_units_show_a_message_and_no_plot(self, view):
        card = view.baseline_card

        card.unit_select.value = "treatment"

        assert "needs at least 3 units on each side; found 2" in card.caption.object
        assert not card.upper_pane.visible
