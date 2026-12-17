import json
import shutil
from pathlib import Path
from unittest.mock import patch

import holoviews as hv
import numpy as np
import pandas as pd
import pytest

from guppy.analysis.standard_io import (
    read_covariate_correlations_from_hdf5,
    read_psth_significance_from_hdf5,
    read_tonic_from_hdf5,
)
from guppy.frontend.visualization_dashboard import VisualizationDashboard
from guppy.testing import default_output_root_folder
from guppy.testing.api import (
    group_analysis,
    locate_run_folder,
    set_session_table_column,
    step1,
    step2,
    step3,
    step4,
    step5,
    tonic_analysis,
)
from guppy.testing.covariate_session import RECORDING_SITE as COVARIATE_RECORDING_SITE
from guppy.testing.covariate_session import SESSION_NAME as COVARIATE_SESSION_NAME
from guppy.testing.covariate_session import run_covariate_session
from guppy.utils.completed_steps import read_completed_steps
from guppy.utils.utils import (
    output_label_under,
    parse_run_name,
    run_folder_for_run,
)
from guppy_test_data import STUBBED_TESTING_DATA

SESSION_SUBDIRS = [
    "tdt/Photo_048_392-200728-121222",
    "tdt/Photo_63_207-181030-103332",
]
# Each copied session's path below the input root folder, which names it as a unit of analysis.
SESSION_KEYS = [Path(subdirectory).name for subdirectory in SESSION_SUBDIRS]
STORE_ID_TO_STORE_LABEL = {
    "Dv1A": "control_dms",
    "Dv2A": "signal_dms",
    "PrtN": "port_entries_dms",
}
EXPECTED_RECORDING_SITE = "dms"
EXPECTED_TTL = "port_entries_dms"

# Two sessions that share the same fiber recording site (dms) but record different behavioral
# events, so each event's group average has a single contributing session (n=1).
DISJOINT_STORE_ID_TO_STORE_LABEL = {
    "tdt/Photo_048_392-200728-121222": {
        "Dv1A": "control_dms",
        "Dv2A": "signal_dms",
        "PrtN": "rewarded_nose_pokes",
    },
    "tdt/Photo_63_207-181030-103332": {
        "Dv1A": "control_dms",
        "Dv2A": "signal_dms",
        "PrtN": "unrewarded_nose_pokes",
    },
}


def _group_folder(*, base_dir, column, group_name):
    """Return where Group Analysis writes the group a session-table value makes."""
    return Path(default_output_root_folder(base_dir=base_dir)) / "groups" / column / f"{group_name}_group"


def _copy_sessions(temporary_base_directory):
    """Copy the two sample TDT sessions into ``temporary_base_directory`` with prior outputs removed.

    Returns
    -------
    tuple[str, list[str]]
        ``(base_dir, selected_folders)`` ready to drive the pipeline API.
    """
    source_sessions = [STUBBED_TESTING_DATA / subdir for subdir in SESSION_SUBDIRS]
    for source_session in source_sessions:
        assert source_session.is_dir(), f"Sample data not available at expected path: {source_session}"

    session_copies = []
    for source_session in source_sessions:
        session_name = source_session.name
        session_copy = temporary_base_directory / session_name
        shutil.copytree(source_session, session_copy)
        for output_directory in list(Path(session_copy).glob(f"{session_name}_output_*")):
            assert Path(output_directory).is_dir()
            shutil.rmtree(output_directory)
        parameters_path = session_copy / "GuPPyParamtersUsed.json"
        if parameters_path.exists():
            parameters_path.unlink()
        session_copies.append(session_copy)

    return str(temporary_base_directory), [str(session_copy) for session_copy in session_copies]


@pytest.fixture
def copied_sessions(tmp_path):
    temporary_base_directory = tmp_path / "input_root_folder"
    temporary_base_directory.mkdir()
    return _copy_sessions(temporary_base_directory)


@pytest.fixture(scope="module")
def processed_sessions(tmp_path_factory):
    """Both sessions labeled alike and run through Steps 1-4, shared by the tests that group them."""
    base_dir, selected_folders = _copy_sessions(tmp_path_factory.mktemp("input_root_folder"))
    common_kwargs = dict(base_dir=base_dir, selected_folders=selected_folders)
    selected_runs = {folder: ["1"] for folder in selected_folders}

    step1(**common_kwargs, store_id_to_store_label=STORE_ID_TO_STORE_LABEL)
    step2(**common_kwargs, selected_runs=selected_runs)
    step3(**common_kwargs, selected_runs=selected_runs)
    step4(**common_kwargs, selected_runs=selected_runs)
    return base_dir, selected_folders


@pytest.fixture(scope="module")
def saline_group(processed_sessions):
    """Both processed runs grouped as ``saline`` and averaged; returns the run folders it holds."""
    base_dir, selected_folders = processed_sessions
    member_run_folders = [locate_run_folder(session=folder) for folder in selected_folders]
    set_session_table_column(
        base_dir=base_dir, column="treatment", values={folder: "saline" for folder in selected_folders}
    )
    group_analysis(
        base_dir=base_dir,
        selected_folders=selected_folders,
        selected_runs={folder: ["1"] for folder in selected_folders},
        group_by=["treatment"],
    )
    return member_run_folders


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_group_analysis(processed_sessions, saline_group):
    """
    Integration test: run the full pipeline (Steps 2-5) on two TDT sessions and then
    perform group-level averaging, asserting that the average directory and expected
    output files are created with the correct structure.
    """
    base_dir, selected_folders = processed_sessions
    selected_runs = {folder: ["1"] for folder in selected_folders}

    group_directory = _group_folder(base_dir=base_dir, column="treatment", group_name="saline")
    assert group_directory.is_dir(), f"No group directory found at {group_directory}"

    group_psth_file_path = Path(group_directory) / (
        f"{EXPECTED_TTL}_{EXPECTED_RECORDING_SITE}_z_score_{EXPECTED_RECORDING_SITE}.h5"
    )
    assert Path(group_psth_file_path).exists(), f"Missing group PSTH HDF5: {group_psth_file_path}"

    group_psth_dataframe = pd.read_hdf(group_psth_file_path, key="df")
    assert "timestamps" in group_psth_dataframe.columns, f"'timestamps' column missing in {group_psth_file_path}"
    assert "mean" in group_psth_dataframe.columns, f"'mean' column missing in {group_psth_file_path}"

    hv.extension("bokeh")
    captured_dashboards: list[VisualizationDashboard] = []
    original_init = VisualizationDashboard.__init__

    def capturing_init(self, **kwargs):
        original_init(self, **kwargs)
        captured_dashboards.append(self)

    with patch.object(VisualizationDashboard, "__init__", capturing_init):
        step5(
            base_dir=base_dir,
            selected_folders=selected_folders,
            selected_runs=selected_runs,
        )

    assert len(captured_dashboards) >= 1, "step5 created no VisualizationDashboard instances"


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_group_analysis_different_event_names_per_session(copied_sessions):
    """Group-average and visualize two sessions that share the same fiber recording site but
    record different behavioral events (one 'rewarded', one 'unrewarded').

    Reproduces issue #368: the sessions have non-identical store_id sets, so this
    exercises the relaxed fiber recording-site validation (averaging is no longer blocked).
    Because each event is present in only one session, its group average has a single
    contributing session (n=1), which also exercises the single-trial heatmap that
    previously blanked the visualization dashboard with a Bokeh stack overflow.
    """
    base_dir, selected_folders = copied_sessions
    selected_runs = {folder: ["1"] for folder in selected_folders}

    # Step 1 is run per session so each gets a different behavioral-event store_id
    # while sharing the same control/signal (dms) fiber recording site.
    for session_folder, subdir in zip(selected_folders, SESSION_SUBDIRS, strict=True):
        step1(
            base_dir=base_dir,
            selected_folders=[session_folder],
            store_id_to_store_label=DISJOINT_STORE_ID_TO_STORE_LABEL[subdir],
        )

    common_kwargs = dict(base_dir=base_dir, selected_folders=selected_folders)
    step2(**common_kwargs, selected_runs=selected_runs)
    step3(**common_kwargs, selected_runs=selected_runs)
    step4(**common_kwargs, selected_runs=selected_runs)
    set_session_table_column(
        base_dir=base_dir, column="condition", values={folder: "cross_condition" for folder in selected_folders}
    )
    group_analysis(**common_kwargs, selected_runs=selected_runs, group_by=["condition"])

    # Both events must be averaged even though no session has both -- cross-condition
    # averaging that the pre-#368 validation rejected outright.
    average_directory = _group_folder(base_dir=base_dir, column="condition", group_name="cross_condition")
    expected_columns_by_event = {
        "rewarded_nose_pokes": "Photo_048_392-200728-121222",
        "unrewarded_nose_pokes": "Photo_63_207-181030-103332",
    }
    for event, contributing_session in expected_columns_by_event.items():
        average_path = average_directory / f"{event}_{EXPECTED_RECORDING_SITE}_z_score_{EXPECTED_RECORDING_SITE}.h5"
        assert average_path.exists(), f"Missing group PSTH for event {event!r}: {average_path}"
        average_dataframe = pd.read_hdf(average_path, key="df")
        # n=1: exactly the one session that recorded this event contributed.
        session_columns = [c for c in average_dataframe.columns if c not in ("timestamps", "mean", "err")]
        assert session_columns == [
            contributing_session
        ], f"Event {event!r} average should aggregate only {contributing_session!r}, got {session_columns}"

    # Average visualization must build, and every single-trial heatmap must render
    # through the datashaded path rather than the old bare single-row QuadMesh that
    # overflowed Bokeh's client-side renderer and blanked the dashboard.
    hv.extension("bokeh")
    page = step5(
        base_dir=base_dir,
        selected_folders=selected_folders,
        selected_runs=selected_runs,
        group_by=["condition"],
    )

    # The page offers each selected session run and the group; choosing the group builds its dashboard.
    page.choose_folder(path=str(average_directory))
    assert page.dashboard.basename == "groups/condition/cross_condition_group"
    plotter = page.dashboard.plotter
    heatmap_events = list(plotter.param.event_selector_heatmap.objects)
    assert len(heatmap_events) == 2, f"Expected both events in the average dashboard, got {heatmap_events}"
    for event in heatmap_events:
        plotter.event_selector_heatmap = event
        image = plotter.heatmap()
        assert image is not None
        assert not isinstance(
            image, hv.QuadMesh
        ), f"Single-trial heatmap for {event!r} used the broken raw-QuadMesh path"
        hv.render(image)  # must not raise (the JS stack overflow reproduced here as a build/render error)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_group_dashboard_opens_when_a_folder_name_holds_a_spaced_dash(tmp_path):
    """A group's trial columns name each member by its path, so a folder named with " - " lands in them."""
    temporary_base_directory = tmp_path / "input_root_folder"
    dashed_folder = temporary_base_directory / "my data - folder"
    dashed_folder.mkdir(parents=True)
    _, selected_folders = _copy_sessions(dashed_folder)
    base_dir = str(temporary_base_directory)
    common_kwargs = dict(base_dir=base_dir, selected_folders=selected_folders)
    selected_runs = {folder: ["1"] for folder in selected_folders}

    step1(**common_kwargs, store_id_to_store_label=STORE_ID_TO_STORE_LABEL)
    step2(**common_kwargs, selected_runs=selected_runs)
    step3(**common_kwargs, selected_runs=selected_runs)
    step4(**common_kwargs, selected_runs=selected_runs)
    set_session_table_column(
        base_dir=base_dir, column="treatment", values={folder: "saline" for folder in selected_folders}
    )
    group_analysis(**common_kwargs, selected_runs=selected_runs, group_by=["treatment"])

    hv.extension("bokeh")
    page = step5(**common_kwargs, selected_runs=selected_runs, group_by=["treatment"])
    page.choose_folder(path=str(_group_folder(base_dir=base_dir, column="treatment", group_name="saline")))

    plotter = page.dashboard.plotter
    assert list(plotter.psth_y) == ["1 - my data - folder/Photo_048_392-200728-121222"]
    plotter.psth_y = list(plotter.param.psth_y.objects.values())
    plotter.select_trials_checkbox = ["just trials"]
    overlay = plotter.plot_specific_trials()
    assert list(overlay.keys()) == [
        "my data - folder/Photo_048_392-200728-121222",
        "my data - folder/Photo_63_207-181030-103332",
    ]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_group_analysis_step_writes_a_named_group_directory(processed_sessions, saline_group):
    """The Group Analysis step averages the runs sharing a value into <output root>/groups/<column>/<value>_group.

    Asserts the group directory's name, manifest, provenance snapshot, stores list and averaged PSTH.
    """
    base_dir, _ = processed_sessions
    member_run_folders = saline_group

    group_folder = _group_folder(base_dir=base_dir, column="treatment", group_name="saline")
    assert group_folder.is_dir(), f"No 'saline_group' directory at {group_folder}"
    # The legacy, location-derived output directory is not written any more.
    assert not (Path(base_dir) / "average").exists()

    with (group_folder / "group_members.json").open() as manifest_file:
        assert json.load(manifest_file) == {
            "member_run_folders": member_run_folders,
            "unit_of_analysis": "Session",
            "member_units": dict(zip(member_run_folders, SESSION_KEYS, strict=True)),
        }

    assert (group_folder / "GuPPyParamtersUsed.json").exists()

    stores_list = np.genfromtxt(group_folder / "storesList.csv", dtype="str", delimiter=",").reshape(2, -1)
    assert EXPECTED_TTL in stores_list[1, :].tolist()

    group_psth_path = group_folder / f"{EXPECTED_TTL}_{EXPECTED_RECORDING_SITE}_z_score_{EXPECTED_RECORDING_SITE}.h5"
    group_psth = pd.read_hdf(group_psth_path, key="df")
    # One column per member session, named by its path below the input root folder, plus
    # mean/err/timestamps.
    assert list(group_psth.columns) == SESSION_KEYS + ["timestamps", "mean", "err"]


def test_group_analysis_step_records_itself_in_each_member_run(saline_group):
    for run_folder in saline_group:
        assert "group_analysis" in read_completed_steps(folder=run_folder)


def test_group_analysis_step_saves_its_parameters_in_each_member_run(processed_sessions, saline_group):
    base_dir, selected_folders = processed_sessions
    group_analysis(
        base_dir=base_dir,
        selected_folders=selected_folders,
        selected_runs={folder: ["1"] for folder in selected_folders},
        group_by=["treatment"],
    )

    for run_folder in saline_group:
        with (Path(run_folder) / "GuPPyParamtersUsed.json").open() as parameters_file:
            parameters = json.load(parameters_file)
        assert (parameters["group_by"], parameters["unit_of_analysis"]) == (["treatment"], "Session")


def test_group_analysis_refuses_members_computed_with_different_parameters(copied_sessions):
    base_dir, selected_folders = copied_sessions
    common_kwargs = dict(base_dir=base_dir, selected_folders=selected_folders)
    selected_runs = {folder: ["1"] for folder in selected_folders}
    step1(**common_kwargs, store_id_to_store_label=STORE_ID_TO_STORE_LABEL)
    step2(**common_kwargs, selected_runs=selected_runs)
    step3(**common_kwargs, selected_runs=selected_runs)
    for folder, bin_psth_trials in zip(selected_folders, [0, 2], strict=True):
        step4(
            base_dir=base_dir,
            selected_folders=[folder],
            selected_runs={folder: ["1"]},
            bin_psth_trials=bin_psth_trials,
        )
    set_session_table_column(
        base_dir=base_dir, column="treatment", values={folder: "saline" for folder in selected_folders}
    )

    with pytest.raises(ValueError, match="different values of 'bin_psth_trials'"):
        group_analysis(
            base_dir=base_dir, selected_folders=selected_folders, selected_runs=selected_runs, group_by=["treatment"]
        )


def test_group_analysis_averages_with_the_members_parameters(copied_sessions):
    """The card says no transients as events, but the members computed them, so the group averages them."""
    base_dir, selected_folders = copied_sessions
    common_kwargs = dict(base_dir=base_dir, selected_folders=selected_folders)
    selected_runs = {folder: ["1"] for folder in selected_folders}
    step1(**common_kwargs, store_id_to_store_label=STORE_ID_TO_STORE_LABEL)
    step2(**common_kwargs, selected_runs=selected_runs)
    step3(**common_kwargs, selected_runs=selected_runs)
    step4(**common_kwargs, selected_runs=selected_runs, use_transients_as_events=True)
    set_session_table_column(
        base_dir=base_dir, column="treatment", values={folder: "saline" for folder in selected_folders}
    )

    group_analysis(**common_kwargs, selected_runs=selected_runs, group_by=["treatment"])

    group_folder = _group_folder(base_dir=base_dir, column="treatment", group_name="saline")
    with (group_folder / "GuPPyParamtersUsed.json").open() as parameters_file:
        assert json.load(parameters_file)["useTransientsAsEvents"] is True
    group_psth = pd.read_hdf(
        group_folder / f"transients_z_score_{EXPECTED_RECORDING_SITE}_z_score_{EXPECTED_RECORDING_SITE}.h5", key="df"
    )
    assert list(group_psth.columns) == SESSION_KEYS + ["timestamps", "mean", "err"]


def test_group_parameters_file_records_only_what_the_averaging_used(processed_sessions, saline_group):
    base_dir, _ = processed_sessions
    group_folder = _group_folder(base_dir=base_dir, column="treatment", group_name="saline")

    with (group_folder / "GuPPyParamtersUsed.json").open() as parameters_file:
        recorded = json.load(parameters_file)

    assert list(recorded) == [
        "guppy_version",
        "filter_window",
        "nSecPrev",
        "nSecPost",
        "useTransientsAsEvents",
        "timeInterval",
        "bin_psth_trials",
        "use_time_or_trials",
        "computePsthSignificance",
        "psthComparisonsA",
        "psthComparisonsB",
        "psthSignificanceAlpha",
        "psthBootstrapResamples",
        "group_by",
        "unit_of_analysis",
        "selectForComputePsth",
        "selectForTransientsComputation",
        "computeBinnedMetrics",
        "binnedMetricsWidth",
    ]


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    ("subject_column", "subjects", "expected_columns"),
    [("subject_alike", ["m1", "m1"], ["m1"]), ("subject_apart", ["m1", "m2"], ["m1", "m2"])],
)
def test_group_analysis_averages_runs_into_subjects(
    processed_sessions, saline_group, subject_column, subjects, expected_columns
):
    """With a subject column as the unit of analysis, a group has one PSTH column per subject, not per run."""
    base_dir, selected_folders = processed_sessions
    member_run_folders = saline_group
    cohort_column = f"cohort_{subject_column}"
    set_session_table_column(
        base_dir=base_dir, column=cohort_column, values={folder: "all" for folder in selected_folders}
    )
    set_session_table_column(
        base_dir=base_dir, column=subject_column, values=dict(zip(selected_folders, subjects, strict=True))
    )

    group_analysis(
        base_dir=base_dir,
        selected_folders=selected_folders,
        selected_runs={folder: ["1"] for folder in selected_folders},
        group_by=[cohort_column],
        unit_of_analysis=subject_column,
    )

    group_folder = _group_folder(base_dir=base_dir, column=cohort_column, group_name="all")
    with (group_folder / "group_members.json").open() as manifest_file:
        assert json.load(manifest_file) == {
            "member_run_folders": member_run_folders,
            "unit_of_analysis": subject_column,
            "member_units": dict(zip(member_run_folders, subjects, strict=True)),
        }
    psth_name = f"{EXPECTED_TTL}_{EXPECTED_RECORDING_SITE}_z_score_{EXPECTED_RECORDING_SITE}.h5"
    nested_psth = pd.read_hdf(group_folder / psth_name, key="df")
    flat_psth = pd.read_hdf(
        _group_folder(base_dir=base_dir, column="treatment", group_name="saline") / psth_name, key="df"
    )
    run_columns = SESSION_KEYS

    assert list(nested_psth.columns) == expected_columns + ["timestamps", "mean", "err"]
    if len(expected_columns) == 1:
        np.testing.assert_allclose(nested_psth["m1"], flat_psth[run_columns].mean(axis=1), rtol=1e-6)
        # A single subject has no between-subject spread.
        np.testing.assert_array_equal(nested_psth["err"], np.zeros(len(nested_psth)))
    else:
        np.testing.assert_allclose(nested_psth[expected_columns].to_numpy(), flat_psth[run_columns].to_numpy())
        np.testing.assert_allclose(nested_psth["err"], flat_psth["err"], rtol=1e-6)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_group_analysis_step_rebuilds_the_group_when_a_member_is_dropped(processed_sessions):
    """Re-running a group with fewer members must not leave the dropped member behind."""
    base_dir, selected_folders = processed_sessions
    selected_runs = {folder: ["1"] for folder in selected_folders}
    # Its own column, so rebuilding its group leaves the shared saline group untouched.
    member_run_folders = [locate_run_folder(session=folder) for folder in selected_folders]
    set_session_table_column(
        base_dir=base_dir, column="batch", values={folder: "dropped" for folder in selected_folders}
    )
    group_analysis(
        base_dir=base_dir, selected_folders=selected_folders, selected_runs=selected_runs, group_by=["batch"]
    )
    group_folder = _group_folder(base_dir=base_dir, column="batch", group_name="dropped")
    psth_path = group_folder / f"{EXPECTED_TTL}_{EXPECTED_RECORDING_SITE}_z_score_{EXPECTED_RECORDING_SITE}.h5"
    assert len(pd.read_hdf(psth_path, key="df").columns) == 5  # 2 members + timestamps/mean/err

    # Deselecting a session drops its run from the group.
    group_analysis(
        base_dir=base_dir,
        selected_folders=selected_folders[:1],
        selected_runs={selected_folders[0]: ["1"]},
        group_by=["batch"],
    )

    with (group_folder / "group_members.json").open() as manifest_file:
        assert json.load(manifest_file) == {
            "member_run_folders": member_run_folders[:1],
            "unit_of_analysis": "Session",
            "member_units": {member_run_folders[0]: SESSION_KEYS[0]},
        }
    remaining = pd.read_hdf(psth_path, key="df")
    assert list(remaining.columns) == SESSION_KEYS[:1] + ["timestamps", "mean", "err"]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_group_analysis_makes_one_group_per_value(processed_sessions):
    """Sessions with different values in the group-by column land in different groups."""
    base_dir, selected_folders = processed_sessions
    member_run_folders = [locate_run_folder(session=folder) for folder in selected_folders]
    set_session_table_column(
        base_dir=base_dir, column="sex", values={selected_folders[0]: "F", selected_folders[1]: "M"}
    )

    group_analysis(
        base_dir=base_dir,
        selected_folders=selected_folders,
        selected_runs={folder: ["1"] for folder in selected_folders},
        group_by=["sex"],
    )

    for group_name, member_run_folder, session in zip(["F", "M"], member_run_folders, SESSION_KEYS, strict=True):
        group_folder = _group_folder(base_dir=base_dir, column="sex", group_name=group_name)
        with (group_folder / "group_members.json").open() as manifest_file:
            assert json.load(manifest_file) == {
                "member_run_folders": [member_run_folder],
                "unit_of_analysis": "Session",
                "member_units": {member_run_folder: session},
            }
        psth_path = group_folder / f"{EXPECTED_TTL}_{EXPECTED_RECORDING_SITE}_z_score_{EXPECTED_RECORDING_SITE}.h5"
        assert list(pd.read_hdf(psth_path, key="df").columns) == [
            session,
            "timestamps",
            "mean",
            "err",
        ]


def test_group_analysis_by_run_name_makes_one_group_per_run(copied_sessions):
    """Comparing by run name groups each session's run of the same name, with no session table."""
    base_dir, selected_folders = copied_sessions
    common_kwargs = dict(base_dir=base_dir, selected_folders=selected_folders)
    step1(**common_kwargs, store_id_to_store_label=STORE_ID_TO_STORE_LABEL, run_name="1")
    step1(**common_kwargs, store_id_to_store_label=STORE_ID_TO_STORE_LABEL, run_name="2")
    selected_runs = {folder: ["1", "2"] for folder in selected_folders}
    step2(**common_kwargs, selected_runs=selected_runs)
    step3(**common_kwargs, selected_runs=selected_runs)
    step4(**common_kwargs, selected_runs=selected_runs)

    group_analysis(**common_kwargs, selected_runs=selected_runs, group_by=["run name"])

    for run_name in ["1", "2"]:
        group_folder = _group_folder(base_dir=base_dir, column="run name", group_name=run_name)
        member_run_folders = [
            run_folder_for_run(
                folder,
                run_name,
                output_root_folder=default_output_root_folder(base_dir=base_dir),
                input_root_folder=base_dir,
            )
            for folder in selected_folders
        ]
        with (group_folder / "group_members.json").open() as manifest_file:
            assert json.load(manifest_file) == {
                "member_run_folders": member_run_folders,
                "unit_of_analysis": "Session",
                "member_units": dict(zip(member_run_folders, SESSION_KEYS, strict=True)),
            }

    # Both groups hold the same two sessions, so the comparison pairs each session's two runs.
    comparison_folder = _group_folder(base_dir=base_dir, column="run name", group_name="1").parent / "1_vs_2_comparison"
    name = f"{EXPECTED_TTL}_{EXPECTED_RECORDING_SITE}_z_score_{EXPECTED_RECORDING_SITE}"
    result = read_psth_significance_from_hdf5(filepath=comparison_folder, name=name)
    assert result["paired"].iloc[0] == 1
    assert (result["n"].iloc[0], result["n_b"].iloc[0]) == (2, 2)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_group_analysis_compares_the_groups_of_a_column(processed_sessions):
    """Two values of the group-by column are compared unpaired, and Step 5 shows their comparison."""
    base_dir, selected_folders = processed_sessions
    selected_runs = {folder: ["1"] for folder in selected_folders}
    set_session_table_column(
        base_dir=base_dir, column="condition", values={selected_folders[0]: "drug", selected_folders[1]: "saline"}
    )

    group_analysis(
        base_dir=base_dir, selected_folders=selected_folders, selected_runs=selected_runs, group_by=["condition"]
    )

    drug_group = _group_folder(base_dir=base_dir, column="condition", group_name="drug")
    saline_group = _group_folder(base_dir=base_dir, column="condition", group_name="saline")
    comparison_folder = drug_group.parent / "drug_vs_saline_comparison"
    name = f"{EXPECTED_TTL}_{EXPECTED_RECORDING_SITE}_z_score_{EXPECTED_RECORDING_SITE}"
    result = read_psth_significance_from_hdf5(filepath=comparison_folder, name=name)
    drug_mean = pd.read_hdf(drug_group / f"{name}.h5", key="df")["mean"].to_numpy()
    saline_mean = pd.read_hdf(saline_group / f"{name}.h5", key="df")["mean"].to_numpy()
    np.testing.assert_allclose(result["mean_a"], drug_mean, rtol=1e-6)
    np.testing.assert_allclose(result["mean_b"], saline_mean, rtol=1e-6)
    np.testing.assert_allclose(result["estimate"], drug_mean - saline_mean, rtol=1e-6, atol=1e-9)
    # Each session holds one value, so with the session as the unit of analysis the groups share no unit.
    assert result["paired"].iloc[0] == 0
    assert (result["n"].iloc[0], result["n_b"].iloc[0]) == (1, 1)

    page = step5(
        base_dir=base_dir, selected_folders=selected_folders, selected_runs=selected_runs, group_by=["condition"]
    )
    assert page.dashboard.tab_names[-1] == "PSTH Comparisons"


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_group_analysis_pairs_groups_that_share_a_subject(processed_sessions):
    """With the subject as the unit of analysis, two groups of one mouse's sessions share that mouse and are compared paired."""
    base_dir, selected_folders = processed_sessions
    selected_runs = {folder: ["1"] for folder in selected_folders}
    set_session_table_column(
        base_dir=base_dir, column="dose", values={selected_folders[0]: "high", selected_folders[1]: "low"}
    )
    set_session_table_column(base_dir=base_dir, column="mouse", values={folder: "m1" for folder in selected_folders})

    group_analysis(
        base_dir=base_dir,
        selected_folders=selected_folders,
        selected_runs=selected_runs,
        group_by=["dose"],
        unit_of_analysis="mouse",
    )

    comparison_folder = _group_folder(base_dir=base_dir, column="dose", group_name="high").parent / (
        "high_vs_low_comparison"
    )
    name = f"{EXPECTED_TTL}_{EXPECTED_RECORDING_SITE}_z_score_{EXPECTED_RECORDING_SITE}"
    result = read_psth_significance_from_hdf5(filepath=comparison_folder, name=name)
    assert result["paired"].iloc[0] == 1
    assert (result["n"].iloc[0], result["n_b"].iloc[0]) == (1, 1)


# The covariate sample session runs 600 s; one epoch in each half.
TONIC_EPOCHS = pd.DataFrame({"label": ["early", "late"], "start": [10.0, 310.0], "end": [290.0, 590.0]})


@pytest.fixture(scope="module")
def tonic_and_covariate_group(tmp_path_factory):
    """Two copies of the covariate sample session through Step 4 and Tonic Analysis, grouped.

    Returns
    -------
    tuple[Path, list[str], str]
        ``(group_folder, member_run_folders, base_dir)``.
    """
    source_directory = tmp_path_factory.mktemp("sources")
    second_source = source_directory / (COVARIATE_SESSION_NAME.removesuffix("_1") + "_2")
    shutil.copytree(
        STUBBED_TESTING_DATA / "csv" / COVARIATE_SESSION_NAME,
        second_source,
        ignore=shutil.ignore_patterns("*_output_*"),
    )
    base_directory = tmp_path_factory.mktemp("group_tonic_covariates")
    base_dir = str(base_directory)
    member_run_folders = [
        run_covariate_session(session_path=session_path, base_directory=base_directory)
        for session_path in [STUBBED_TESTING_DATA / "csv" / COVARIATE_SESSION_NAME, second_source]
    ]
    sessions = [str(base_directory / COVARIATE_SESSION_NAME), str(base_directory / second_source.name)]
    tonic_analysis(
        base_dir=base_dir,
        selected_folders=sessions,
        tonic_epochs={COVARIATE_RECORDING_SITE: TONIC_EPOCHS},
        selected_runs={
            session: [parse_run_name(run_folder)]
            for session, run_folder in zip(sessions, member_run_folders, strict=True)
        },
    )
    selected_runs = {
        session: [parse_run_name(run_folder)] for session, run_folder in zip(sessions, member_run_folders, strict=True)
    }
    set_session_table_column(
        base_dir=base_dir, column="condition", values={session: "injected" for session in sessions}
    )
    group_analysis(base_dir=base_dir, selected_folders=sessions, selected_runs=selected_runs, group_by=["condition"])
    group_folder = _group_folder(base_dir=base_dir, column="condition", group_name="injected")
    return group_folder, member_run_folders, base_dir


@pytest.mark.filterwarnings("ignore::UserWarning")
class TestGroupTonicAndCovariateTables:
    def test_tonic_member_table_stacks_each_member(self, tonic_and_covariate_group):
        group_folder, member_run_folders, base_dir = tonic_and_covariate_group
        output_base = default_output_root_folder(base_dir=base_dir)

        stacked = pd.read_hdf(group_folder / f"group_tonic_{COVARIATE_RECORDING_SITE}.h5", key="df")

        assert list(stacked.index.names) == ["member", "epoch"]
        for run_folder in member_run_folders:
            member = stacked.loc[output_label_under(path=run_folder, root=output_base)]
            pd.testing.assert_frame_equal(member, read_tonic_from_hdf5(run_folder, COVARIATE_RECORDING_SITE))
        assert (group_folder / f"group_tonic_{COVARIATE_RECORDING_SITE}.csv").exists()

    def test_tonic_summary_of_identical_members(self, tonic_and_covariate_group):
        group_folder, member_run_folders, _ = tonic_and_covariate_group

        summary = pd.read_hdf(group_folder / f"group_tonic_summary_{COVARIATE_RECORDING_SITE}.h5", key="df")

        # Both members are copies of one session, so the mean is that session's value with no spread.
        member = read_tonic_from_hdf5(member_run_folders[0], COVARIATE_RECORDING_SITE)
        assert list(summary.index) == ["early", "late"]
        np.testing.assert_allclose(summary["mean_zscore_mean"], member["mean_zscore"])
        np.testing.assert_allclose(summary["mean_zscore_sem"], [0.0, 0.0], atol=1e-12)
        np.testing.assert_array_equal(summary["mean_dff_n"], [2, 2])

    def test_covariate_summary_of_identical_members(self, tonic_and_covariate_group):
        group_folder, member_run_folders, _ = tonic_and_covariate_group

        stacked = pd.read_hdf(group_folder / f"group_covariate_correlations_{COVARIATE_RECORDING_SITE}.h5", key="df")
        summary = pd.read_hdf(
            group_folder / f"group_covariate_correlations_summary_{COVARIATE_RECORDING_SITE}.h5", key="df"
        )

        assert list(stacked.index.names) == ["member", "metric", "covariate"]
        assert list(stacked.columns) == ["pearson_r", "spearman_rho", "n_bins"]
        # The driving covariate's r for this session, as asserted in test_covariate_correlations.py.
        assert summary.loc[("mean_zscore", "akinesia"), "pearson_r_mean"] == pytest.approx(0.8436, abs=0.02)
        assert summary.loc[("mean_zscore", "akinesia"), "pearson_r_sem"] == pytest.approx(0.0, abs=1e-12)
        assert summary.loc[("mean_zscore", "akinesia"), "pearson_r_n"] == 2
        assert len(summary) == len(
            read_covariate_correlations_from_hdf5(
                filepath=member_run_folders[0], recording_site=COVARIATE_RECORDING_SITE
            )
        )
