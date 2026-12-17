"""Unit tests for the Step 6 metadata orchestration (page builder + Save/Build callbacks).

``build_metadata_template`` wires the Build-preview and Save buttons to closures over a
``MetadataSelector``. The selector is driven in-process: values are set in Python and the
buttons are fired synchronously (``button.clicks += 1``), so the callbacks are exercised
without a browser.
"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import panel as pn
import pytest

from guppy.orchestration import metadata as metadata_module
from guppy.orchestration.metadata import (
    MetadataSession,
    build_metadata_template,
    metadata_errors,
    metadata_sessions,
    metadata_yaml_path,
    orchestrate_metadata_page,
    session_table_values,
)
from guppy.utils import page_links
from guppy.utils.completed_steps import read_completed_steps
from guppy.utils.nwb_metadata import (
    Channel,
    build_metadata_dict,
    dump_yaml,
    load_yaml,
)
from guppy.utils.session_table import write_session_table

CHANNELS = [Channel("dms", "control", "Dv1A"), Channel("dms", "signal", "Dv2A")]

COMPLETE_DEVICES = {
    "optical_fiber_model": [{"name": "fmodel", "numerical_aperture": 0.48, "manufacturer": "Doric"}],
    "optical_fiber": [{"name": "fiber", "model": "fmodel"}],
    "excitation_source_model": [
        {"name": "smodel", "source_type": "LED", "excitation_mode": "one-photon", "manufacturer": "Thorlabs"}
    ],
    "excitation_source": [{"name": "source", "model": "smodel"}],
    "photodetector_model": [{"name": "pmodel", "detector_type": "photodiode", "manufacturer": "Newport"}],
    "photodetector": [{"name": "detector", "model": "pmodel"}],
    "indicator": [{"name": "gcamp", "label": "GCaMP6f"}],
}
COMPLETE_ROWS = [
    {
        "excitation_wavelength_in_nm": 405.0,
        "emission_wavelength_in_nm": 525.0,
        "indicator": "gcamp",
        "optical_fiber": "fiber",
        "excitation_source": "source",
        "photodetector": "detector",
    },
    {
        "excitation_wavelength_in_nm": 465.0,
        "emission_wavelength_in_nm": 525.0,
        "indicator": "gcamp",
        "optical_fiber": "fiber",
        "excitation_source": "source",
        "photodetector": "detector",
    },
]
COMPLETE_SCALARS = {"session_description": "RI30", "subject_id": "63", "sex": "M", "species": "Mus musculus"}


def _complete_metadata(**keywords) -> dict:
    return build_metadata_dict(
        devices=COMPLETE_DEVICES, channel_rows=COMPLETE_ROWS, scalars=COMPLETE_SCALARS, channels=CHANNELS, **keywords
    )


@pytest.fixture
def make_session(tmp_path):
    """Create a session folder under ``tmp_path`` with a run folder holding its ``storesList.csv``.

    The input and output roots are both ``tmp_path``, so the run folder sits inside the session.
    """

    def make(
        name: str, *, raw_file: str = "session.tsq", store_labels: tuple[str, ...] = ("control_dms", "signal_dms")
    ):
        session = tmp_path / name
        output_dir = session / "output_run1"
        output_dir.mkdir(parents=True)
        (session / raw_file).write_bytes(b"\x00")
        np.savetxt(
            output_dir / "storesList.csv",
            np.array([[f"Store{index}" for index in range(len(store_labels))], list(store_labels)]),
            delimiter=",",
            fmt="%s",
        )
        return session

    return make


def _input_parameters(tmp_path, *sessions) -> dict:
    return {
        "selected_runs": {str(session): ["run1"] for session in sessions},
        "combine_data": False,
        "input_root_folder": str(tmp_path),
        "output_root_folder": str(tmp_path),
    }


@pytest.fixture
def captured(panel_extension, monkeypatch):
    """Capture the MetadataSelector built inside build_metadata_template so tests can drive it."""
    instances = []
    real_selector = metadata_module.MetadataSelector

    def capture(*args, **kwargs):
        selector = real_selector(*args, **kwargs)
        instances.append(selector)
        return selector

    monkeypatch.setattr(metadata_module, "MetadataSelector", capture)
    return instances


@pytest.fixture
def notifications(monkeypatch):
    """Capture Panel notifications, which are None outside a served session."""
    captured = []

    class RecordingNotifications:
        def __getattr__(self, level):
            def record(message, **kwargs):
                captured.append((level, message, kwargs))

            return record

    monkeypatch.setattr(type(pn.state), "notifications", property(lambda self: RecordingNotifications()))
    return captured


class TestBuildMetadataTemplate:
    @pytest.fixture
    def session(self, tmp_path) -> MetadataSession:
        (tmp_path / "Photo" / "output_run1").mkdir(parents=True)
        return MetadataSession(
            session_path=str(tmp_path / "Photo"),
            key="Photo",
            run_folder=str(tmp_path / "Photo" / "output_run1"),
            label="Photo (run1)",
            channels=CHANNELS,
            require_session_start_time=False,
        )

    @pytest.fixture
    def selector(self, captured, session, tmp_path):
        build_metadata_template(sessions=[session], input_root_folder=str(tmp_path), output_root_folder=str(tmp_path))
        return captured[0]

    def test_save_value_error_sets_alert_and_does_not_write(self, selector, session):
        selector.session_start_time.value = "not a time"

        selector.save.clicks += 1

        assert "Invalid isoformat string: 'not a time'" in selector.alert.object
        assert not (Path(session.run_folder) / "nwb_metadata.yaml").exists()

    def test_save_writes_the_metadata_to_the_run_folder(self, selector, session, tmp_path):
        selector.set_from_metadata(_complete_metadata())

        selector.save.clicks += 1

        path = Path(session.run_folder) / "nwb_metadata.yaml"
        assert load_yaml(path) == _complete_metadata()
        assert selector.path.value == str(path)
        assert "No alerts" in selector.alert.object
        assert list(read_completed_steps(folder=session.run_folder)) == ["input_metadata"]

    def test_save_shows_a_success_notification(self, selector, notifications):
        selector.set_from_metadata(_complete_metadata())

        selector.save.clicks += 1

        assert notifications == [("success", "Metadata saved.", {"duration": 4000})]

    def test_save_validation_errors_do_not_write(self, selector, session):
        selector.save.clicks += 1

        assert "Missing required metadata for NWB export" in selector.alert.object
        assert not (Path(session.run_folder) / "nwb_metadata.yaml").exists()

    def test_the_form_opens_on_the_saved_metadata(self, captured, session, tmp_path):
        dump_yaml(metadata=_complete_metadata(), path=Path(session.run_folder) / "nwb_metadata.yaml")

        build_metadata_template(sessions=[session], input_root_folder=str(tmp_path), output_root_folder=str(tmp_path))

        assert captured[0].subject_id.value == "63"
        assert captured[0].session_description.value == "RI30"


class TestRequiredSessionStartTime:
    @pytest.fixture
    def session(self, tmp_path) -> MetadataSession:
        (tmp_path / "Photo" / "output_run1").mkdir(parents=True)
        return MetadataSession(
            session_path=str(tmp_path / "Photo"),
            key="Photo",
            run_folder=str(tmp_path / "Photo" / "output_run1"),
            label="Photo (run1)",
            channels=CHANNELS,
            require_session_start_time=True,
        )

    @pytest.fixture
    def selector(self, captured, session, tmp_path):
        build_metadata_template(sessions=[session], input_root_folder=str(tmp_path), output_root_folder=str(tmp_path))
        return captured[0]

    def test_save_reports_a_missing_session_start_time(self, selector, tmp_path):
        # A format that records no start time makes the form its only source, so Save must refuse
        # metadata that would otherwise be complete.
        selector.set_from_metadata(_complete_metadata())

        selector.save.clicks += 1

        assert "NWBFile.session_start_time is required" in selector.alert.object
        assert not (tmp_path / "Photo" / "output_run1" / "nwb_metadata.yaml").exists()

    def test_save_writes_when_the_session_start_time_is_supplied(self, selector, tmp_path):
        selector.set_from_metadata(_complete_metadata())
        selector.session_start_time.value = "2018-10-30T10:33:32-05:00"

        selector.save.clicks += 1

        saved = load_yaml(tmp_path / "Photo" / "output_run1" / "nwb_metadata.yaml")
        assert saved["NWBFile"]["session_start_time"] == datetime(
            2018, 10, 30, 10, 33, 32, tzinfo=timezone(timedelta(hours=-5))
        )
        assert "No alerts" in selector.alert.object


class TestValuesFromTheSessionTable:
    """Two sessions of different subjects, sharing one form, with the subject read from the table."""

    @pytest.fixture
    def sessions(self, tmp_path) -> list[MetadataSession]:
        for subject in ("mouse1", "mouse2"):
            (tmp_path / subject / "day1" / "output_run1").mkdir(parents=True)
        return [
            MetadataSession(
                session_path=str(tmp_path / subject / "day1"),
                key=f"{subject}/day1",
                run_folder=str(tmp_path / subject / "day1" / "output_run1"),
                label=f"{subject}/day1 (run1)",
                channels=CHANNELS,
                require_session_start_time=False,
            )
            for subject in ("mouse1", "mouse2")
        ]

    @pytest.fixture
    def session_table(self, tmp_path):
        write_session_table(
            output_root_folder=str(tmp_path),
            table=pd.DataFrame({"session": ["mouse1/day1", "mouse2/day1"], "animal": ["m1", "m2"], "sex": ["F", ""]}),
        )

    def test_the_form_offers_the_session_table_columns(self, captured, sessions, session_table, tmp_path):
        build_metadata_template(sessions=sessions, input_root_folder=str(tmp_path), output_root_folder=str(tmp_path))

        selector = captured[0]
        assert selector.session_table_columns == ["animal", "sex"]
        assert selector.session_rows == {
            "mouse1/day1": {"animal": "m1", "sex": "F"},
            "mouse2/day1": {"animal": "m2", "sex": ""},
        }
        assert list(selector.session_picker.options.values()) == ["__all_sessions__", "mouse1/day1", "mouse2/day1"]

    def test_a_sessions_own_value_replaces_the_shared_one(self, sessions, session_table, tmp_path):
        metadata = _complete_metadata(session_table_columns={"Subject": {"sex": "sex"}})
        del metadata["Subject"]["sex"]
        metadata["SessionOverrides"] = {"mouse2/day1": {"Subject": {"sex": "M"}}}

        errors = metadata_errors(
            metadata=metadata, sessions=sessions, input_root_folder=str(tmp_path), output_root_folder=str(tmp_path)
        )

        assert errors == []

    def test_an_empty_cell_leaves_the_field_unset(self, sessions, session_table, tmp_path):
        metadata = _complete_metadata(session_table_columns={"Subject": {"subject_id": "animal", "sex": "sex"}})

        errors = metadata_errors(
            metadata=metadata, sessions=sessions, input_root_folder=str(tmp_path), output_root_folder=str(tmp_path)
        )

        assert errors == ["Subject.sex is required. (mouse2/day1 (run1))"]

    def test_a_problem_only_some_sessions_have_names_them(self, sessions, session_table, tmp_path):
        metadata = _complete_metadata(session_table_columns={"Subject": {"subject_id": "animal", "sex": "sex"}})
        del metadata["Subject"]["sex"]

        errors = metadata_errors(
            metadata=metadata, sessions=sessions, input_root_folder=str(tmp_path), output_root_folder=str(tmp_path)
        )

        assert errors == ["Subject.sex is required. (mouse2/day1 (run1))"]

    def test_a_problem_every_session_has_is_listed_once(self, sessions, session_table, tmp_path):
        metadata = _complete_metadata(session_table_columns={"Subject": {"subject_id": "animal"}})
        del metadata["Subject"]["species"]

        errors = metadata_errors(
            metadata=metadata, sessions=sessions, input_root_folder=str(tmp_path), output_root_folder=str(tmp_path)
        )

        assert errors == ["Subject.species is required."]

    def test_save_reports_a_column_the_table_lacks(self, captured, sessions, session_table, tmp_path):
        build_metadata_template(sessions=sessions, input_root_folder=str(tmp_path), output_root_folder=str(tmp_path))
        selector = captured[0]
        selector.set_from_metadata(_complete_metadata(session_table_columns={"Subject": {"strain": "strain"}}))

        selector.save.clicks += 1

        assert "reads the session-table columns ['strain']" in selector.alert.object
        assert not (Path(sessions[0].run_folder) / "nwb_metadata.yaml").exists()

    def test_save_writes_the_column_mapping(self, captured, sessions, session_table, tmp_path):
        build_metadata_template(sessions=sessions, input_root_folder=str(tmp_path), output_root_folder=str(tmp_path))
        selector = captured[0]
        selector.set_from_metadata(_complete_metadata())
        selector.link_menus["subject_id"].clicked = "animal"

        selector.save.clicks += 1

        assert json.loads((tmp_path / "guppy_metadata_columns.json").read_text()) == {
            "Subject": {"subject_id": "animal"}
        }
        first, second = (load_yaml(Path(session.run_folder) / "nwb_metadata.yaml") for session in sessions)
        assert (first["Subject"]["subject_id"], second["Subject"]["subject_id"]) == ("m1", "m2")
        assert "SessionTableColumns" not in first

    def test_the_form_opens_on_the_saved_files_and_links(self, captured, sessions, session_table, tmp_path):
        for session, subject in zip(sessions, ("m1", "m2"), strict=False):
            metadata = _complete_metadata()
            metadata["Subject"]["subject_id"] = subject
            dump_yaml(metadata=metadata, path=Path(session.run_folder) / "nwb_metadata.yaml")
        (tmp_path / "guppy_metadata_columns.json").write_text('{"Subject": {"subject_id": "animal"}}')

        build_metadata_template(sessions=sessions, input_root_folder=str(tmp_path), output_root_folder=str(tmp_path))

        selector = captured[0]
        assert selector.get_session_table_columns() == {"Subject": {"subject_id": "animal"}}
        assert selector.column_displays["subject_id"].value == "m1, m2"
        assert selector.species.value == "Mus musculus"

    def test_the_form_opens_with_a_value_only_one_session_holds_as_its_own(
        self, captured, sessions, session_table, tmp_path
    ):
        for session, strain in zip(sessions, ("", "C57BL/6J"), strict=False):
            metadata = _complete_metadata()
            if strain:
                metadata["Subject"]["strain"] = strain
            dump_yaml(metadata=metadata, path=Path(session.run_folder) / "nwb_metadata.yaml")

        build_metadata_template(sessions=sessions, input_root_folder=str(tmp_path), output_root_folder=str(tmp_path))

        selector = captured[0]
        assert selector.strain.value == ""
        selector.session_picker.value = "mouse2/day1"
        assert selector.strain.value == "C57BL/6J"

    def test_save_names_how_many_run_folders_it_wrote(self, captured, sessions, session_table, tmp_path, notifications):
        build_metadata_template(sessions=sessions, input_root_folder=str(tmp_path), output_root_folder=str(tmp_path))
        selector = captured[0]
        selector.set_from_metadata(_complete_metadata())

        selector.save.clicks += 1

        assert notifications == [("success", "Metadata saved to 2 run folders.", {"duration": 4000})]

    def test_save_writes_the_values_entered_for_one_session(self, captured, sessions, session_table, tmp_path):
        build_metadata_template(sessions=sessions, input_root_folder=str(tmp_path), output_root_folder=str(tmp_path))
        selector = captured[0]
        selector.set_from_metadata(_complete_metadata())
        selector.session_picker.value = "mouse2/day1"
        selector.strain.value = "C57BL/6J"

        selector.save.clicks += 1

        first, second = (load_yaml(Path(session.run_folder) / "nwb_metadata.yaml") for session in sessions)
        assert "strain" not in first["Subject"]
        assert second["Subject"]["strain"] == "C57BL/6J"
        assert "SessionOverrides" not in second


class TestSessionTableValues:
    @pytest.fixture
    def session_table(self, tmp_path):
        write_session_table(
            output_root_folder=str(tmp_path),
            table=pd.DataFrame({"session": ["mouse1/day1"], "animal": ["m1"], "notes": ["fine"]}),
        )

    def test_returns_the_mapped_columns_of_each_session(self, session_table, tmp_path):
        values = session_table_values(
            metadata={"SessionTableColumns": {"Subject": {"subject_id": "animal"}}},
            session_paths=[str(tmp_path / "mouse1" / "day1")],
            input_root_folder=str(tmp_path),
            output_root_folder=str(tmp_path),
        )

        assert values == {str(tmp_path / "mouse1" / "day1"): {"animal": "m1"}}

    def test_reads_no_table_when_nothing_is_mapped(self, tmp_path):
        # The project has no session table at all, which is fine while no field reads one.
        values = session_table_values(
            metadata={},
            session_paths=[str(tmp_path / "mouse1" / "day1")],
            input_root_folder=str(tmp_path),
            output_root_folder=str(tmp_path),
        )

        assert values == {str(tmp_path / "mouse1" / "day1"): {}}

    def test_a_session_missing_from_the_table_is_reported(self, session_table, tmp_path):
        with pytest.raises(ValueError, match="The session 'mouse2/day1' is not in the session table"):
            session_table_values(
                metadata={"SessionTableColumns": {"Subject": {"subject_id": "animal"}}},
                session_paths=[str(tmp_path / "mouse2" / "day1")],
                input_root_folder=str(tmp_path),
                output_root_folder=str(tmp_path),
            )


class TestMetadataSessions:
    def test_tdt_session_does_not_require_a_start_time(self, make_session, tmp_path):
        session = make_session("Photo", raw_file="Photo.tsq")

        (metadata_session,) = metadata_sessions(inputParameters=_input_parameters(tmp_path, session))

        assert metadata_session.require_session_start_time is False

    def test_csv_session_requires_a_start_time(self, make_session, tmp_path):
        session = make_session("Photo", raw_file="signal_dms.csv")
        (session / "signal_dms.csv").write_text("timestamps,data,sampling_rate\n0.0,1.0,100.0\n")

        (metadata_session,) = metadata_sessions(inputParameters=_input_parameters(tmp_path, session))

        assert metadata_session.require_session_start_time is True

    def test_sessions_are_labelled_by_their_path_below_the_input_root(self, make_session, tmp_path):
        # Nested layouts reuse session folder names, so the folder name alone would not tell them apart.
        first = make_session("mouse1/day1", raw_file="day1.tsq")
        second = make_session("mouse2/day1", raw_file="day1.tsq")

        sessions = metadata_sessions(inputParameters=_input_parameters(tmp_path, first, second))

        assert [session.label for session in sessions] == ["mouse1/day1 (run1)", "mouse2/day1 (run1)"]
        assert sessions[0].channels == [Channel("dms", "control", "Store0"), Channel("dms", "signal", "Store1")]

    def test_unresolvable_format_is_reported_rather_than_guessed(self, tmp_path):
        # No acquisition files at all. Surfaced here, where the user can act on it, rather than
        # opening a form for a session the export will refuse.
        session = tmp_path / "Photo"
        session.mkdir()

        with pytest.raises(ValueError, match="No acquisition data was found"):
            metadata_sessions(inputParameters=_input_parameters(tmp_path, session))

    def test_nwb_session_is_left_out_and_the_raw_one_is_not(self, make_session, tmp_path):
        raw_session = make_session("Photo_raw", raw_file="Photo_raw.tsq")
        nwb_session = tmp_path / "Photo_nwb"
        (nwb_session / "output_run1").mkdir(parents=True)
        (nwb_session / "session.nwb").write_bytes(b"\x00")

        sessions = metadata_sessions(inputParameters=_input_parameters(tmp_path, raw_session, nwb_session))

        assert [session.label for session in sessions] == ["Photo_raw (run1)"]

    def test_a_dandi_batch_has_no_session_needing_metadata(self, tmp_path):
        # A DANDI session's folder holds only GuPPy's outputs, so there is nothing to detect in it.
        session = tmp_path / "Photo_dandi"
        (session / "output_run1").mkdir(parents=True)
        input_parameters = {
            "mode": "dandi",
            "dandi_uri_map": {str(session): "dandi://000971/sub-112/sub-112_ses-1.nwb"},
            "selected_runs": {str(session): ["run1"]},
            "combine_data": False,
        }

        assert metadata_sessions(inputParameters=input_parameters) == []

    def test_combined_run_is_refused(self, tmp_path):
        # Step 6 edits metadata per session output directory, which combining collapses, so the
        # form has nothing coherent to edit. Refused the same way Step 7 refuses it.
        input_parameters = {**_input_parameters(tmp_path, tmp_path / "Photo"), "combine_data": True}

        with pytest.raises(ValueError, match="does not support combine_data=True"):
            metadata_sessions(inputParameters=input_parameters)


class TestOrchestrateMetadataPage:
    def test_one_page_covers_every_session(self, panel_extension, make_session, tmp_path):
        first = make_session("mouse1/day1", raw_file="day1.tsq")
        second = make_session("mouse2/day1", raw_file="day1.tsq", store_labels=("control_dls", "signal_dls"))

        with page_links.collect() as pages:
            orchestrate_metadata_page(_input_parameters(tmp_path, first, second))

        assert [page.name for page in pages] == ["2 sessions"]
        assert isinstance(pages[0].content, pn.Column)

    def test_a_single_session_page_is_named_after_it(self, panel_extension, make_session, tmp_path):
        session = make_session("Photo", raw_file="Photo.tsq")

        with page_links.collect() as pages:
            orchestrate_metadata_page(_input_parameters(tmp_path, session))

        assert [page.name for page in pages] == ["Photo (run1)"]

    def test_the_form_has_every_channel_of_every_session(self, captured, make_session, tmp_path):
        first = make_session("mouse1/day1", raw_file="day1.tsq")
        second = make_session("mouse2/day1", raw_file="day1.tsq", store_labels=("control_dls", "signal_dls"))

        with page_links.collect():
            orchestrate_metadata_page(_input_parameters(tmp_path, first, second))

        assert [channel.table_row_key for channel in captured[0].channels] == [
            "dms_control",
            "dms_signal",
            "dls_control",
            "dls_signal",
        ]

    def test_an_all_nwb_batch_offers_no_page(self, panel_extension, tmp_path):
        session = tmp_path / "Photo_nwb"
        (session / "output_run1").mkdir(parents=True)
        (session / "session.nwb").write_bytes(b"\x00")

        with page_links.collect() as pages:
            orchestrate_metadata_page(_input_parameters(tmp_path, session))

        assert pages == []


def test_metadata_yaml_path_is_in_the_run_folder(tmp_path):
    assert metadata_yaml_path(run_folder=str(tmp_path)) == str(Path(tmp_path) / "nwb_metadata.yaml")
