"""Unit tests for the channel-centric, schema-driven NWB-metadata core."""

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from guppy.utils import nwb_metadata as m

EXAMPLE_METADATA = Path(__file__).resolve().parents[2] / "data" / "fiber_photometry_metadata_example.yaml"


@pytest.fixture
def channels() -> list[m.Channel]:
    # Canonical order: control then signal within a recording site.
    return [m.Channel("dms", "control", "Dv1A"), m.Channel("dms", "signal", "Dv2A")]


class TestDeriveChannels:
    def _write_stores_list(self, tmp_path, store_ids, store_labels):
        np.savetxt(
            tmp_path / "storesList.csv",
            np.array([store_ids, store_labels]),
            delimiter=",",
            fmt="%s",
        )

    def test_parses_storeslist_into_ordered_channels(self, tmp_path):
        self._write_stores_list(tmp_path, ["Dv1A", "Dv2A", "PrtN"], ["control_dms", "signal_dms", "port_entries_dms"])
        channels = m.derive_channels(output_dir=str(tmp_path))
        assert [(c.recording_site, c.role, c.store_name) for c in channels] == [
            ("dms", "control", "Dv1A"),
            ("dms", "signal", "Dv2A"),
        ]
        assert [c.table_row_key for c in channels] == ["dms_control", "dms_signal"]

    def test_recording_sites_follow_storeslist_column_order_not_alphabetical(self, tmp_path):
        # 'dms' appears before 'dls' in the file, so it must come first even though it sorts second.
        # The converter walks recording sites in this same column order and zips each series'
        # fiber_photometry_table_region against it.
        self._write_stores_list(
            tmp_path,
            ["Dv1A", "Dv2A", "Dv3B", "Dv4B"],
            ["control_dms", "signal_dms", "control_dls", "signal_dls"],
        )
        channels = m.derive_channels(output_dir=str(tmp_path))
        assert [c.table_row_key for c in channels] == ["dms_control", "dms_signal", "dls_control", "dls_signal"]


class TestFieldSpecs:
    def test_model_and_instance_are_separate_categories(self):
        model = {s.name: s for s in m.field_specs("optical_fiber_model")}
        instance = {s.name: s for s in m.field_specs("optical_fiber")}
        # The model holds the manufacturer specs (numerical_aperture required).
        assert model["numerical_aperture"].required is True
        assert model["core_diameter_in_um"].required is False
        assert "numerical_aperture" not in instance  # not duplicated onto the instance
        # The instance links to a model and carries the (mandatory) fiber insertion group.
        assert instance["model"].link_target == "optical_fiber_model"
        assert instance["depth_in_mm"].target == "insertion"
        # Deprecated instance dupes are dropped.
        assert "model_name" not in instance and "manufacturer" not in instance

    def test_enumerated_fields_have_options(self):
        source = {s.name: s for s in m.field_specs("excitation_source_model")}
        assert source["source_type"].options == ("LED", "Gas Laser", "Solid-State Laser")
        detector = {s.name: s for s in m.field_specs("photodetector_model")}
        assert "PMT" in detector["detector_type"].options

    def test_dependency_order_and_links(self):
        keys = list(m.CATEGORIES)
        # model before its instance; virus before injection before indicator.
        assert keys.index("optical_fiber_model") < keys.index("optical_fiber")
        assert keys.index("virus") < keys.index("virus_injection") < keys.index("indicator")
        assert {s.name: s for s in m.field_specs("indicator")}[
            "viral_vector_injection"
        ].link_target == "virus_injection"


class TestBuildMetadata:
    def test_instances_reuse_one_model_and_always_emit_insertion(self, channels):
        devices = {
            "optical_fiber_model": [{"name": "fmodel", "numerical_aperture": 0.48, "manufacturer": "Doric"}],
            "optical_fiber": [
                {"name": "dms_fiber", "model": "fmodel", "serial_number": "OF1", "depth_in_mm": 2.8},
                {"name": "dls_fiber", "model": "fmodel"},  # reuses the same model; no coordinates
            ],
        }
        metadata = m.build_metadata_dict(devices=devices, channel_rows=[{}, {}], scalars={}, channels=channels)
        # Models and instances land in the shared, cross-modality registries, each tagged with the
        # concrete ndx class to build, and instances link their model by metadata_key.
        assert metadata["DeviceModels"] == {
            "fmodel": {
                "type": "OpticalFiberModel",
                "name": "fmodel",
                "numerical_aperture": 0.48,
                "manufacturer": "Doric",
            }
        }
        # Both instances link the one model; both carry the mandatory fiber_insertion group (2nd is empty).
        assert metadata["Devices"] == {
            "dms_fiber": {
                "type": "OpticalFiber",
                "name": "dms_fiber",
                "serial_number": "OF1",
                "device_model_metadata_key": "fmodel",
                "fiber_insertion": {"depth_in_mm": 2.8},
            },
            "dls_fiber": {
                "type": "OpticalFiber",
                "name": "dls_fiber",
                "device_model_metadata_key": "fmodel",
                "fiber_insertion": {},
            },
        }

    def test_empty_channels_and_no_devices_yields_empty_metadata(self):
        # No channels -> no table/series; no devices/scalars -> no Devices/NWBFile/Subject keys.
        assert m.build_metadata_dict(devices={}, channel_rows=[], scalars={}, channels=[]) == {}

    def test_generates_table_rows_and_per_role_series_from_channels(self, channels):
        channel_rows = [
            {"excitation_wavelength_in_nm": 405.0, "emission_wavelength_in_nm": 525.0, "optical_fiber": "dms_fiber"},
            {"excitation_wavelength_in_nm": 465.0, "emission_wavelength_in_nm": 525.0, "optical_fiber": "dms_fiber"},
        ]
        fiber_photometry = m.build_metadata_dict(devices={}, channel_rows=channel_rows, scalars={}, channels=channels)[
            "FiberPhotometry"
        ]
        assert fiber_photometry["FiberPhotometryTable"]["rows"] == {
            "dms_control": {
                "location": "dms",
                "excitation_wavelength_in_nm": 405.0,
                "emission_wavelength_in_nm": 525.0,
                "optical_fiber_metadata_key": "dms_fiber",
            },
            "dms_signal": {
                "location": "dms",
                "excitation_wavelength_in_nm": 465.0,
                "emission_wavelength_in_nm": 525.0,
                "optical_fiber_metadata_key": "dms_fiber",
            },
        }
        # One series per role, each naming one row per recording site, in recording-site order.
        assert fiber_photometry["control"]["fiber_photometry_table_region"] == ["dms_control"]
        assert fiber_photometry["signal"]["fiber_photometry_table_region"] == ["dms_signal"]

    def test_two_site_series_regions_run_in_recording_site_order(self):
        channels = [
            m.Channel("dms", "control", "Dv1A"),
            m.Channel("dms", "signal", "Dv2A"),
            m.Channel("dls", "control", "Dv3B"),
            m.Channel("dls", "signal", "Dv4B"),
        ]
        fiber_photometry = m.build_metadata_dict(devices={}, channel_rows=[{}] * 4, scalars={}, channels=channels)[
            "FiberPhotometry"
        ]
        assert fiber_photometry["signal"]["fiber_photometry_table_region"] == ["dms_signal", "dls_signal"]
        assert fiber_photometry["control"]["fiber_photometry_table_region"] == ["dms_control", "dls_control"]

    def test_nwbfile_and_subject_assembly_drops_empty(self, channels):
        scalars = {
            "session_description": "RI30",
            "identifier": "id1",
            "lab": "",
            "experimenter": ["Doe, Jane"],
            "subject_id": "63",
            "sex": "M",
            "age": "P90D",
            "date_of_birth": "",
            "species": "Mus musculus",
        }
        metadata = m.build_metadata_dict(devices={}, channel_rows=[{}, {}], scalars=scalars, channels=channels)
        assert metadata["NWBFile"] == {
            "session_description": "RI30",
            "identifier": "id1",
            "experimenter": ["Doe, Jane"],
        }
        assert metadata["Subject"] == {"subject_id": "63", "sex": "M", "age": "P90D", "species": "Mus musculus"}


class TestUnionChannels:
    def test_keeps_the_first_session_order_and_appends_new_channels(self):
        first = [m.Channel("dms", "control", "Dv1A"), m.Channel("dms", "signal", "Dv2A")]
        second = [
            m.Channel("dms", "control", "Dv3B"),
            m.Channel("dms", "signal", "Dv4B"),
            m.Channel("dls", "control", "Dv5C"),
            m.Channel("dls", "signal", "Dv6C"),
        ]

        assert m.union_channels(channel_lists=[first, second]) == [
            m.Channel("dms", "control", "Dv1A"),
            m.Channel("dms", "signal", "Dv2A"),
            m.Channel("dls", "control", "Dv5C"),
            m.Channel("dls", "signal", "Dv6C"),
        ]


class TestSessionMetadata:
    @pytest.fixture
    def shared_metadata(self) -> dict:
        # Two recording sites shared across the project; the session under test has only dms.
        channels = [
            m.Channel("dms", "control", "Dv1A"),
            m.Channel("dms", "signal", "Dv2A"),
            m.Channel("dls", "control", "Dv3A"),
            m.Channel("dls", "signal", "Dv4A"),
        ]
        rows = [
            {"excitation_wavelength_in_nm": 405.0},
            {"excitation_wavelength_in_nm": 465.0},
            {"excitation_wavelength_in_nm": 406.0},
            {"excitation_wavelength_in_nm": 466.0},
        ]
        return m.build_metadata_dict(
            devices={},
            channel_rows=rows,
            scalars={"session_description": "Shared", "subject_id": "shared", "species": "Mus musculus"},
            channels=channels,
            session_table_columns={
                "Subject": {"subject_id": "animal", "sex": "sex"},
                "NWBFile": {"session_start_time": "start"},
            },
        )

    def test_filled_cells_override_and_empty_cells_leave_the_field_unset(self, shared_metadata, channels):
        resolved = m.session_metadata(
            metadata=shared_metadata,
            session="m1/day1",
            channels=channels,
            session_values={"animal": "m1", "sex": "", "start": "2018-10-30T10:33:32-05:00"},
        )

        assert resolved["Subject"] == {"subject_id": "m1", "species": "Mus musculus"}
        assert resolved["NWBFile"] == {
            "session_description": "Shared",
            "session_start_time": "2018-10-30T10:33:32-05:00",
        }
        assert m.SESSION_TABLE_COLUMNS_KEY not in resolved

    def test_the_fiber_photometry_table_keeps_only_the_sessions_channels(self, shared_metadata, channels):
        resolved = m.session_metadata(
            metadata=shared_metadata,
            session="m1/day1",
            channels=channels,
            session_values={"animal": "", "sex": "", "start": ""},
        )

        fiber_photometry = resolved["FiberPhotometry"]
        assert fiber_photometry["FiberPhotometryTable"]["rows"] == {
            "dms_control": {"location": "dms", "excitation_wavelength_in_nm": 405.0},
            "dms_signal": {"location": "dms", "excitation_wavelength_in_nm": 465.0},
        }
        assert fiber_photometry["signal"]["fiber_photometry_table_region"] == ["dms_signal"]
        assert fiber_photometry["control"]["fiber_photometry_table_region"] == ["dms_control"]

    def test_the_shared_metadata_is_left_unchanged(self, shared_metadata, channels):
        before = m.dumps_yaml(shared_metadata)

        m.session_metadata(
            metadata=shared_metadata,
            session="m1/day1",
            channels=channels,
            session_values={"animal": "m1", "sex": "F", "start": ""},
        )

        assert m.dumps_yaml(shared_metadata) == before

    def test_a_sessions_own_values_replace_its_cells_and_the_shared_values(self, shared_metadata, channels):
        shared_metadata[m.SESSION_OVERRIDES_KEY] = {
            "m1/day1": {"Subject": {"subject_id": "own", "species": ""}, "NWBFile": {"lab": "Visiting Lab"}},
            "m2/day1": {"Subject": {"subject_id": "other"}},
        }

        resolved = m.session_metadata(
            metadata=shared_metadata,
            session="m1/day1",
            channels=channels,
            session_values={"animal": "m1", "sex": "F", "start": ""},
        )

        assert resolved["Subject"] == {"subject_id": "own", "sex": "F"}
        assert resolved["NWBFile"] == {"session_description": "Shared", "lab": "Visiting Lab"}
        assert m.SESSION_OVERRIDES_KEY not in resolved

    def test_a_sessions_own_devices_and_channels_replace_the_shared_ones(self, shared_metadata, channels):
        own_table = {"name": "own_table", "description": "Own.", "rows": {"dms_signal": {"location": "dms"}}}
        shared_metadata[m.SESSION_OVERRIDES_KEY] = {
            "m1/day1": {"Devices": {"fiber": {"name": "fiber"}}, "FiberPhotometry": {"FiberPhotometryTable": own_table}}
        }

        resolved = m.session_metadata(
            metadata=shared_metadata,
            session="m1/day1",
            channels=channels,
            session_values={"animal": "", "sex": "", "start": ""},
        )

        assert resolved["Devices"] == {"fiber": {"name": "fiber"}}
        assert resolved["FiberPhotometry"]["FiberPhotometryTable"]["rows"] == {"dms_signal": {"location": "dms"}}

    def test_build_stores_the_column_mapping(self, shared_metadata):
        assert shared_metadata[m.SESSION_TABLE_COLUMNS_KEY] == {
            "Subject": {"subject_id": "animal", "sex": "sex"},
            "NWBFile": {"session_start_time": "start"},
        }


class TestSessionOverridesFrom:
    def test_only_the_changed_fields_are_kept(self):
        base = {"NWBFile": {"session_description": "Shared", "lab": "Lerner Lab"}, "Subject": {"sex": "F"}}
        edited = {"NWBFile": {"session_description": "Shared", "lab": "Visiting Lab"}, "Subject": {"sex": "F"}}

        assert m.session_overrides_from(edited=edited, base=base) == {"NWBFile": {"lab": "Visiting Lab"}}

    def test_a_cleared_field_is_kept_as_empty(self):
        base = {"Subject": {"sex": "F", "strain": "C57BL/6J"}}
        edited = {"Subject": {"sex": "F"}}

        assert m.session_overrides_from(edited=edited, base=base) == {"Subject": {"strain": ""}}

    def test_a_start_time_matches_the_text_it_was_read_from(self):
        base = {"NWBFile": {"session_start_time": "2018-10-30T10:33:32-05:00"}}
        edited = {"NWBFile": {"session_start_time": datetime.fromisoformat("2018-10-30T10:33:32-05:00")}}

        assert m.session_overrides_from(edited=edited, base=base) == {}

    def test_changed_devices_keep_every_device_and_channel_section(self):
        base = {"Devices": {"fiber": {"name": "fiber"}}, "FiberPhotometry": {"rows": 1}}
        edited = {"Devices": {"fiber": {"name": "fiber", "description": "new"}}, "FiberPhotometry": {"rows": 1}}

        assert m.session_overrides_from(edited=edited, base=base) == {
            "Devices": {"fiber": {"name": "fiber", "description": "new"}},
            "FiberPhotometry": {"rows": 1},
        }


TWO_SITE_CHANNELS = [m.Channel("dms", "signal", "Dv1A"), m.Channel("dls", "signal", "Dv2A")]


def _session_file(*, subject_id: str, strain: str | None = None, sites: tuple[str, ...] = ("dms", "dls")) -> dict:
    subject = {"subject_id": subject_id, "species": "Mus musculus"}
    if strain is not None:
        subject["strain"] = strain
    channels = [channel for channel in TWO_SITE_CHANNELS if channel.recording_site in sites]
    return {
        "NWBFile": {"lab": "Lerner Lab"},
        "Subject": subject,
        "Devices": {"fiber": {"name": "fiber"}},
        "FiberPhotometry": {
            "FiberPhotometryTable": {
                "name": "FiberPhotometryTable",
                "description": "channels",
                "rows": {channel.table_row_key: {"location": channel.recording_site} for channel in channels},
            },
            **m._role_series(channels=channels),
        },
    }


class TestCombineSessionFiles:
    def test_values_every_session_holds_are_shared(self):
        files = {"a": _session_file(subject_id="m1"), "b": _session_file(subject_id="m1")}

        combined = m.combine_session_files(files=files, column_mapping={}, channels=TWO_SITE_CHANNELS)

        assert combined == _session_file(subject_id="m1")

    def test_a_value_most_sessions_hold_is_shared_and_the_others_keep_their_own(self):
        files = {
            "a": _session_file(subject_id="m1"),
            "b": _session_file(subject_id="m1", strain="C57BL/6J"),
            "c": _session_file(subject_id="m1"),
        }

        combined = m.combine_session_files(files=files, column_mapping={}, channels=TWO_SITE_CHANNELS)

        assert "strain" not in combined["Subject"]
        assert combined[m.SESSION_OVERRIDES_KEY] == {"b": {"Subject": {"strain": "C57BL/6J"}}}

    def test_a_shared_value_one_session_lacks_is_cleared_for_it(self):
        files = {
            "a": _session_file(subject_id="m1", strain="C57BL/6J"),
            "b": _session_file(subject_id="m1"),
            "c": _session_file(subject_id="m1", strain="C57BL/6J"),
        }

        combined = m.combine_session_files(files=files, column_mapping={}, channels=TWO_SITE_CHANNELS)

        assert combined["Subject"]["strain"] == "C57BL/6J"
        assert combined[m.SESSION_OVERRIDES_KEY] == {"b": {"Subject": {"strain": ""}}}

    def test_linked_fields_are_left_to_the_session_table(self):
        files = {"a": _session_file(subject_id="m1"), "b": _session_file(subject_id="m2")}

        combined = m.combine_session_files(
            files=files, column_mapping={"Subject": {"subject_id": "animal"}}, channels=TWO_SITE_CHANNELS
        )

        assert "subject_id" not in combined["Subject"]
        assert m.SESSION_OVERRIDES_KEY not in combined
        assert combined[m.SESSION_TABLE_COLUMNS_KEY] == {"Subject": {"subject_id": "animal"}}

    def test_a_session_recording_fewer_sites_shares_the_devices(self):
        files = {"a": _session_file(subject_id="m1", sites=("dms",)), "b": _session_file(subject_id="m1")}

        combined = m.combine_session_files(files=files, column_mapping={}, channels=TWO_SITE_CHANNELS)

        assert combined["FiberPhotometry"]["FiberPhotometryTable"]["rows"] == {
            "dms_signal": {"location": "dms"},
            "dls_signal": {"location": "dls"},
        }
        assert m.SESSION_OVERRIDES_KEY not in combined

    def test_a_session_with_other_devices_keeps_its_own(self):
        other = _session_file(subject_id="m1")
        other["Devices"] = {"fiber": {"name": "fiber", "description": "borrowed"}}
        files = {"a": _session_file(subject_id="m1"), "b": other, "c": _session_file(subject_id="m1")}

        combined = m.combine_session_files(files=files, column_mapping={}, channels=TWO_SITE_CHANNELS)

        assert combined["Devices"] == {"fiber": {"name": "fiber"}}
        assert combined[m.SESSION_OVERRIDES_KEY]["b"]["Devices"] == {
            "fiber": {"name": "fiber", "description": "borrowed"}
        }

    def test_round_trips_through_session_file(self):
        files = {
            "a": _session_file(subject_id="m1", sites=("dms",)),
            "b": _session_file(subject_id="m2", strain="C57BL/6J"),
        }
        mapping = {"Subject": {"subject_id": "animal"}}
        rows = {"a": {"animal": "m1"}, "b": {"animal": "m2"}}
        channels = {"a": TWO_SITE_CHANNELS[:1], "b": TWO_SITE_CHANNELS}

        combined = m.combine_session_files(files=files, column_mapping=mapping, channels=TWO_SITE_CHANNELS)

        for session, file in files.items():
            assert (
                m.session_file(
                    metadata=combined, session=session, channels=channels[session], session_values=rows[session]
                )
                == file
            )


class TestStaleColumnValues:
    def test_a_saved_value_matching_its_cell_is_current(self):
        assert (
            m.stale_column_values(
                file_metadata={"Subject": {"subject_id": "m1"}},
                column_mapping={"Subject": {"subject_id": "animal"}},
                session_values={"animal": "m1"},
            )
            == []
        )

    def test_a_cell_changed_since_saving_is_stale(self):
        assert m.stale_column_values(
            file_metadata={"Subject": {"subject_id": "m1"}},
            column_mapping={"Subject": {"subject_id": "animal"}},
            session_values={"animal": "m9"},
        ) == ["Subject.subject_id"]

    def test_a_start_time_saved_as_a_timestamp_matches_its_text(self):
        assert (
            m.stale_column_values(
                file_metadata={"NWBFile": {"session_start_time": datetime(2018, 10, 30, 15, 33, 32, tzinfo=UTC)}},
                column_mapping={"NWBFile": {"session_start_time": "start"}},
                session_values={"start": "2018-10-30T10:33:32-05:00"},
            )
            == []
        )


class TestSessionStartTime:
    def test_build_normalizes_the_form_string_to_a_datetime(self, channels):
        # NWBFile rejects a string, so the value must not survive as one through the YAML.
        metadata = m.build_metadata_dict(
            devices={},
            channel_rows=[{}, {}],
            scalars={"session_start_time": "2018-10-30T10:33:32-05:00"},
            channels=channels,
        )
        assert metadata["NWBFile"]["session_start_time"] == datetime(
            2018, 10, 30, 10, 33, 32, tzinfo=timezone(timedelta(hours=-5))
        )

    def test_build_drops_a_blank_session_start_time(self, channels):
        metadata = m.build_metadata_dict(
            devices={}, channel_rows=[{}, {}], scalars={"session_description": "RI30"}, channels=channels
        )
        assert "session_start_time" not in metadata["NWBFile"]

    def test_build_rejects_an_unparseable_session_start_time(self, channels):
        with pytest.raises(ValueError):
            m.build_metadata_dict(
                devices={}, channel_rows=[{}, {}], scalars={"session_start_time": "last tuesday"}, channels=channels
            )

    def test_parse_returns_it_as_the_iso_string_the_form_edits(self, channels):
        metadata = m.build_metadata_dict(
            devices={},
            channel_rows=[{}, {}],
            scalars={"session_start_time": "2018-10-30T10:33:32-05:00"},
            channels=channels,
        )
        _devices, _rows, scalars = m.parse_metadata_dict(metadata=metadata, channels=channels)
        assert scalars["session_start_time"] == "2018-10-30T10:33:32-05:00"

    def test_survives_a_yaml_round_trip_as_a_datetime(self, channels, tmp_path):
        metadata = m.build_metadata_dict(
            devices={},
            channel_rows=[{}, {}],
            scalars={"session_start_time": "2018-10-30T10:33:32-05:00"},
            channels=channels,
        )
        path = tmp_path / "nwb_metadata.yaml"
        m.dump_yaml(metadata=metadata, path=path)
        assert m.load_yaml(path)["NWBFile"]["session_start_time"] == metadata["NWBFile"]["session_start_time"]


class TestParseMetadata:
    def test_splits_example_into_model_and_instance_categories(self, channels):
        example = m.load_yaml(EXAMPLE_METADATA)
        devices, channel_rows, scalars = m.parse_metadata_dict(metadata=example, channels=channels)
        # Model and instance land in separate categories; the instance links the model + flattens insertion.
        assert devices["optical_fiber_model"][0]["name"] == "optical_fiber_model"
        assert devices["optical_fiber_model"][0]["numerical_aperture"] == 0.48
        fiber = devices["optical_fiber"][0]
        assert fiber["name"] == "optical_fiber"
        assert fiber["model"] == "optical_fiber_model"
        assert fiber["depth_in_mm"] == 2.8
        assert [d["name"] for d in devices["indicator"]] == ["dms_green_fluorophore", "dls_green_fluorophore"]

    def test_round_trip_build_parse_build(self, channels):
        devices = {
            "optical_fiber_model": [{"name": "fmodel", "numerical_aperture": 0.48, "manufacturer": "Doric"}],
            "optical_fiber": [{"name": "f", "model": "fmodel", "depth_in_mm": 2.8}],
        }
        rows = [{"excitation_wavelength_in_nm": 405.0}, {"excitation_wavelength_in_nm": 465.0}]
        built = m.build_metadata_dict(devices=devices, channel_rows=rows, scalars={}, channels=channels)
        devices2, rows2, _ = m.parse_metadata_dict(metadata=built, channels=channels)
        rebuilt = m.build_metadata_dict(devices=devices2, channel_rows=rows2, scalars={}, channels=channels)
        assert rebuilt == built


class TestValidateMetadata:
    def _complete_metadata(self, channels) -> dict:
        devices = {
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
        rows = [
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
        scalars = {"session_description": "RI30", "subject_id": "63", "sex": "M", "species": "Mus musculus"}
        return m.build_metadata_dict(devices=devices, channel_rows=rows, scalars=scalars, channels=channels)

    def test_complete_metadata_has_no_errors(self, channels):
        assert m.validate_metadata_dict(metadata=self._complete_metadata(channels), channels=channels) == []

    def test_unlinked_optical_fiber_model_is_reported(self, channels):
        metadata = self._complete_metadata(channels)
        # Drop the instance's link to its model -> required-link violation.
        metadata["Devices"]["fiber"].pop("device_model_metadata_key")
        errors = m.validate_metadata_dict(metadata=metadata, channels=channels)
        assert any("optical fiber 'fiber'" in error and "model is required" in error for error in errors)

    def test_dangling_link_and_missing_scalar_and_wavelength(self, channels):
        metadata = self._complete_metadata(channels)
        metadata["Subject"].pop("species")
        rows = metadata["FiberPhotometry"]["FiberPhotometryTable"]["rows"]
        rows["dms_control"].pop("excitation_wavelength_in_nm")
        rows["dms_signal"]["optical_fiber_metadata_key"] = "ghost"
        errors = m.validate_metadata_dict(metadata=metadata, channels=channels)
        assert any("Subject.species is required" in error for error in errors)
        assert any("excitation_wavelength_in_nm is required" in error for error in errors)
        assert any("'ghost' is not a defined optical fiber" in error for error in errors)

    def test_missing_nwbfile_session_description_is_reported(self, channels):
        metadata = self._complete_metadata(channels)
        metadata["NWBFile"].pop("session_description")
        errors = m.validate_metadata_dict(metadata=metadata, channels=channels)
        assert any("NWBFile.session_description is required" in error for error in errors)

    def test_missing_required_device_field_is_reported(self, channels):
        metadata = self._complete_metadata(channels)
        # numerical_aperture is a required (non-link) field on the optical fiber model.
        metadata["DeviceModels"]["fmodel"].pop("numerical_aperture")
        errors = m.validate_metadata_dict(metadata=metadata, channels=channels)
        assert any("numerical_aperture is required" in error for error in errors)

    def test_dangling_device_link_is_reported(self, channels):
        metadata = self._complete_metadata(channels)
        metadata["Devices"]["fiber"]["device_model_metadata_key"] = "ghost"
        errors = m.validate_metadata_dict(metadata=metadata, channels=channels)
        assert any("'ghost' is not a defined optical fiber model" in error for error in errors)

    def test_missing_session_start_time_is_reported_only_when_required(self, channels):
        metadata = self._complete_metadata(channels)
        assert m.validate_metadata_dict(metadata=metadata, channels=channels) == []

        errors = m.validate_metadata_dict(metadata=metadata, channels=channels, require_session_start_time=True)
        assert errors == [
            "NWBFile.session_start_time is required: this session's acquisition format does not record one."
        ]

    def test_supplied_session_start_time_satisfies_the_requirement(self, channels):
        metadata = self._complete_metadata(channels)
        metadata["NWBFile"]["session_start_time"] = datetime(2018, 10, 30, 10, 33, 32, tzinfo=UTC)
        assert m.validate_metadata_dict(metadata=metadata, channels=channels, require_session_start_time=True) == []

    def test_unparseable_session_start_time_is_reported(self, channels):
        # A hand-edited YAML can hold anything; the form's own field is normalized on build.
        metadata = self._complete_metadata(channels)
        metadata["NWBFile"]["session_start_time"] = "last tuesday"
        errors = m.validate_metadata_dict(metadata=metadata, channels=channels)
        assert errors == ["NWBFile.session_start_time 'last tuesday' is not a valid ISO 8601 timestamp."]

    def test_missing_required_channel_link_is_reported(self, channels):
        metadata = self._complete_metadata(channels)
        metadata["FiberPhotometry"]["FiberPhotometryTable"]["rows"]["dms_control"].pop("indicator_metadata_key")
        errors = m.validate_metadata_dict(metadata=metadata, channels=channels)
        assert any("indicator link is required" in error for error in errors)


class TestIsEmpty:
    def test_none_and_nan_are_empty(self):
        assert m._is_empty(None) is True
        assert m._is_empty(np.nan) is True

    def test_blank_string_and_empty_collections_are_empty(self):
        assert m._is_empty("   ") is True
        assert m._is_empty([]) is True
        assert m._is_empty({}) is True

    def test_meaningful_values_are_not_empty(self):
        assert m._is_empty("x") is False
        assert m._is_empty(0.0) is False
        assert m._is_empty([1]) is False

    def test_drop_empty_filters_empty_values(self):
        assert m._drop_empty({"a": "x", "b": "", "c": None, "d": []}) == {"a": "x"}


class TestTypeIntrospection:
    def test_unknown_type_names_the_installed_extensions(self):
        with pytest.raises(ValueError, match="is not defined by any of the installed extensions"):
            m._type_spec("ThisTypeDoesNotExist")


class TestYamlIO:
    def test_dump_then_load_round_trip(self, tmp_path):
        metadata = {"NWBFile": {"lab": "Lerner"}, "Devices": {"f": {"type": "OpticalFiber", "name": "f"}}}
        path = tmp_path / "meta.yaml"
        m.dump_yaml(metadata=metadata, path=path)
        assert m.load_yaml(path) == metadata

    def test_loads_blank_text_returns_empty_dict(self):
        assert m.loads_yaml("") == {}
