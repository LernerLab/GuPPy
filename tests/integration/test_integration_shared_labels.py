import shutil
from pathlib import Path

import pytest

from guppy.testing import default_output_root_folder
from guppy.testing.api import step1
from guppy_test_data import STUBBED_TESTING_DATA

# Both sessions were recorded with the same TDT stores, so one Label Stores page labels them.
SESSION_SUBDIRS = [
    "tdt/Photo_048_392-200728-121222",
    "tdt/Photo_63_207-181030-103332",
]
STORE_ID_TO_STORE_LABEL = {
    "Dv1A": "control_dms",
    "Dv2A": "signal_dms",
    "PrtN": "port_entries_dms",
}


@pytest.fixture
def selected_sessions(tmp_path):
    """Copies of both TDT sessions under one input root folder."""
    selected_folders = []
    for subdir in SESSION_SUBDIRS:
        session_copy = tmp_path / Path(subdir).name
        shutil.copytree(STUBBED_TESTING_DATA / subdir, session_copy)
        selected_folders.append(str(session_copy))
    return str(tmp_path), selected_folders


def test_one_page_labels_every_session_sharing_its_stores(selected_sessions):
    base_dir, selected_folders = selected_sessions

    step1(base_dir=base_dir, selected_folders=selected_folders, store_id_to_store_label=STORE_ID_TO_STORE_LABEL)

    output_root_folder = Path(default_output_root_folder(base_dir=base_dir))
    for session in selected_folders:
        stores_list = output_root_folder / Path(session).name / "output_1" / "storesList.csv"
        assert stores_list.read_text().splitlines() == [
            "Dv1A,Dv2A,PrtN",
            "control_dms,signal_dms,port_entries_dms",
        ]


def test_overwrite_replaces_the_run_where_present_and_creates_it_where_missing(selected_sessions):
    base_dir, selected_folders = selected_sessions
    first_session, second_session = selected_folders
    step1(base_dir=base_dir, selected_folders=[first_session], store_id_to_store_label=STORE_ID_TO_STORE_LABEL)

    step1(
        base_dir=base_dir,
        selected_folders=selected_folders,
        store_id_to_store_label={"Dv1A": "control_dms", "Dv2A": "signal_dms"},
        run_name="1",
        run_name_policy="overwrite",
    )

    output_root_folder = Path(default_output_root_folder(base_dir=base_dir))
    for session in selected_folders:
        stores_list = output_root_folder / Path(session).name / "output_1" / "storesList.csv"
        assert stores_list.read_text().splitlines() == ["Dv1A,Dv2A", "control_dms,signal_dms"]
