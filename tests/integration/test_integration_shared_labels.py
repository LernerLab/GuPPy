import shutil
from pathlib import Path

import pytest

from guppy.testing import default_output_root_folder
from guppy.testing.api import step1
from guppy_test_data import STUBBED_TESTING_DATA

SESSION_SUBDIRS = [
    "tdt/Photo_048_392-200728-121222",
    "tdt/Photo_63_207-181030-103332",
]
STORE_ID_TO_STORE_LABEL = {
    "Dv1A": "control_dms",
    "Dv2A": "signal_dms",
    "PrtN": "port_entries_dms",
}


@pytest.fixture(scope="module")
def labeled_sessions(tmp_path_factory):
    """Both TDT sessions labeled through the first session's "Save to All Selected Sessions" button."""
    base_dir = tmp_path_factory.mktemp("input_root_folder")
    selected_folders = []
    for subdir in SESSION_SUBDIRS:
        session_copy = base_dir / Path(subdir).name
        shutil.copytree(STUBBED_TESTING_DATA / subdir, session_copy)
        selected_folders.append(str(session_copy))

    step1(
        base_dir=str(base_dir),
        selected_folders=selected_folders,
        store_id_to_store_label=STORE_ID_TO_STORE_LABEL,
        save_to_all_sessions=True,
    )
    return str(base_dir), selected_folders


def test_save_to_all_sessions_labels_every_session(labeled_sessions):
    base_dir, selected_folders = labeled_sessions
    output_root_folder = Path(default_output_root_folder(base_dir=base_dir))

    for session in selected_folders:
        stores_list = output_root_folder / Path(session).name / "output_1" / "storesList.csv"
        assert stores_list.read_text().splitlines() == [
            "Dv1A,Dv2A,PrtN",
            "control_dms,signal_dms,port_entries_dms",
        ]
