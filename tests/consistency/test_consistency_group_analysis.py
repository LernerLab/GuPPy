import shutil
from pathlib import Path

import pytest

from guppy.testing import compare_output_folders
from guppy.testing.api import (
    default_output_root_folder,
    group_analysis,
    set_session_table_column,
    step1,
    step2,
    step3,
    step4,
)
from guppy_test_data import TESTING_DATA, event_ts_offset_for

SESSION_SUBDIRS = [
    "SampleData_with_artifacts/Photo_048_392-200728-121222",
    "SampleData_Clean/Photo_63_207-181030-103332",
]

STANDARD_OUTPUT_SUBDIR = "StandardOutputs_group_analysis/average"

STORE_ID_TO_STORE_LABEL = {
    "Dv1A": "control_region",
    "Dv2A": "signal_region",
    "LNRW": "rewarded_nose_pokes",
    "LNnR": "unrewarded_nose_pokes",
}


@pytest.mark.full_data
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_consistency_group_analysis(tmp_path):
    """
    Consistency test: run the full pipeline (Steps 2-5) on two TDT sessions and then
    perform group-level averaging, asserting that the averaged output is numerically
    identical (within tolerance) to the reference output.

    Source sessions are taken from SampleData_Clean and SampleData_with_artifacts
    (both available on Google Drive for CI), rather than from SampleData_combined
    which is not distributed.
    """
    src_sessions = [TESTING_DATA / s for s in SESSION_SUBDIRS]
    for src in src_sessions:
        assert src.is_dir(), f"Sample data not found: {src}"

    standard_output_dir = TESTING_DATA / STANDARD_OUTPUT_SUBDIR
    assert standard_output_dir.is_dir(), f"Standard output not found: {standard_output_dir}"

    tmp_base = tmp_path / "input_root_folder"
    tmp_base.mkdir(parents=True, exist_ok=True)

    session_copies = []
    for src in src_sessions:
        dest_name = src.name
        session_copy = tmp_base / dest_name
        shutil.copytree(src, session_copy)
        for d in list(Path(session_copy).glob(f"{dest_name}_output_*")):
            shutil.rmtree(d)
        params_fp = session_copy / "GuPPyParamtersUsed.json"
        if params_fp.exists():
            params_fp.unlink()
        session_copies.append(session_copy)

    selected_folders = [str(s) for s in session_copies]

    common_kwargs = dict(
        base_dir=str(tmp_base),
        selected_folders=selected_folders,
    )

    selected_runs = {folder: ["1"] for folder in selected_folders}
    step1(**common_kwargs, store_id_to_store_label=STORE_ID_TO_STORE_LABEL)
    step2(**common_kwargs, selected_runs=selected_runs)
    step3(**common_kwargs, control_fit_method="OLS", selected_runs=selected_runs)
    step4(**common_kwargs, selected_runs=selected_runs)

    set_session_table_column(
        base_dir=str(tmp_base), column="cohort", values={folder: "consistency" for folder in selected_folders}
    )
    group_analysis(**common_kwargs, selected_runs=selected_runs, compare_by=["cohort"])

    actual_output_dir = str(
        Path(default_output_root_folder(base_dir=str(tmp_base))) / "groups" / "cohort" / "consistency_group"
    )
    assert Path(actual_output_dir).is_dir(), f"No group directory found at {actual_output_dir}"

    compare_output_folders(
        actual_dir=actual_output_dir,
        expected_dir=str(standard_output_dir),
        event_ts_offset=event_ts_offset_for(tmp_base),
        # The reference holds empty z_score_<site>.hdf5 stand-ins that only existed so the
        # visualizer could read recording-site names off their filenames. Sites now come
        # from storesList.csv, so a group no longer writes them.
        name_map={"z_score_region.hdf5": None},
        # A group labels each member run by its path below the output root folder, where the
        # reference was written when a run folder carried its session in its own name.
        label_map={f"{session}_output_1": f"{session}/output_1" for session in (Path(s).name for s in SESSION_SUBDIRS)},
    )
