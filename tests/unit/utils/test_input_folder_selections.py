from pathlib import Path

import pytest

from guppy.utils.input_folder_selections import (
    input_folder_selection_names,
    load_input_folder_selection,
    save_input_folder_selection,
)


@pytest.fixture
def input_root_folder(tmp_path):
    """An input root holding three session folders at different depths."""
    root = tmp_path / "data"
    for relative_path in ["subject1/day1", "subject1/day2", "subject2_day1"]:
        (root / relative_path).mkdir(parents=True)
    return root


@pytest.fixture
def output_root_folder(tmp_path):
    root = tmp_path / "derivatives"
    root.mkdir()
    return root


class TestSaveInputFolderSelection:
    def test_writes_sorted_relative_paths(self, input_root_folder, output_root_folder):
        saved_path = save_input_folder_selection(
            output_root_folder=str(output_root_folder),
            input_root_folder=str(input_root_folder),
            name="prototype",
            session_folders=[str(input_root_folder / "subject2_day1"), str(input_root_folder / "subject1" / "day2")],
        )
        assert saved_path == str(output_root_folder / "guppy_input_folder_selections" / "prototype.txt")
        assert Path(saved_path).read_text() == "subject1/day2\nsubject2_day1\n"

    def test_replaces_a_selection_of_the_same_name(self, input_root_folder, output_root_folder):
        for session in ["subject1/day1", "subject2_day1"]:
            saved_path = save_input_folder_selection(
                output_root_folder=str(output_root_folder),
                input_root_folder=str(input_root_folder),
                name="prototype",
                session_folders=[str(input_root_folder / session)],
            )
        assert Path(saved_path).read_text() == "subject2_day1\n"

    @pytest.mark.parametrize("name", ["", "  ", "a/b", "..", ".hidden", "what?"])
    def test_refuses_a_name_that_is_not_a_file_name(self, input_root_folder, output_root_folder, name):
        with pytest.raises(ValueError, match="cannot be used as a file name"):
            save_input_folder_selection(
                output_root_folder=str(output_root_folder),
                input_root_folder=str(input_root_folder),
                name=name,
                session_folders=[str(input_root_folder / "subject2_day1")],
            )

    def test_refuses_a_session_outside_the_input_root(self, input_root_folder, output_root_folder, tmp_path):
        with pytest.raises(ValueError, match="is not inside the input root folder"):
            save_input_folder_selection(
                output_root_folder=str(output_root_folder),
                input_root_folder=str(input_root_folder),
                name="prototype",
                session_folders=[str(tmp_path / "elsewhere")],
            )


class TestLoadInputFolderSelection:
    def test_returns_absolute_paths_in_saved_order(self, input_root_folder, output_root_folder):
        selections_folder = output_root_folder / "guppy_input_folder_selections"
        selections_folder.mkdir()
        (selections_folder / "prototype.txt").write_text("subject2_day1\n\nsubject1/day1\n")
        assert load_input_folder_selection(
            output_root_folder=str(output_root_folder), input_root_folder=str(input_root_folder), name="prototype"
        ) == [str(input_root_folder / "subject2_day1"), str(input_root_folder / "subject1" / "day1")]

    def test_refuses_a_session_folder_that_is_gone(self, input_root_folder, output_root_folder):
        selections_folder = output_root_folder / "guppy_input_folder_selections"
        selections_folder.mkdir()
        (selections_folder / "prototype.txt").write_text("subject1/day1\nsubject3/day1\n")
        with pytest.raises(ValueError, match="subject3/day1"):
            load_input_folder_selection(
                output_root_folder=str(output_root_folder), input_root_folder=str(input_root_folder), name="prototype"
            )


class TestInputFolderSelectionNames:
    def test_lists_names_ignoring_case(self, output_root_folder):
        selections_folder = output_root_folder / "guppy_input_folder_selections"
        selections_folder.mkdir()
        for file_name in ["prototype.txt", "All sessions.txt", "notes.md"]:
            (selections_folder / file_name).touch()
        assert input_folder_selection_names(output_root_folder=str(output_root_folder)) == ["All sessions", "prototype"]

    def test_empty_when_nothing_saved(self, output_root_folder):
        assert input_folder_selection_names(output_root_folder=str(output_root_folder)) == []
