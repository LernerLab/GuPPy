"""Named lists of session folders saved from the homepage's Input Folder Selection card.

Each selection is a plain-text file in ``<output root>/guppy_input_folder_selections/``, named
``<selection name>.txt``, holding one session path per line relative to the input root folder.
"""

from pathlib import Path

from .utils import session_relative_path

INPUT_FOLDER_SELECTIONS_FOLDER = "guppy_input_folder_selections"


def _selection_path(*, output_root_folder: str, name: str) -> Path:
    """Return the file a named selection is stored in, refusing a name that is not a plain file name."""
    stripped_name = name.strip()
    if not stripped_name or any(character in stripped_name for character in '/\\:*?"<>|') or stripped_name[0] == ".":
        raise ValueError(
            f"Selection name {name!r} cannot be used as a file name. Use letters, numbers, spaces, "
            "dashes, or underscores, and do not start it with a dot."
        )
    return Path(output_root_folder) / INPUT_FOLDER_SELECTIONS_FOLDER / f"{stripped_name}.txt"


def input_folder_selection_names(*, output_root_folder: str) -> list[str]:
    """Return the names of the selections saved in an output root folder.

    Parameters
    ----------
    output_root_folder : str
        The project's output root folder.

    Returns
    -------
    list of str
        Selection names, sorted ignoring case; empty when none have been saved.
    """
    selections_folder = Path(output_root_folder) / INPUT_FOLDER_SELECTIONS_FOLDER
    return sorted((path.stem for path in selections_folder.glob("*.txt")), key=str.casefold)


def save_input_folder_selection(
    *, output_root_folder: str, input_root_folder: str, name: str, session_folders: list[str]
) -> str:
    """Save session folders as a named selection, replacing any selection of that name.

    Parameters
    ----------
    output_root_folder : str
        The project's output root folder, which holds the selections.
    input_root_folder : str
        The folder the session folders sit under; the file stores paths relative to it.
    name : str
        The selection's name, used as its file name.
    session_folders : list of str
        Absolute paths of the session folders to save.

    Returns
    -------
    str
        Path of the file written.

    Raises
    ------
    ValueError
        If ``name`` cannot be a file name, ``session_folders`` is empty, or a session folder
        does not sit under ``input_root_folder``.
    """
    selection_path = _selection_path(output_root_folder=output_root_folder, name=name)
    if not session_folders:
        raise ValueError("Selected files is empty, so there is no selection to save. Select session folders first.")
    relative_paths = sorted(
        Path(session_relative_path(session_path=session_folder, input_root_folder=input_root_folder)).as_posix()
        for session_folder in session_folders
    )
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    selection_path.write_text("".join(f"{relative_path}\n" for relative_path in relative_paths))
    return str(selection_path)


def load_input_folder_selection(*, output_root_folder: str, input_root_folder: str, name: str) -> list[str]:
    """Read a named selection back as absolute session folder paths.

    Parameters
    ----------
    output_root_folder : str
        The project's output root folder, which holds the selections.
    input_root_folder : str
        The folder the saved paths are relative to.
    name : str
        The selection's name.

    Returns
    -------
    list of str
        Absolute paths of the selection's session folders, in the order saved.

    Raises
    ------
    ValueError
        If a saved session folder no longer exists under ``input_root_folder``.
    """
    selection_path = _selection_path(output_root_folder=output_root_folder, name=name)
    relative_paths = [line.strip() for line in selection_path.read_text().splitlines() if line.strip()]
    session_folders = [str(Path(input_root_folder, relative_path)) for relative_path in relative_paths]
    missing = [
        relative_path
        for relative_path, folder in zip(relative_paths, session_folders, strict=True)
        if not Path(folder).is_dir()
    ]
    if missing:
        raise ValueError(
            f"Selection {name!r} names session folders that are not in the input root folder "
            f"{input_root_folder!r}: {', '.join(missing)}. Move them back, or edit {str(selection_path)!r} "
            "to remove them."
        )
    return session_folders
