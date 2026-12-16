"""Where a comparison of two groups is written, and the manifest naming its groups."""

import json
from pathlib import Path

from .utils import parse_group_name

COMPARISON_MARKER = "_comparison"
COMPARISON_MANIFEST_FILENAME = "group_comparison.json"


def comparison_folder_for(*, group_folder_a: str, group_folder_b: str) -> str:
    """Return the directory a comparison of two groups is written to.

    Parameters
    ----------
    group_folder_a, group_folder_b : str
        The two group directories, in the order their difference is taken (``a - b``).

    Returns
    -------
    str
        ``<parent of group_folder_a>/<name_a>_vs_<name_b>_comparison``.
    """
    name = f"{parse_group_name(group_folder_a)}_vs_{parse_group_name(group_folder_b)}{COMPARISON_MARKER}"
    return str(Path(group_folder_a).parent / name)


def write_comparison_manifest(*, comparison_folder: str, group_folder_a: str, group_folder_b: str) -> None:
    """Record which two groups a comparison directory compares.

    Parameters
    ----------
    comparison_folder : str
        The comparison directory, which must exist.
    group_folder_a, group_folder_b : str
        The two group directories, in the order their difference is taken.
    """
    with (Path(comparison_folder) / COMPARISON_MANIFEST_FILENAME).open("w") as manifest_file:
        json.dump({"group_a": str(group_folder_a), "group_b": str(group_folder_b)}, manifest_file, indent=2)


def read_comparison_manifest(*, comparison_folder: str) -> dict[str, str]:
    """Read which two groups a comparison directory compares.

    Parameters
    ----------
    comparison_folder : str
        A comparison directory.

    Returns
    -------
    dict of str to str
        ``{"group_a": ..., "group_b": ...}``, the two group directories.
    """
    with (Path(comparison_folder) / COMPARISON_MANIFEST_FILENAME).open() as manifest_file:
        return json.load(manifest_file)
