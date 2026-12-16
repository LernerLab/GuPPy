from pathlib import Path

from guppy.utils.group_comparisons import (
    comparison_folder_for,
    read_comparison_manifest,
    write_comparison_manifest,
)


class TestComparisonFolderFor:
    def test_names_both_groups_beside_the_first(self, tmp_path):
        folder = comparison_folder_for(
            group_folder_a=str(tmp_path / "drug_group"), group_folder_b=str(tmp_path / "saline_group")
        )

        assert folder == str(tmp_path / "drug_vs_saline_comparison")


class TestComparisonManifest:
    def test_round_trips(self, tmp_path):
        write_comparison_manifest(comparison_folder=str(tmp_path), group_folder_a="/a_group", group_folder_b="/b_group")

        assert read_comparison_manifest(comparison_folder=str(tmp_path)) == {
            "group_a": "/a_group",
            "group_b": "/b_group",
        }
        assert Path(tmp_path / "group_comparison.json").is_file()
