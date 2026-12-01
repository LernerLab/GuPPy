"""Collect per-run summary tables (tonic epoch means, covariate correlations) across a group's members."""

import pandas as pd

from .nested_average import average_within_units


def stack_member_tables(*, member_tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack every member's table into one, keyed by member label.

    Parameters
    ----------
    member_tables : dict of str to pd.DataFrame
        Each member run's table, keyed by the member's label. Every table must share the
        same index names and columns.

    Returns
    -------
    pd.DataFrame
        The member tables concatenated in order, with ``member`` prepended as the outermost
        index level.
    """
    return pd.concat(member_tables, names=["member"])


def summarize_member_tables(
    *,
    member_tables: dict[str, pd.DataFrame],
    member_keys: dict[str, tuple[str, ...]],
    value_columns: list[str],
) -> pd.DataFrame:
    """Summarize each value across the group's independent units as its mean, standard error and count.

    Members are first averaged within their units, leaving out members with a NaN value.
    Units with no value are left out of the mean, standard error and count.

    Parameters
    ----------
    member_tables : dict of str to pd.DataFrame
        Each member run's table, keyed by the member's label, all sharing one index.
    member_keys : dict of str to tuple of str
        Each member label's values of the group's "average within" columns, outermost first.
        Empty tuples make every member its own unit.
    value_columns : list of str
        Columns to summarize.

    Returns
    -------
    pd.DataFrame
        One row per index entry, in the first member's order, with ``<column>_mean``,
        ``<column>_sem`` and ``<column>_n`` for every column in ``value_columns``. The
        standard error is the sample standard deviation over the square root of the count,
        so it is NaN when fewer than two units have a value.
    """
    first_table = next(iter(member_tables.values()))
    summary = pd.DataFrame(index=first_table.index)
    for column in value_columns:
        member_values = pd.DataFrame({label: table[column] for label, table in member_tables.items()})
        values = average_within_units(member_values=member_values, member_keys=member_keys).loc[first_table.index]
        summary[column + "_mean"] = values.mean(axis=1)
        summary[column + "_sem"] = values.sem(axis=1)
        summary[column + "_n"] = values.count(axis=1)
    return summary
