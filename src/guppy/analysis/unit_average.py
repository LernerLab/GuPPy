"""Average a group's member runs into one value per unit of analysis before the group-level statistics.

A group's mean and standard error treat each column they are computed over as one
independent sample. When several runs come from the same subject, those runs are not
independent, so with the subject as the unit of analysis they are first averaged into one
value per subject and the group statistics are computed across subjects.
"""

import pandas as pd


def average_by_unit(*, member_values: pd.DataFrame, member_units: dict[str, str]) -> pd.DataFrame:
    """Collapse member columns into one column per unit of analysis.

    Parameters
    ----------
    member_values : pd.DataFrame
        One column per member, labelled by the member's label. Rows are whatever the
        members share: PSTH timepoints, tonic epochs, metric/covariate pairs.
    member_units : dict of str to str
        For every column of ``member_values``, the unit the member belongs to, such as its
        subject or its session.

    Returns
    -------
    pd.DataFrame
        One column per unit, labelled by the unit, in order of first appearance, each the
        NaN-ignoring mean of its members.
    """
    units = member_values.T.groupby([member_units[label] for label in member_values.columns], sort=False).mean().T
    units.columns = [str(unit) for unit in units.columns]
    return units
