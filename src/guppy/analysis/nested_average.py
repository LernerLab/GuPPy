"""Average a group's member runs within nested units before the group-level statistics.

A group's mean and standard error treat each column they are computed over as one
independent sample. When several runs come from the same subject, those runs are not
independent, so they are first averaged into one value per subject and the group statistics
are computed across subjects. Further nested levels (for example days within a subject) are
averaged from the innermost level outward, so each level contributes equally to the one
above it whatever its number of runs.
"""

import pandas as pd


def average_within_units(*, member_values: pd.DataFrame, member_keys: dict[str, tuple[str, ...]]) -> pd.DataFrame:
    """Collapse member columns into one column per independent unit.

    Parameters
    ----------
    member_values : pd.DataFrame
        One column per member, labelled by the member's label. Rows are whatever the
        members share: PSTH timepoints, tonic epochs, metric/covariate pairs.
    member_keys : dict of str to tuple of str
        For every column of ``member_values``, the member's value of each "average within"
        column, outermost first. The first value names the independent unit the group's
        statistics are computed across; each later value names a level nested inside the
        ones before it. Empty tuples leave every member as its own unit.

    Returns
    -------
    pd.DataFrame
        One column per unit, labelled by the unit's value, in order of first appearance.
        Each level is the NaN-ignoring mean of the level nested inside it. When the keys are
        empty, ``member_values`` is returned unchanged.
    """
    depth = len(next(iter(member_keys.values())))
    if depth == 0:
        return member_values

    keyed = member_values.T
    keyed.index = pd.MultiIndex.from_tuples([member_keys[label] for label in member_values.columns])
    for level in range(depth - 1, 0, -1):
        keyed = keyed.groupby(level=list(range(level + 1)), sort=False).mean()
    units = keyed.groupby(level=0, sort=False).mean().T
    units.columns = [str(unit) for unit in units.columns]
    return units
