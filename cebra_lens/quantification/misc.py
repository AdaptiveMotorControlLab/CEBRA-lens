"""misc functions like normalization and possibly others"""

import warnings
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import numpy.typing as npt
import torch


def normalize_minmax(rdm: npt.NDArray) -> npt.NDArray:
    """Normalizes a given array using Min-Max normalization.

    Args:
        rdm : npt.NDArray
            A NumPy array to be normalized. This can be any numeric array, such as an RDM (Representational
            Dissimilarity Matrix), where values are normalized to the range [0, 1].

    Returns:
        npt.NDArray
            A normalized NumPy array where the minimum value is scaled to 0 and the maximum value is scaled to 1.
    """

    rdm_min = np.min(rdm)
    rdm_max = np.max(rdm)
    return (rdm - rdm_min) / (rdm_max - rdm_min)


LABEL_TYPES = ("continuous", "discrete")


def _label_columns(labels) -> np.ndarray:
    """The labels as a (samples, columns) array."""
    if torch.is_tensor(labels):
        labels = labels.detach().cpu().numpy()
    labels = np.asarray(labels)
    if labels.ndim == 1:
        labels = labels[:, None]
    if labels.ndim != 2:
        raise ValueError(
            f"Labels must have one row per sample and one column per label, got shape {labels.shape}."
        )
    return labels


def _infer_label_type(column: np.ndarray) -> str:
    if column.dtype.kind in "bSUT":
        return "discrete"
    if column.dtype.kind == "O" and all(
        isinstance(value, (str, bytes)) for value in column
    ):
        return "discrete"
    try:
        values = column.astype(float)
    except (TypeError, ValueError):
        return "discrete"
    finite = values[np.isfinite(values)]
    return "continuous" if np.any(finite != np.round(finite)) else "discrete"


def label_types_of(
    labels, label_types: Optional[Union[str, Sequence[str]]] = None
) -> List[str]:
    """The type of each label column, ``"continuous"`` or ``"discrete"``.

    Args:
        labels : array-like
            One row per sample, one column per label (a 1D array is one label).
        label_types : str or list of str, optional
            The type of each column, or one type for all columns. By default each column
            is inferred: numbers with a fractional part are continuous, and integers,
            booleans, and strings are discrete. Pass ``"continuous"`` for integer-valued
            quantities such as frame indices, which are otherwise read as categories.

    Returns:
        List[str]
            One type per label column.

    Examples
    --------
    .. code-block:: python

        import numpy as np
        from cebra_lens.quantification.misc import label_types_of

        frames = np.tile(np.arange(900), 2)
        label_types_of(frames)                 # ["discrete"]
        label_types_of(frames, "continuous")   # ["continuous"]
    """
    columns = _label_columns(labels)
    if label_types is None:
        return [_infer_label_type(columns[:, i]) for i in range(columns.shape[1])]
    if isinstance(label_types, str):
        label_types = [label_types] * columns.shape[1]
    label_types = list(label_types)
    if len(label_types) != columns.shape[1] or not set(label_types) <= set(LABEL_TYPES):
        raise ValueError(
            f"label_types needs 'continuous' or 'discrete' for each of the "
            f"{columns.shape[1]} label columns, got {label_types}."
        )
    return label_types


def _default_num_bins(num_samples: int) -> int:
    if num_samples < 1000:
        warnings.warn(
            "Binning a continuous label of fewer than 1000 samples gives few, noisy bins. "
            "Pass num_bins, or bin the label yourself and pass it as discrete.",
            UserWarning,
        )
    return max(2, int(0.005 * num_samples))


def bin_labels(
    labels,
    label_types: Optional[Union[str, Sequence[str]]] = None,
    num_bins: Optional[Union[int, Sequence[Optional[int]]]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Assign each sample to a condition.

    A discrete column gives one condition per value. A continuous column is cut into
    ``num_bins`` equal-width bins between its minimum and maximum. With several columns,
    a condition is one combination of their values or bins, for example a position bin
    and a running direction. Conditions are ordered by the first column, then the next.

    Args:
        labels : array-like
            One row per sample, one column per label (a 1D array is one label).
        label_types : str or list of str, optional
            ``"continuous"`` or ``"discrete"`` for each column, see :func:`label_types_of`.
        num_bins : int or list, optional
            The number of bins of each continuous column, or one number for all of them.
            By default ``max(2, 0.005 * num_samples)``.

    Returns:
        Tuple[np.ndarray, List[str]]
            The condition index of each sample, and the name of each condition, such as
            ``"0.2–0.4 | right"``. Combinations without samples are left out.

    Examples
    --------
    .. code-block:: python

        import numpy as np
        from cebra_lens.quantification.misc import bin_labels

        position = np.random.default_rng(0).uniform(0, 1.6, 1000)
        direction = np.where(np.arange(1000) % 2, "left", "right")
        labels = np.column_stack([position, direction]).astype(object)
        labels[:, 0] = position
        codes, names = bin_labels(labels, ["continuous", "discrete"], num_bins=8)
    """
    columns = _label_columns(labels)
    types = label_types_of(columns, label_types)
    continuous = [i for i, t in enumerate(types) if t == "continuous"]
    if num_bins is None or isinstance(num_bins, (int, np.integer)):
        num_bins = {i: num_bins for i in continuous}
    else:
        num_bins = list(num_bins)
        if len(num_bins) != len(continuous):
            raise ValueError(
                f"num_bins needs one value per continuous column ({len(continuous)}), got {num_bins}."
            )
        num_bins = dict(zip(continuous, num_bins))

    codes, names = [], []
    for i, kind in enumerate(types):
        column = columns[:, i]
        if kind == "discrete":
            values, code = np.unique(column, return_inverse=True)
            names.append([str(v) for v in values])
        else:
            values = column.astype(float)
            bins = num_bins[i] or _default_num_bins(len(values))
            edges = np.linspace(np.nanmin(values), np.nanmax(values), bins + 1)
            code = np.digitize(values, edges[1:-1])  # the maximum falls in the last bin
            unique_edges, edge_indices = np.unique(edges, return_inverse=True)
            edge_names = [f"{edge:.3g}" for edge in unique_edges]
            if len(set(edge_names)) < len(unique_edges):
                # Use round-trip labels so adjacent conditions cannot share a name.
                edge_names = [
                    repr(float(edge)).removesuffix(".0") for edge in unique_edges
                ]
            edge_names = [edge_names[index] for index in edge_indices]
            names.append([f"{lo}–{hi}" for lo, hi in zip(edge_names, edge_names[1:])])
        codes.append(np.ravel(code))

    combinations, condition = np.unique(
        np.stack(codes, axis=1), axis=0, return_inverse=True
    )
    condition_names = [
        " | ".join(names[i][c] for i, c in enumerate(row)) for row in combinations
    ]
    return np.ravel(condition), condition_names


def sample_conditions(
    conditions: np.ndarray,
    samples_per_condition: Optional[int] = None,
    seed: int = 0,
) -> List[np.ndarray]:
    """The sample indices of each condition, in condition order.

    Args:
        conditions : np.ndarray
            The condition index of each sample, as :func:`bin_labels` returns.
        samples_per_condition : int, optional
            Draw the same number of samples from every condition: this many, or the size
            of the smallest condition if that is smaller. By default every sample is kept.
        seed : int
            The seed of the draw.

    Returns:
        List[np.ndarray]
            One sorted array of sample indices per condition.
    """
    groups = [np.flatnonzero(conditions == c) for c in np.unique(conditions)]
    if samples_per_condition is None:
        return groups
    count = min(samples_per_condition, min(len(g) for g in groups))
    rng = np.random.default_rng(seed)
    return [np.sort(rng.choice(g, count, replace=False)) for g in groups]
