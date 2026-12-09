import numpy as np
import pytest
import torch

from cebra_lens.quantification.misc import (
    bin_labels,
    label_types_of,
    sample_conditions,
)


def test_label_types_are_inferred_per_column():
    labels = np.empty((4, 3), dtype=object)
    labels[:, 0] = [0.1, 0.5, 0.9, 1.3]
    labels[:, 1] = [0, 1, 0, 1]
    labels[:, 2] = ["a", "b", "a", "b"]

    assert label_types_of(labels) == ["continuous", "discrete", "discrete"]
    assert label_types_of(torch.linspace(0, 1, 5)) == ["continuous"]
    assert label_types_of(np.arange(5), "continuous") == ["continuous"]
    with pytest.raises(ValueError, match="label_types"):
        label_types_of(labels, ["continuous", "discrete"])
    with pytest.raises(ValueError, match="label_types"):
        label_types_of(np.arange(5), "categorical")


def test_discrete_labels_give_one_condition_per_value():
    conditions, names = bin_labels(np.array(["b", "a", "b", "c"]))

    assert names == ["a", "b", "c"]
    assert conditions.tolist() == [1, 0, 1, 2]


@pytest.mark.parametrize("dtype", [str, bytes, object])
def test_numeric_strings_keep_distinct_conditions(dtype):
    labels = np.array(["1.1", "1.10", "1.2", "1.1"], dtype=dtype)

    conditions, names = bin_labels(labels)

    assert label_types_of(labels) == ["discrete"]
    assert names == [str(value) for value in labels[:3]]
    assert conditions.tolist() == [0, 1, 2, 0]


def test_continuous_frames_bin_into_equal_ranges():
    frames = np.tile(np.arange(900), 3)

    conditions, names = bin_labels(frames, "continuous", num_bins=30)

    assert len(names) == 30
    for k in range(30):
        assert np.unique(frames[conditions == k]).tolist() == list(
            range(30 * k, 30 * k + 30)
        )


def test_columns_combine_into_joint_conditions():
    position = np.tile(np.linspace(0, 1.6, 100), 2)
    labels = np.empty((200, 2), dtype=object)
    labels[:, 0] = position
    labels[:, 1] = np.repeat(["left", "right"], 100)

    conditions, names = bin_labels(labels, ["continuous", "discrete"], num_bins=8)

    assert len(names) == 16 and names[0].endswith("| left")
    assert all(np.bincount(conditions) > 0)


def test_default_bins_warn_on_few_samples():
    with pytest.warns(UserWarning, match="fewer than 1000"):
        bin_labels(np.linspace(0, 1, 100), "continuous")


def test_sample_conditions_equalizes_or_keeps_all():
    conditions = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])

    assert [len(g) for g in sample_conditions(conditions)] == [3, 2, 4]
    drawn = sample_conditions(conditions, samples_per_condition=5)
    assert [len(g) for g in drawn] == [2, 2, 2]
    assert all(set(conditions[g]) == {i} for i, g in enumerate(drawn))
