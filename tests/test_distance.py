import numpy as np
import pytest

import cebra_lens


def _layers(data):
    return [data.T]


def test_interbin_separates_conditions():
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1], 50)
    data = rng.normal(size=(100, 4)) * 0.1 + labels[:, None]
    near = cebra_lens.Distance(data, labels, metric="euclidean").compute(
        _layers(data)
    )
    shuffled = cebra_lens.Distance(
        data, rng.permutation(labels), metric="euclidean"
    ).compute(_layers(data))

    assert near[0] > shuffled[0]


def test_intrabin_uses_every_sample_of_unequal_conditions():
    labels = np.repeat(["a", "b"], [30, 70])
    metric = cebra_lens.Distance(
        np.random.rand(100, 3), labels, distance_label="intrabin"
    )

    assert [len(i) for i in metric.indices] == [30, 70]
    assert np.isfinite(metric.compute(_layers(np.random.rand(100, 3)))[0])


def test_interrep_groups_repetitions_within_each_bin():
    frames = np.tile(np.arange(900), 3)
    repeats = np.repeat([0, 1, 2], 900)
    metric = cebra_lens.Distance(
        np.random.rand(2700, 3),
        frames,
        label_types="continuous",
        num_bins=30,
        distance_label="interrep",
        repetitions=repeats,
    )

    assert len(metric.repetition_indices) == 30
    assert [len(r) for r in metric.repetition_indices[0]] == [30, 30, 30]
    assert np.isfinite(metric.compute(_layers(np.random.rand(2700, 3)))[0])


def test_interrep_needs_repetitions():
    with pytest.raises(ValueError, match="repetitions"):
        cebra_lens.Distance(
            np.random.rand(10, 2), np.arange(10) % 2, distance_label="interrep"
        )
