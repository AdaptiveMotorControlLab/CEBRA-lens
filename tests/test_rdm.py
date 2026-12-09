from unittest.mock import patch

import numpy as np
import pytest
import torch

import cebra_lens


def test_discrete_labels_give_equal_blocks_per_condition():
    labels = np.repeat([0, 1, 2], [10, 12, 15])
    rdm = cebra_lens.RDM(np.random.rand(37, 4), labels, label_types="discrete")

    assert rdm.idxs.shape == (3, 10)
    assert rdm.condition_names == ["0", "1", "2"]
    assert all(set(labels[row]) == {i} for i, row in enumerate(rdm.idxs))


def test_continuous_labels_are_binned():
    frames = np.tile(np.arange(900), 2)
    rdm = cebra_lens.RDM(
        np.random.rand(1800, 4), frames, label_types="continuous", num_bins=30
    )

    assert rdm.idxs.shape == (30, 60)
    assert rdm.label_types == ["continuous"]


def test_integer_labels_default_to_discrete():
    rdm = cebra_lens.RDM(np.random.rand(20, 3), torch.arange(20) % 4)

    assert rdm.label_types == ["discrete"] and rdm.idxs.shape == (4, 5)


def test_two_columns_make_joint_conditions():
    labels = np.empty((400, 2), dtype=object)
    labels[:, 0] = np.tile(np.linspace(0, 1.6, 200), 2)
    labels[:, 1] = np.repeat(["left", "right"], 200)
    rdm = cebra_lens.RDM(
        np.random.rand(400, 3), labels, ["continuous", "discrete"], num_bins=4
    )

    assert rdm.num_bins == 8 and rdm.idxs.shape[1] == 50


def test_create_oracle_rdm():
    rdm = cebra_lens.RDM(np.random.rand(8, 3), np.repeat([0, 1], 4))
    oracle = rdm._create_oracle_rdm()
    assert oracle.shape == (8 * 7 // 2,)


def test_compute_per_layer_and_bool_oracle():
    activation = np.random.default_rng(7).random((12, 5))
    labels = np.repeat([0, 1, 2], 4)
    rdm = cebra_lens.RDM(activation, labels, label_types="discrete")
    matrix, corr = rdm._compute_per_layer(activation, bool_oracle=True)
    assert matrix.shape == (12, 12)
    assert np.isfinite(corr)


def test_compute_single_activation_tensor():
    data = torch.rand((20, 5))
    label = torch.arange(20) % 2
    rdm = cebra_lens.RDM(data, label, label_types="discrete")
    result = rdm.compute(data)
    assert isinstance(result, list)
    assert isinstance(result[0], tuple)
    assert result[0][0].shape == (20, 20)


def test_compute_per_layer_transposes_if_needed():
    rdm = cebra_lens.RDM(torch.rand((10, 5)), np.arange(10) % 2)
    rdm._compute_per_layer(np.random.rand(5, 10))


@patch("cebra_lens.utils_plot.plot_rdm_correlation")
@patch("cebra_lens.utils_plot.plot_rdm_all")
def test_rdm_plot_passes_the_condition_of_each_row(mock_all, mock_corr):
    rdm = cebra_lens.RDM(np.random.rand(12, 3), np.repeat(["a", "b", "c"], 4))

    rdm.plot({"group": [np.random.rand(12, 12)]}, bool_oracle=True)
    assert mock_corr.called

    rdm.plot({"group": [np.random.rand(12, 12)]})
    assert (
        mock_all.call_args.kwargs["labels"].tolist()
        == ["a"] * 4 + ["b"] * 4 + ["c"] * 4
    )


def test_plot_rdm_puts_one_tick_per_condition():
    import matplotlib.pyplot as plt

    labels = np.repeat(["a", "b", "c"], 4)
    cebra_lens.plot_rdm([np.random.rand(12, 12)], labels=labels, titles=["x"])

    ax = plt.gcf().axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b", "c"]
    assert ax.get_xticks().tolist() == [1.5, 5.5, 9.5]
    plt.close("all")


def test_rdm_plot_distinguishes_close_continuous_bin_boundaries():
    import matplotlib.pyplot as plt

    labels = np.linspace(1000, 1001, 17)
    data = np.random.default_rng(0).random((len(labels), 3))
    rdm = cebra_lens.RDM(data, labels, num_bins=4)
    fig, ax = plt.subplots()
    try:
        rdm.plot({"group": [rdm.compute(data)]}, ax=ax)

        expected = [
            "1000–1000.25",
            "1000.25–1000.5",
            "1000.5–1000.75",
            "1000.75–1001",
        ]
        assert [tick.get_text() for tick in ax.get_xticklabels()] == expected
        assert [tick.get_text() for tick in ax.get_yticklabels()] == expected
        np.testing.assert_array_equal(ax.get_xticks(), [1.5, 5.5, 9.5, 13.5])
    finally:
        plt.close(fig)
