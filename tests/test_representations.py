"""Check that named representations can be reused by different metrics."""

import cebra
import numpy as np
import pytest

import cebra_lens as lens


def test_grouped_metrics_accept_selected_captures():
    rng = np.random.default_rng(13)
    sample_indices = np.arange(8)
    first = rng.normal(size=(8, 8))
    second = rng.normal(size=(8, 3))
    capture = lens.Representations({"first": first, "second": second},
                                   sample_indices, 9)
    selected = capture.select_layers("second", "first")
    assert list(selected.layers) == ["second", "first"]
    assert selected.layers["first"] is first

    metric = lens.CKA(comparisons=[("original", "reordered")])
    scores = lens.compute_metric({"original": capture, "reordered": [selected]},
                                 metric)
    expected = metric.compare(first, second)
    np.testing.assert_allclose(scores["original_v_reordered"],
                               [[expected, expected]])

    shifted = lens.Representations(selected.layers, sample_indices + 1, 9)
    with pytest.raises(ValueError, match="matching sample indices"):
        lens.compute_metric({"original": capture, "reordered": shifted}, metric)

    labels = capture.align(np.arange(9) % 2)
    rdm_metric = lens.RDM(first, labels, is_discrete_labels=True,
                          metric="euclidean")
    grouped = lens.compute_metric({"run": selected}, rdm_metric)["run"][0]
    direct = rdm_metric.compute([second, first])
    for (grouped_rdm, _), (direct_rdm, _) in zip(grouped, direct):
        np.testing.assert_allclose(grouped_rdm, direct_rdm)


def test_grouped_tsne_uses_capture_sample_axis(monkeypatch):
    from cebra_lens.quantification import tsne

    class StubTSNE:
        def __init__(self, n_components):
            assert n_components == 3

        def fit_transform(self, samples):
            assert samples.shape == (40, 60)
            return np.zeros((40, 3))

    monkeypatch.setattr(tsne, "TSNE", StubTSNE)
    capture = lens.Representations({"embedding": np.zeros((40, 60))},
                                   np.arange(40), 40)
    result = lens.compute_metric({"run": capture}, lens.Tsne())
    assert result["run"].shape == (1, 1, 40, 3)


@pytest.mark.parametrize("architecture", ["offset1-model", "offset10-model"])
def test_capture_preserves_sample_indices_and_composes_with_metrics(
        architecture):
    rng = np.random.default_rng(10)
    train = rng.normal(size=(64, 5)).astype(np.float32)
    test = rng.normal(size=(48, 5)).astype(np.float32)
    model = cebra.CEBRA(
        model_architecture=architecture,
        max_iterations=2,
        batch_size=12,
        output_dimension=3,
        pad_before_transform=False,
        device="cpu",
    ).fit(train, train[:, 0])

    captured = lens.get_representations(model, test, include_input=True)
    expected = model.transform(test)
    offset = model.offset_
    indices = np.arange(offset.left, offset.left + len(expected))
    np.testing.assert_array_equal(captured.sample_indices, indices)
    np.testing.assert_array_equal(captured.layers["input"], test[indices])
    np.testing.assert_allclose(captured.layers["embedding"], expected)
    assert any(name.startswith("net.") for name in captured.layers)
    assert all(
        len(layer) == len(expected) for layer in captured.layers.values())

    labels = (test[:, 1] > 0).astype(int)
    aligned = captured.align(labels)
    np.testing.assert_array_equal(aligned, labels[indices])
    with pytest.raises(ValueError, match="per original input sample"):
        captured.align(labels[:1])

    embedding = captured.layers["embedding"]
    input_data = captured.layers["input"]
    assert lens.CKA().compare(input_data, embedding) >= 0
    rdm = lens.RDM(input_data,
                   aligned,
                   is_discrete_labels=True,
                   metric="euclidean")
    matrix, _ = rdm.compute(embedding)[0]
    num_balanced_samples = 2 * np.bincount(aligned).min()
    assert matrix.shape == (num_balanced_samples, num_balanced_samples)


@pytest.mark.parametrize("regularized", [False, True])
def test_capture_for_session_solvers(regularized, make_sessions, fit_session_solver):
    train, train_labels = make_sessions((80, 93), seed=8)
    test, test_labels = make_sessions((55, 61), seed=9)
    solver = fit_session_solver("offset10-model", regularized, train, train_labels)
    captured = lens.get_representations(solver,
                                        test,
                                        session_id=1,
                                        alignment_labels=test_labels,
                                        include_input=True,
                                        pad_before_transform=False)
    expected = solver.transform(test,
                                test_labels,
                                session_id=1,
                                pad_before_transform=False)
    indices = np.arange(5, 5 + len(expected))
    np.testing.assert_array_equal(captured.sample_indices, indices)
    np.testing.assert_allclose(captured.layers["embedding"], expected.numpy())
    aligned = solver.aligned_inputs(test, test_labels, session_id=1)
    np.testing.assert_allclose(captured.layers["input"],
                               aligned[indices].numpy())
    np.testing.assert_allclose(captured.align(test_labels[1]),
                               test_labels[1][indices])
    assert all(
        len(layer) == len(indices) for layer in captured.layers.values())
