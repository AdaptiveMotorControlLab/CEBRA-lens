from collections import namedtuple
from functools import partial
from unittest.mock import MagicMock, patch

import cebra
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

import cebra_lens as lens
from cebra_lens import activations
from cebra_lens.activations import (_cut_array, get_activations_model,
                                    get_cut_indices)


def test_cut_array_no_cut():
    arr = np.arange(10).reshape(2, 5)
    result = _cut_array(arr, (0, 0))
    np.testing.assert_array_equal(result, arr)


def test_cut_array_with_cut():
    arr = np.array([[1, 2, 3, 4, 5]])
    result = _cut_array(arr, (1, -1))
    np.testing.assert_array_equal(result, np.array([[2, 3, 4]]))


def test_get_cut_indices():
    Offset = namedtuple("Offset", ["left", "right"])

    # Mock the model's get_offset behavior
    model_mock = MagicMock()
    model_mock.get_offset.return_value = Offset(left=2, right=2)

    result = get_cut_indices(model_mock, torch.nn.Conv1d, [3, 3])
    assert isinstance(result, list)
    assert all(isinstance(x, tuple) and len(x) == 2 for x in result)

    with pytest.raises(NotImplementedError,
                       match="Padding handling not implemented*"):
        get_cut_indices(model_mock, None, [3, 3])


def make_mock_cebra_model():
    model = cebra.CEBRA(max_iterations=1, device="cpu")
    model.fit(torch.rand((5, 10)), torch.rand((5, 1)))
    model.pad_before_transform = False
    return model


def test_get_activations_model_basic(monkeypatch):
    model = make_mock_cebra_model()
    data = torch.rand((5, 10))

    monkeypatch.setattr(
        activations,
        "_attach_hooks",
        lambda *a, **kw: ({
            "test_layer": np.ones((5, 3))
        }, [], [3]),
    )
    print(type(model))
    result = get_activations_model(model=model,
                                   data=data,
                                   layer_type=torch.nn.Conv1d)
    assert isinstance(result, dict)
    assert "test_layer" in result
    assert result["test_layer"].shape == (5, 3)


@pytest.mark.parametrize(("architecture", "regularized", "layer_type"), [
    ("offset1-model", False, torch.nn.Linear),
    ("offset10-model", False, torch.nn.Conv1d),
    ("offset10-model", True, torch.nn.Conv1d),
])
def test_session_activations_match_embedding_and_feed_metrics(
        architecture, regularized, layer_type, make_sessions, fit_session_solver):
    train, train_labels = make_sessions((84, 96), seed=1)
    test, test_labels = make_sessions((530, 541), seed=2)
    solver = fit_session_solver(architecture, regularized, train, train_labels)
    expected = solver.transform(test,
                                test_labels,
                                session_id=1,
                                batch_size=None)
    layer_kwargs = dict(labels=test_labels,
                        session_id=1,
                        layer_type=layer_type)
    activations = lens.get_activations_model(solver, test, **layer_kwargs)
    assert len(activations) > 1
    with patch.object(solver, "transform",
                      partial(solver.transform, batch_size=None)):
        whole_session = lens.get_activations_model(solver, test,
                                                   **layer_kwargs)
    assert whole_session.keys() == activations.keys()
    for key, layer in activations.items():
        np.testing.assert_allclose(layer,
                                   whole_session[key],
                                   atol=1e-5,
                                   rtol=1e-5)
    assert all(layer.shape[1] == len(test[1])
               for layer in activations.values())
    np.testing.assert_allclose(list(activations.values())[-1].T,
                               expected.numpy(),
                               atol=1e-5,
                               rtol=1e-5)

    unpadded = lens.get_activations_model(solver,
                                          test,
                                          pad_before_transform=False,
                                          **layer_kwargs)
    unpadded_expected = solver.transform(test,
                                         test_labels,
                                         session_id=1,
                                         pad_before_transform=False)
    assert all(layer.shape[1] == len(unpadded_expected)
               for layer in unpadded.values())
    np.testing.assert_allclose(list(unpadded.values())[-1].T,
                               unpadded_expected.numpy(),
                               atol=1e-5,
                               rtol=1e-5)

    groups = lens.get_activations({"unified": [solver]}, test, **layer_kwargs)
    figure = lens.plot_embeddings(groups, labels=test_labels[1][:, 0].numpy())
    assert len(figure.axes) == len(activations)
    plt.close(figure)
    labels = np.arange(len(test[1])) % 2
    rdm = lens.RDM(test[1],
                   labels,
                   is_discrete_labels=True,
                   metric="euclidean")
    assert len(lens.compute_metric(groups,
                                   rdm)["unified"][0]) == len(activations)

    decoding = lens.Decoding(train,
                             train_labels,
                             test,
                             test_labels,
                             session_id=1,
                             layer_type=layer_type)
    output = decoding.compute(solver)[0]
    by_layer = decoding.compute(solver, output_only=False)
    assert list(by_layer) == list(range(1, len(activations) + 1))
    assert output.label_types == ["regression"]
    assert output.overall_score == pytest.approx(
        by_layer[len(activations)].overall_score)


def test_failed_transform_removes_hooks(make_sessions, fit_session_solver):
    data, labels = make_sessions((50, 55), seed=3)
    solver = fit_session_solver("offset10-model", False, data, labels)
    with pytest.raises(ValueError):
        lens.get_activations_model(solver,
                                   data,
                                   labels=labels[:1],
                                   session_id=1)
    assert all(not module._forward_hooks for module in solver.model.modules())
