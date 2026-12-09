from unittest.mock import patch
from cebra_lens.quantification.decoder import decoding, Decoding, DecodeResult

import numpy as np
import pytest
from sklearn.base import BaseEstimator
import torch

import cebra_lens
from cebra_lens import utils_wrapper


class DummyKNNDecoder(BaseEstimator):
    def __init__(self, n_neighbors=5, metric="cosine"):
        self.n_neighbors = n_neighbors
        self.metric = metric

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X))


@pytest.fixture
def embeddings_labels():
    emb_train = torch.randn((1000, 32))
    emb_test = torch.randn((200, 32))
    train_label = np.random.rand(1000, 2)
    test_label = np.random.rand(200, 2)
    return emb_train, emb_test, train_label, test_label


def test_decoding_function(embeddings_labels):
    emb_train, emb_test, train_label, test_label = embeddings_labels

    with patch("cebra.KNNDecoder", return_value=DummyKNNDecoder()):
        # decoding() now returns a DecodeResult namedtuple:
        dr = decoding(emb_train, emb_test, train_label, test_label)
        # unpack fields rather than expecting three separate return values
        score = dr.overall_score
        medians = dr.per_label_error
        r2s = dr.per_label_score

        assert isinstance(score, float)
        assert len(medians) == train_label.shape[1]
        assert len(r2s) == train_label.shape[1]


def test_decoding_reports_median_error_and_predictions():
    rng = np.random.default_rng(0)
    emb_train, emb_test = rng.normal(size=(200, 4)), rng.normal(size=(50, 4))
    train_label, test_label = rng.normal(size=(200, 1)), rng.normal(size=(50, 1))

    result = decoding(emb_train, emb_test, train_label, test_label)

    assert result.predictions.shape == (50, 1)
    assert result.per_label_error[0] == pytest.approx(
        np.median(np.abs(result.predictions[:, 0] - test_label[:, 0]))
    )


def test_label_types_override_the_inferred_type():
    rng = np.random.default_rng(0)
    emb_train, emb_test = rng.normal(size=(300, 4)), rng.normal(size=(60, 4))
    frames_train, frames_test = np.arange(300) % 30, np.arange(60) % 30

    inferred = decoding(emb_train, emb_test, frames_train, frames_test)
    forced = decoding(
        emb_train, emb_test, frames_train, frames_test, label_types="continuous"
    )

    assert inferred.label_types == [
        "classification"
    ]  # integer frames look like classes
    assert forced.label_types == ["regression"]
    with pytest.raises(ValueError, match="label_types"):
        decoding(emb_train, emb_test, frames_train, frames_test, label_types=["frames"])
    with pytest.raises(ValueError, match="label_types"):
        decoding(
            emb_train,
            emb_test,
            frames_train,
            frames_test,
            label_types=["continuous", "continuous"],
        )


def test_string_classes_are_decoded_and_returned_as_strings():
    rng = np.random.default_rng(0)
    classes = np.where(np.arange(260) % 2, "1.1", "1.2")
    emb = rng.normal(size=(260, 3)) + (classes == "1.1")[:, None] * 3

    result = decoding(emb[:200], emb[200:], classes[:200], classes[200:])

    assert result.label_types == ["classification"]
    assert set(result.predictions[:, 0]) == {"1.1", "1.2"}
    assert result.overall_score > 0.8


def test_mixed_predictions_preserve_numeric_values():
    rng = np.random.default_rng(0)
    embedding = rng.normal(size=(260, 4))
    side = np.where(embedding[:, 0] > 0, "left", "right")
    labels = np.column_stack((side, embedding[:, 1]))

    result = decoding(
        embedding[:200],
        embedding[200:],
        labels[:200],
        labels[200:],
        label_types=["discrete", "continuous"],
    )

    assert result.label_types == ["classification", "regression"]
    assert result.predictions.dtype == object
    assert set(result.predictions[:, 0]) == {"left", "right"}
    custom_error = np.median(np.abs(result.predictions[:, 1] - embedding[200:, 1]))
    assert custom_error == pytest.approx(result.per_label_error[1])


def test_decoding_class_output_only_true(make_cebra_estimator):
    model = make_cebra_estimator(100)
    decoding_class = Decoding(
        train_data=torch.rand((300, 100)),
        train_label=np.random.rand(300, 1),
        test_data=torch.rand((100, 100)),
        test_label=np.random.rand(100, 1),
    )
    results = decoding_class.compute(model, output_only=True)
    assert isinstance(results, dict)
    assert 0 in results


@patch("cebra_lens.activations.get_activations_model")
def test_decoding_class_output_only_false(mock_get_act, make_cebra_estimator):
    model = make_cebra_estimator(1000)
    mock_get_act.side_effect = lambda **kwargs: {
        "layer1": np.random.rand(1000, 1000),
        "layer2": np.random.rand(1000, 1000),
    }

    decoding_class = Decoding(
        train_data=torch.rand((1000, 1000)),
        train_label=np.random.rand(1000, 1),
        test_data=torch.rand((1000, 1000)),
        test_label=np.random.rand(1000, 1),
    )

    results = decoding_class.compute(model, output_only=False)
    assert isinstance(results, dict)
    assert len(results) == 2  # only 2 Conv1d layer in the mock model

    decoding_class.layer_type = None
    with pytest.raises(NotImplementedError, match="Padding handling not implemented*"):
        decoding_class.compute(model, output_only=False)

    decoding_class.layer_type = torch.nn.Linear
    with pytest.raises(NotImplementedError, match="Padding handling not implemented*"):
        decoding_class.compute(model, output_only=False)


@patch("cebra_lens.utils_plot.plot_decoding")
@patch("cebra_lens.utils_plot.plot_layer_decoding")
def test_decoder_plot(mock_layer_plot, mock_decoding_plot):
    dec = Decoding(
        train_data=torch.rand((10, 10)),
        train_label=np.random.rand(10, 1),
        test_data=torch.rand((10, 10)),
        test_label=np.random.rand(10, 1),
    )

    # single-model, single-layer → should call plot_decoding
    dummy_result = {
        "modelA": [
            {
                0: DecodeResult(
                    overall_score=0.9,
                    per_label_error=[0.1],
                    per_label_score=[0.8],
                    label_types=["regression"],
                )
            }
        ]
    }
    dec.plot(dummy_result, label=0)
    assert mock_decoding_plot.called

    # multiple models → plot_layer_decoding
    dummy_result = {
        "modelA": [{0: DecodeResult(0.9, [0.1], [0.8], ["regression"])}],
        "modelB": [{0: DecodeResult(0.85, [0.15], [0.75], ["regression"])}],
    }
    dec.plot(dummy_result, label=0)
    assert mock_layer_plot.called


def test_transform_with_binary_alignment_and_decoding_targets(
    make_sessions, initialize_session_solver
):
    data, labels = make_sessions((50, 55), seed=4)
    solver = initialize_session_solver("offset1-model", False, data, labels)
    binary = [(label[:, 0] > 0.5).long() for label in labels]
    alignment = [
        torch.nn.functional.one_hot(label, num_classes=2).float() for label in binary
    ]
    output = utils_wrapper.transform(solver, data, alignment, session_id=1)
    assert output.shape == (55, 4)
    solver.aligned_inputs.reset_mock()
    result = Decoding(
        data,
        binary,
        data,
        binary,
        session_id=1,
        train_alignment_labels=alignment,
        test_alignment_labels=alignment,
    ).compute(solver)[0]
    assert solver.aligned_inputs.call_count == 2
    for call in solver.aligned_inputs.call_args_list:
        inputs, labels, session_id = call.args
        assert inputs is data
        assert labels is alignment
        assert session_id == 1
    assert result.label_types == ["classification"]
