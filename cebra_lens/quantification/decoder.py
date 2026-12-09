from typing import Dict, List, NamedTuple, Optional, Tuple, Type, Union

import cebra
import matplotlib
import numpy as np
import numpy.typing as npt
import torch
import torch as pt
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    make_scorer,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV

from cebra_lens import utils_plot, utils_wrapper

from ..activations import get_activations_model
from .base import _BaseMetric
from .misc import label_types_of

# NOTE(eloise): resampling, subsampling and supervised model architecture is still not supported
#              checked via '''supported_model_architectures()''' function.


class DecodeResult(NamedTuple):
    overall_score: float
    per_label_error: List[float]
    per_label_score: List[float]
    label_types: List[str]  # for each label either regression or classification
    predictions: Optional[npt.NDArray] = None  # (n_test, n_labels), for custom scores


def decoding(
    embedding_train: pt.tensor,
    embedding_test: pt.tensor,
    train_label: npt.NDArray,
    test_label: npt.NDArray,
    label_types: Optional[Union[str, List[str]]] = None,
) -> DecodeResult:
    """Decode embeddings with a KNN hyperparameter search for each label.

    Each column of the labels is one target. The search scores regression
    targets using R² and classification targets using accuracy.

    Parameters
    ----------
    embedding_train : torch.Tensor
        Embeddings used to train the decoder.
    embedding_test : torch.Tensor
        Embeddings used to evaluate the decoder.
    train_label : numpy.ndarray
        Labels corresponding to the training embeddings.
    test_label : numpy.ndarray
        Labels corresponding to the test embeddings.
    label_types : str or list of str, optional
        ``"continuous"`` (decoded by regression) or ``"discrete"`` (decoded by
        classification) for each label column, or one type for all. Inferred by
        default, which reads any integer-valued column, such as frame indices,
        as discrete, so pass ``"continuous"`` for those.

    Returns
    -------
    DecodeResult
        Contains the overall score (R² for all-regression targets, accuracy
        for all-classification targets, or None for mixed targets), per-label
        errors (median absolute error or one minus accuracy), per-label scores,
        the task of each label (``"regression"`` or ``"classification"``), and
        the test predictions. Predictions with heterogeneous column types use
        an object array to preserve the values in each column.

    Examples
    --------
    Evaluate how well embeddings predict a continuous target on held-out data.

    .. code-block:: python

        from cebra_lens import decoding

        result = decoding(train_capture.layers["embedding"],
                          test_capture.layers["embedding"],
                          train_capture.align(train_targets),
                          test_capture.align(test_targets))
        score = result.per_label_score[0]
    """
    train_label = _as_numpy(train_label)
    test_label = _as_numpy(test_label)
    if train_label.ndim == 1:
        train_label = train_label[:, None]
    if test_label.ndim == 1:
        test_label = test_label[:, None]
    num_labels = train_label.shape[1]
    # A continuous label is decoded by regression, a discrete one by classification.
    is_reg = [t == "continuous" for t in label_types_of(train_label, label_types)]
    label_types = ["regression" if reg else "classification" for reg in is_reg]

    # for each label find another K
    candidates = np.arange(1, 11) ** 2
    param_grid = {"n_neighbors": candidates[candidates <= len(train_label) // 2]}

    predictions, targets, coded = [], [], []
    test_labels_err, test_labels_score = [], []
    for i in range(num_labels):
        train_label_i = train_label[:, i]
        test_label_i = test_label[:, i]

        if is_reg[i]:
            train_label_i = train_label_i.astype(float)
            test_label_i = test_label_i.astype(float)
        else:
            # Class indices, so KNNDecoder classifies any labels, strings included.
            classes, codes = np.unique(
                np.concatenate([train_label_i, test_label_i]), return_inverse=True
            )
            codes = np.ravel(codes).astype(np.int64)
            train_label_i, test_label_i = (
                codes[: len(train_label)],
                codes[len(train_label) :],
            )

        # Choose scorer based on regression vs. classification
        scorer = make_scorer(r2_score) if is_reg[i] else make_scorer(accuracy_score)

        gs = GridSearchCV(
            cebra.KNNDecoder(metric="cosine"),
            param_grid=param_grid,
            scoring=scorer,
            cv=2,
        )

        gs.fit(embedding_train, train_label_i)
        pred_label = gs.best_estimator_.predict(embedding_test)

        targets.append(test_label_i)
        coded.append(pred_label)
        predictions.append(pred_label if is_reg[i] else classes[pred_label])
        if is_reg[i]:
            test_labels_err.append(median_absolute_error(test_label_i, pred_label))
            test_labels_score.append(r2_score(test_label_i, pred_label))
        else:
            # Class labels are categorical, so “prediction – true_label” has no meaningful numeric distance.
            # Instead, use misclassification rate (1 – accuracy) as the error for classification tasks.
            acc = accuracy_score(test_label_i, pred_label)
            test_labels_err.append(1.0 - acc)
            test_labels_score.append(acc)

    if len({column.dtype.kind for column in predictions}) > 1:
        predictions = [column.astype(object) for column in predictions]
    predictions = np.column_stack(predictions)
    # only compute a global score if all labels use the same mode;
    # if regression + classification labels are mixed, overall score will be None
    if all(is_reg):
        test_score = r2_score(np.column_stack(targets), np.column_stack(coded))
    elif not any(is_reg):
        test_score = accuracy_score(np.concatenate(targets), np.concatenate(coded))
    else:
        test_score = None

    return DecodeResult(
        overall_score=test_score,
        per_label_error=test_labels_err,
        per_label_score=test_labels_score,
        label_types=label_types,
        predictions=predictions,
    )


def _as_numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


class Decoding(_BaseMetric):
    """
    Decoding class for decoding neural data by layer using a given CEBRA model.

    Attributes:
        train_data : torch.Tensor
            The training data used for model transformation.
        train_label : npt.NDArray
            Training targets. For unified solvers, pass one array per session.
        test_data : torch.Tensor
            The validation data used for testing the model.
        test_label : npt.NDArray
            Test targets. For unified solvers, pass one array per session.
        session_id : int, optional
            The session ID for multi-session models. For single-session no need to input it.
        label_types : str or list of str, optional
            ``"continuous"`` or ``"discrete"`` for each label column, see :func:`decoding`.
        layer_type : Type[nn.Module]
            The type of layer to extract activations from. Defaults to None, meaning activations will be extracted from all layers.
        train_alignment_labels, test_alignment_labels : list of arrays, optional
            Auxiliary variables used by unified solvers to align sessions before decoding.
            Defaults to the corresponding decoding labels. Supply separate alignment
            variables when evaluating prediction of targets unavailable at inference.
    """

    def __init__(
        self,
        train_data: torch.Tensor,
        train_label: npt.NDArray,
        test_data: torch.Tensor,
        test_label: npt.NDArray,
        session_id: int = 0,
        label_types: Optional[Union[str, List[str]]] = None,
        layer_type: Optional[Type[nn.Module]] = nn.Conv1d,
        *,
        train_alignment_labels=None,
        test_alignment_labels=None,
    ):

        self.train_label = train_label
        self.train_data = train_data
        self.test_label = test_label
        self.test_data = test_data
        self.session_id = session_id
        self.label_types = label_types
        self.layer_type = layer_type
        self.train_alignment_labels = (
            train_label if train_alignment_labels is None else train_alignment_labels
        )
        self.test_alignment_labels = (
            test_label if test_alignment_labels is None else test_alignment_labels
        )

    def output_information(self):
        """Print the settings of an existing decoding analysis.

        Examples
        --------
        .. code-block:: python

            decoder.output_information()
        """
        print("The decoding analysis initialized with the following parameters:")
        print(f"Session ID: {self.session_id}")
        print(f"Label types: {self.label_types or 'inferred'}")
        print(f"Layer type: {self.layer_type}")
        # print(f"Output only: {self.output_only}")
        # if self.output_only:
        #    print(
        #        "The decoding analysis will only compute the decoding scores for the output embeddings of the model and plot them."
        #    )
        # else:
        #     print(
        #         "The decoding analysis will compute the decoding scores for the activations of the model and plot them across layers."
        #     )
        print(
            "If you want to change the parameters, please re-initialize the class with the new parameters ",
            "or if you want to change the output_only parameter, call the compute_metric function with the ",
            "output_only parameter set to True or False.",
        )

    def _decode(
        self,
        embedding_train: npt.NDArray,
        train_label: npt.NDArray,
        embedding_test: npt.NDArray,
        test_label: npt.NDArray,
    ) -> DecodeResult:
        """Decode one pair of train and test embeddings with :func:`decoding`, transposing
        embeddings stored as (features, samples)."""
        train_label, test_label = _as_numpy(train_label), _as_numpy(test_label)
        embedding_train = _as_numpy(embedding_train)
        embedding_test = _as_numpy(embedding_test)
        if embedding_train.shape[0] != len(train_label) == embedding_train.shape[1]:
            embedding_train = embedding_train.T
        if embedding_test.shape[0] != len(test_label) == embedding_test.shape[1]:
            embedding_test = embedding_test.T
        if len(embedding_train) != len(train_label) or len(embedding_test) != len(
            test_label
        ):
            raise ValueError("Decoding requires one target row per embedding row.")
        return decoding(
            embedding_train=embedding_train,
            embedding_test=embedding_test,
            train_label=train_label,
            test_label=test_label,
            label_types=self.label_types,
        )

    def compute(
        self,
        model: cebra.integrations.sklearn.cebra.CEBRA,
        output_only: bool = True,
    ) -> Dict[int, DecodeResult]:
        """Decode neural data by layer using a given CEBRA model.

        Args:
            model : CEBRA estimator or solver
                The fitted model used to transform the data.
            output_only: bool
                A bool which defines whether to calculation decoding scores for the activations layers of a model, or for the
                embeddings of the model. Default: True.

        Returns:
            Dict[int, DecodeResult]
                Mapping from layer index (0=input/baseline, 1…N=layers) to its decoding result.

        Examples
        --------
        Evaluate an existing decoder configuration on the layers of a fitted model.

        .. code-block:: python

            layer_scores = decoder.compute(fitted_model, output_only=False)
        """
        unified = utils_wrapper._is_unified(model)
        train_labels, test_labels = self.train_label, self.test_label
        if unified:
            if self.session_id is None:
                raise ValueError("Unified decoding requires a reference session_id.")
            train_labels = train_labels[self.session_id]
            test_labels = test_labels[self.session_id]

        def decode_pair(train, test):
            return self._decode(train, train_labels, test, test_labels)

        if output_only:
            train = utils_wrapper.transform(
                model,
                self.train_data,
                self.train_alignment_labels,
                session_id=self.session_id,
            )
            test = utils_wrapper.transform(
                model,
                self.test_data,
                self.test_alignment_labels,
                session_id=self.session_id,
            )
            if unified and (
                len(train) != len(train_labels) or len(test) != len(test_labels)
            ):
                raise ValueError(
                    "Unified decoding requires one target row per embedding row. "
                    "Use a sample-preserving encoder and padded inference."
                )
            return {0: decode_pair(train, test)}

        train = get_activations_model(
            model,
            self.train_data,
            labels=self.train_alignment_labels,
            session_id=self.session_id,
            layer_type=self.layer_type,
        )
        test = get_activations_model(
            model,
            self.test_data,
            labels=self.test_alignment_labels,
            session_id=self.session_id,
            layer_type=self.layer_type,
        )
        results = {} if unified else {0: decode_pair(self.train_data, self.test_data)}
        for index, (key, layer) in enumerate(train.items(), start=1):
            results[index] = (
                decode_pair(layer.T, test[key].T)
                if unified
                else decode_pair(layer, test[key])
            )
        return results

    @property
    def __name__(self):
        return "decode_by_layer"

    # TODO(celia): check that doesn't break anything to remove it
    # def set_output_only(self, output_only: bool) -> None:
    #     """
    #     Set the output_only parameter to True or False. If True, it will compute the decoding scores for the output embeddings of the model, otherwise it will compute the decoding scores for the activations of the model.

    #     Parameters:
    #     ----------
    #     output_only : bool
    #         If True, it will compute the decoding scores for the output embeddings of the model, otherwise it will compute the decoding scores for the activations of the model.
    #     """
    #     self.output_only = output_only

    def plot(
        self,
        results_dict: Dict[str, Dict[int, DecodeResult]],
        title: str = "Decoding by layer",
        label: int = 0,
        figsize: tuple = (15, 5),
        palette: str = "hls",
        plot_error: bool = False,
        ax: Optional[matplotlib.axes.Axes] = None,
    ) -> matplotlib.axes.Axes:
        """Plot the decoding score of the output embeddings or the decoding scores of the activations across layers of models.If set to output_only=True, it will plot the decoding scores of the output embeddings, otherwise it will plot the decoding scores of the activations across layers.

        Args:
            results_dict : Dict[str, Dict[int, Tuple[np.float64, list, list]]]
                Dictionary containing the decoding results for each model and layer.
            title : str, optional
                The title of the plot. Default is "Decoding by layer".
            label : int, optional
                The index of the label column to plot. Default is 0.
            figsize : tuple, optional
                The size of the figure to plot. Default is (15, 5).
            palette : str, optional
                The color palette to use for the plot. Default is "hls".
            plot_error : bool, optional
                Whether to plot the error. Default is False, meaning the score (R² or accuracy) will be plotted.
            ax : Optional[matplotlib.axes.Axes], optional
                The axes to plot on. If None, a new figure and axes will be created. Default is None.

        Returns:
            matplotlib.axes.Axes
                The axes containing the plot. If ax is provided, it will return the same ax with the plot, otherwise it will create a new figure and return the ax.

        Examples
        --------
        Plot layer scores from one group of fitted models.

        .. code-block:: python

            decoder.plot({"trained": [layer_scores]}, label=0)
        """

        num_models = len(results_dict)

        # pick the first model's results and count its layers
        # first_model_results = next(iter(results_dict.values())).tolist()
        first_model_results = next(iter(results_dict.values()))
        first_run: Dict[int, DecodeResult] = first_model_results[0]
        num_layers = len(first_run)

        if num_models == 1 and num_layers == 1:
            # single-model & single-layer
            return utils_plot.plot_decoding(
                results_dict,
                palette,
                label,
                plot_error,
                ax,
            )

        else:
            # multiple layers or multiple models
            return utils_plot.plot_layer_decoding(
                results_dict,
                title,
                label,
                plot_error=plot_error,
                figsize=figsize,
            )
