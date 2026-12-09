from typing import Dict, List, NamedTuple, Optional, Tuple, Type, Union

import cebra
import matplotlib
import numpy as np
import numpy.typing as npt
import torch
import torch as pt
import torch.nn as nn
from sklearn.metrics import (accuracy_score, make_scorer, mean_absolute_error,
                             r2_score)
from sklearn.model_selection import GridSearchCV
from sklearn.utils.multiclass import type_of_target

from cebra_lens import utils_plot, utils_wrapper

from ..activations import get_activations_model
from ..utils_allen import decoding_frames
from ..utils_hpc import decoding_pos_dir
from .base import _BaseMetric

#NOTE(eloise): resampling, subsampling and supervised model architecture is still not supported
#              checked via '''supported_model_architectures()''' function.

class DecodeResult(NamedTuple):
    overall_score: float
    per_label_error: List[float]
    per_label_score: List[float]
    label_types: List[str] # for each label either regression or classification

def decoding(
    embedding_train: pt.tensor,
    embedding_test: pt.tensor,
    train_label: npt.NDArray,
    test_label: npt.NDArray,
) -> DecodeResult:
    """Decode embeddings with a KNN hyperparameter search for each label.

    The search scores continuous labels using R² and discrete labels using
    classification accuracy.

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

    Returns
    -------
    DecodeResult
        Contains the overall score (R² for all-regression targets, accuracy
        for all-classification targets, or None for mixed targets), per-label
        errors (mean absolute error or one minus accuracy), per-label scores,
        and the task type for each label.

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
    # type_of_target check if each label is continuous (float) or discrete (int) and may return:
    #  - "continuous"             → 1D float array (single‐output regression)
    #  - "continuous‑multioutput" → 2D float array (multi‑output regression)
    #  - "binary"/"multiclass"    → 1D int array (classification)
    # Since we immediately split into 1D columns, we only ever see "continuous" vs classification types

    raw_types  = [type_of_target(train_label[:, i]) for i in range(num_labels)]
    label_types = [
        "regression"     if t == "continuous" else
        "classification" # covers "binary"/"multiclass"/etc.
        for t in raw_types
    ]
    is_reg      = [mode == "regression" for mode in label_types]

    # for each label find another K
    candidates = np.arange(1, 11)**2
    param_grid = {
        "n_neighbors": candidates[candidates <= len(train_label) // 2]
    }

    predictions, test_labels_err, test_labels_score = [], [], []
    for i in range(num_labels):
        train_label_i = train_label[:, i]
        test_label_i  = test_label[:, i]

        if not is_reg[i]:
            # Cast discrete (binary/multiclass) labels to int64 so KNNDecoder runs classification
            train_label_i = train_label_i.astype(np.int64)
            test_label_i  = test_label_i.astype(np.int64)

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

        predictions.append(pred_label)
        if is_reg[i]:
            test_labels_err.append(mean_absolute_error(test_label_i, pred_label))
            test_labels_score.append(r2_score(test_label_i, pred_label))
        else:
            # Class labels are categorical, so “prediction – true_label” has no meaningful numeric distance.
            # Instead, use misclassification rate (1 – accuracy) as the error for classification tasks.
            acc = accuracy_score(test_label_i, pred_label)
            test_labels_err.append(1.0 - acc)
            test_labels_score.append(acc)

    predictions = np.stack(np.array(predictions), axis=1)
    # only compute a global score if all labels use the same mode;
    # if regression + classification labels are mixed, overall score will be None
    if all(is_reg):
        test_score = r2_score(test_label, predictions)
    elif not any(is_reg):
        test_score = accuracy_score(test_label.ravel(), predictions.ravel())
    else:
        test_score = None

    return DecodeResult(
        overall_score=test_score,
        per_label_error=test_labels_err,
        per_label_score=test_labels_score,
        label_types=label_types,
    )


def _as_numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(
        value) else np.asarray(value)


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
        dataset_label : str, optional
            The type of dataset being used for decoding.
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
        dataset_label: str = None,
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
        self.dataset_label = dataset_label
        self.layer_type = layer_type
        self.train_alignment_labels = (train_label if train_alignment_labels
                                       is None else train_alignment_labels)
        self.test_alignment_labels = (test_label if test_alignment_labels
                                      is None else test_alignment_labels)

    def output_information(self):
        """Print the settings of an existing decoding analysis.

        Examples
        --------
        .. code-block:: python

            decoder.output_information()
        """
        print(
            "The decoding analysis initialized with the following parameters:")
        print(f"Session ID: {self.session_id}")
        print(f"Dataset label: {self.dataset_label}")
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
            "output_only parameter set to True or False.")

    def _decode(
        self,
        embedding_train: npt.NDArray,
        train_label: npt.NDArray,
        embedding_test: npt.NDArray,
        test_label: npt.NDArray,
        dataset_label: str = None,
    ) -> Union[DecodeResult, np.ndarray]:
        """Decode a model by choosing the appropriate function base on the dataset.
        
        Args: 
            embedding_train : npt.NDArray
                The part of the output embedding to use as training for the decoding.
            train_label : npt.NDArray
                The true labels corresponding to the training data.
            embedding_test : npt.NDArray
                The part of the output embedding to use as testing for the decoding.
            test_label : npt.NDArray
                The true labels corresponding to the validation data.
            dataset_label : str, optional
                The type of dataset being used for decoding.

        Returns:
            npt.NDArray
                Array containing the decoding results based on the given embeddings and labels. Has different structure depending on the dataset used: e.g. 1D array of structure test_score, pos_test_err, pos_test_score for HPC dataset, or test_score, test_err, test_acc for Allen visual dataset.

        """
        train_label, test_label = _as_numpy(train_label), _as_numpy(test_label)
        embedding_train = _as_numpy(embedding_train)
        embedding_test = _as_numpy(embedding_test)
        if embedding_train.shape[0] != len(
                train_label) == embedding_train.shape[1]:
            embedding_train = embedding_train.T
        if embedding_test.shape[0] != len(
                test_label) == embedding_test.shape[1]:
            embedding_test = embedding_test.T
        if len(embedding_train) != len(train_label) or len(
                embedding_test) != len(test_label):
            raise ValueError(
                "Decoding requires one target row per embedding row.")

        if dataset_label == "visual":
            results = decoding_frames(
                embedding_train=embedding_train,
                train_label=train_label,
                embedding_test=embedding_test,
                test_label=test_label,
            )
        elif dataset_label == "HPC":
            results = decoding_pos_dir(
                embedding_train=embedding_train,
                embedding_test=embedding_test,
                train_label=train_label,
                test_label=test_label,
            )
        else:
            results: DecodeResult = decoding(
                embedding_train=embedding_train,
                embedding_test=embedding_test,
                train_label=train_label,
                test_label=test_label,
            )
        return results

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
                raise ValueError(
                    "Unified decoding requires a reference session_id.")
            train_labels = train_labels[self.session_id]
            test_labels = test_labels[self.session_id]

        def decode_pair(train, test):
            return self._decode(train, train_labels, test, test_labels,
                                self.dataset_label)

        if output_only:
            train = utils_wrapper.transform(model,
                                            self.train_data,
                                            self.train_alignment_labels,
                                            session_id=self.session_id)
            test = utils_wrapper.transform(model,
                                           self.test_data,
                                           self.test_alignment_labels,
                                           session_id=self.session_id)
            if unified and (len(train) != len(train_labels)
                            or len(test) != len(test_labels)):
                raise ValueError(
                    "Unified decoding requires one target row per embedding row. "
                    "Use a sample-preserving encoder and padded inference.")
            return {0: decode_pair(train, test)}

        train = get_activations_model(model,
                                      self.train_data,
                                      labels=self.train_alignment_labels,
                                      session_id=self.session_id,
                                      layer_type=self.layer_type)
        test = get_activations_model(model,
                                     self.test_data,
                                     labels=self.test_alignment_labels,
                                     session_id=self.session_id,
                                     layer_type=self.layer_type)
        results = {} if unified else {
            0: decode_pair(self.train_data, self.test_data)
        }
        for index, (key, layer) in enumerate(train.items(), start=1):
            results[index] = (decode_pair(layer.T, test[key].T)
                              if unified else decode_pair(layer, test[key]))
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
        label: int = None,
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
                The label to plot. This is relevant only if the dataset label is not specified.
            figsize : tuple, optional
                The size of the figure to plot. Default is (15, 5).
            palette : str, optional
                The color palette to use for the plot. Default is "hls".
            plot_error : bool, optional
                Whether to plot the error score. Default is False, meaning the R^2 score will be plotted. This is relevant only if the dataset label is not specified.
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

        if self.dataset_label is None:
            if label is None:
                raise ValueError(
                    "If dataset_label is not specified, label must be provided to plot ",
                    "the decoding scores for specified label.",
                )

        num_models = len(results_dict)

        # pick the first model's results and count its layers
        #first_model_results = next(iter(results_dict.values())).tolist()
        first_model_results = next(iter(results_dict.values()))
        first_run: Dict[int, DecodeResult] = first_model_results[0]
        num_layers = len(first_run)

        if num_models == 1 and num_layers == 1:
            # single-model & single-layer
            return utils_plot.plot_decoding(
                results_dict,
                palette,
                self.dataset_label,
                label,
                plot_error,
                ax,
            )

        else:
            # multiple layers or multiple models
            return utils_plot.plot_layer_decoding(
                results_dict,
                title,
                self.dataset_label,
                label,
                plot_error=plot_error,
                figsize=figsize,
            )
