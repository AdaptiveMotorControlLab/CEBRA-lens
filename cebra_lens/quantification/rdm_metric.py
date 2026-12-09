"""All the functions relative to the Representation Dissimilarity Matrix (RDM) calculation"""

from typing import Dict, List, Optional, Tuple, Union

import matplotlib
import numpy as np
import numpy.typing as npt
import torch
from scipy.linalg import block_diag
from scipy.spatial.distance import correlation, pdist, squareform

from cebra_lens import utils_plot

from .base import _BaseMetric
from .misc import _label_columns, bin_labels, label_types_of, sample_conditions


class RDM(_BaseMetric):
    """Compute the Representational Dissimilarity Matrix (RDM) for a given activation.

    The samples are grouped into conditions by their labels, see
    :func:`~cebra_lens.quantification.misc.bin_labels`, and the same number of samples is
    drawn from each condition. The matrix rows are ordered by condition.

    Attributes:
        data : torch.Tensor
            The data array of shape (num_samples, num_features).
        label : array-like
            One row per sample, one column per label (a 1D array is one label). Several
            columns define joint conditions, such as a position bin and a direction.
        label_types : str or list of str, optional
            ``"continuous"`` or ``"discrete"`` for each label column, or one type for all.
            Inferred by default, which reads integer-valued labels as discrete.
        num_bins : int or list, optional
            The number of equal-width bins of each continuous column.
        metric : str, optional
            The distance metric to use for computing the RDMs. 'correlation' or 'euclidean' are supported.
        samples_per_bin : int, optional
            The number of samples drawn from each condition, at most the size of the
            smallest one. Default is 200.
        seed : int, optional
            The seed of the draw.
    """

    def __init__(
        self,
        data: torch.Tensor,
        label,
        label_types: Optional[Union[str, List[str]]] = None,
        num_bins: Optional[Union[int, List[int]]] = None,
        metric: str = "correlation",
        samples_per_bin: int = 200,
        seed: int = 0,
    ):
        super().__init__()
        self.data = data
        self.label = _label_columns(label)
        self.label_types = label_types_of(self.label, label_types)
        self.metric = metric
        conditions, self.condition_names = bin_labels(
            self.label, self.label_types, num_bins
        )
        self.idxs = np.array(sample_conditions(conditions, samples_per_bin, seed))
        self.num_bins = len(self.condition_names)

    def output_information(self):
        """Outputs information about the RDM class initialization parameters.

        Examples
        --------
        Print the settings of an existing RDM analysis.

        .. code-block:: python

            rdm_metric.output_information()
        """
        print("RDM class initialized with the following parameters:")
        print(f"Label types: {self.label_types}")
        print(
            f"{self.num_bins} conditions of {self.idxs.shape[1]} samples each: "
            f"{self.condition_names}"
        )

    def _row_labels(self) -> np.ndarray:
        """The condition name of each matrix row."""
        return np.repeat(self.condition_names, self.idxs.shape[1])

    def _create_oracle_rdm(self):
        """Creates the Oracle RDM: 0 within a condition, 1 between conditions.

        Returns:
            npt.NDArray
                The Oracle RDM as a condensed distance vector.
        """
        num_sample = self.idxs.shape[1]
        num_bins = self.idxs.shape[0]
        one_class = np.ones((num_sample, num_sample))
        all_classes = [one_class for _ in range(num_bins)]
        block_rdm_sqform = 1 - block_diag(*all_classes)
        return squareform(block_rdm_sqform)

    def _compute_per_layer(
        self, layer_activation: npt.NDArray, bool_oracle: bool = False
    ) -> Tuple[npt.NDArray, float]:
        """Computes the RDM for a given layer's activation.

        Args:
            layer_activation : npt.NDArray
                A 2D numpy array representing the activation of neurons in a layer. The shape should be (num_neurons, num_samples) or (num_samples, num_neurons).

        Returns:
            Tuple[npt.NDArray, float]
                A tuple of the computed RDM as a squareform distance matrix and the similarity score between the computed RDM and the Oracle RDM, if applicable.
        """
        # Accept samples on either axis. The labels define the sample count.
        if layer_activation.shape[0] != len(self.label):
            layer_activation = layer_activation.T
        if layer_activation.shape[0] != len(self.label):
            raise ValueError("RDM requires one label per activation sample.")

        rdm = pdist(layer_activation[self.idxs.flatten(), :], metric=self.metric)
        if bool_oracle:
            oracle_rdm = self._create_oracle_rdm()
            comparison = 1 - correlation(oracle_rdm, rdm)
        else:
            comparison = None

        return squareform(rdm), comparison

    def compute(
        self,
        activations: List[Union[float, npt.NDArray]],
        bool_oracle: bool = False,
    ) -> List[Tuple[npt.NDArray, float]]:
        """Computes the RDMs (Representational Dissimilarity Matrices) for each layer's activations.

        Args:
            activations : List[Union[float, npt.NDArray]]
                List of 2D numpy arrays representing the activation of neurons per layer.

        Returns:
            List[Tuple[npt.NDArray, float]]:
                A list of tuples, where each tuple contains the computed RDM and the correlation score with the Oracle RDM (if applicable) for each layer of a model.

        Examples
        --------
        Compute a matrix for the final embedding of a capture that includes the input.

        .. code-block:: python

            from cebra_lens import RDM

            labels = captured.align(condition_labels)
            metric = RDM(captured.layers["input"], labels, label_types="discrete")
            matrix, oracle_score = metric.compute(captured.layers["embedding"])[0]
        """
        if isinstance(
            activations, (np.ndarray, torch.Tensor)
        ):  # if only one activation is passed instead of a list of arrays
            activations = [activations]

        return super().iterate_over_layers(
            activations, self._compute_per_layer, bool_oracle=bool_oracle
        )

    @property
    def __name__(self):
        return "rdm"

    def plot(
        self,
        rdms: Dict[str, List[npt.NDArray]],
        bool_oracle: bool = False,
        titles: List[str] = None,
        cmap: str = "viridis",
        figsize: tuple = None,
        ax: Optional[matplotlib.axes.Axes] = None,
    ) -> matplotlib.figure.Figure:
        """Plots the RDM analysis results. If `bool_oracle` is True, it plots the correlation of the RDMs with the Oracle RDM, else it plots the RDMs in the rdms dictionary.

        Args:
            rdms : Dict[str, List[npt.NDArray]]
                Dictionary where the key is the model category label (str), and the value is a list of npt.NDArray containing for all the models under that label the calculated RDMs.
            titles : List[str], optional
                List of title for the RDM plots, if it is different from ordered layers.
            cmap : str, optional
                The colormap to be used for the plot. Default is "viridis".
            figsize : tuple, optional
                The size of the figure for the plot. Default is None, which uses the default size.
            ax : Optional[matplotlib.axes.Axes], optional
                The axes on which to plot the RDMs. If None, a new figure and axes will be created. Default is None.

        Returns:
            matplotlib.figure.Figure
                The figure containing the plotted RDMs.

        Examples
        --------
        Plot a grouped result computed with the same RDM instance.

        .. code-block:: python

            rdm_metric.plot({"trained": [layer_rdms]})
        """
        if bool_oracle:
            return utils_plot.plot_rdm_correlation(rdms)
        else:
            return utils_plot.plot_rdm_all(
                rdms=rdms,
                labels=self._row_labels(),
                titles=titles,
                metric=self.metric,
                cmap=cmap,
                figsize=figsize,
                ax=ax,
            )
