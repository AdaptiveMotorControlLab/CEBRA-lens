"""
All relevant functions for Centered Kernel Alignment (CKA) analysis.

CKA computation was taken from https://github.com/amathislab/DeepDraw

"""

from typing import Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import numpy.typing as npt
from tqdm import tqdm

from cebra_lens import utils_plot

from .base import _BaseMetric


class CKA(_BaseMetric):
    """Compute the Centered Kernel Alignment (CKA) between two sets of model types.

    Attributes:
        comparisons : List[Tuple[str,str]]
            A List of tuple containing two strings representing the model group names to be compared.
            For example, [('single_UT', 'single_TR'), ('multi_TR', 'single_TR')].
    """

    def __init__(self, comparisons: Optional[List[Tuple[str, str]]] = None):
        """Set up optional model groups for batch comparisons."""
        comparisons = [] if comparisons is None else comparisons

        for comparison in comparisons:
            if not isinstance(comparison, tuple):
                raise ValueError(
                    f"A comparison must be a tuple. Comparison is of type: {type(comparison)}."
                )
        self.comparisons = comparisons

    def center_gram(self,
                    gram: npt.NDArray,
                    unbiased: bool = False) -> npt.NDArray:
        """Center a symmetric Gram matrix.

        This is equvialent to centering the (possibly infinite-dimensional) features
        induced by the kernel before computing the Gram matrix.

        Args:
            gram : npt.NDArray
                A num_examples x num_examples symmetric matrix.
            unbiased : bool
                Whether to adjust the Gram matrix in order to compute an unbiased
                estimate of HSIC. Note that this estimator may be negative.

        Returns:
            A symmetric matrix with centered columns and rows.

        Examples
        --------
        Center a Gram matrix before comparing it to another.

        .. code-block:: python

            import numpy as np
            from cebra_lens import CKA

            centered = CKA().center_gram(np.eye(4))
        """
        if not np.allclose(gram, gram.T, rtol=1e-03, atol=0.004):
            raise ValueError("Input must be a symmetric matrix.")
        gram = gram.copy()

        if unbiased:
            # This formulation of the U-statistic, from Szekely, G. J., & Rizzo, M.
            # L. (2014). Partial distance correlation with methods for dissimilarities.
            # The Annals of Statistics, 42(6), 2382-2412, seems to be more numerically
            # stable than the alternative from Song et al. (2007).
            n = gram.shape[0]
            np.fill_diagonal(gram, 0)
            means = np.sum(gram, 0, dtype=np.float64) / (n - 2)
            means -= np.sum(means) / (2 * (n - 1))
            gram -= means[:, None]
            gram -= means[None, :]
            np.fill_diagonal(gram, 0)
        else:
            means = np.mean(gram, 0, dtype=np.float64)
            means -= np.mean(means) / 2
            gram -= means[:, None]
            gram -= means[None, :]

        return gram

    def cka(self,
            gram_x: npt.NDArray,
            gram_y: npt.NDArray,
            debiased: bool = False) -> np.float64:
        """Compute CKA.

        Args:
            gram_x : npt.NDArray
                A num_examples x num_examples Gram matrix.
            gram_y : npt.NDArray
                A num_examples x num_examples Gram matrix.
            debiased : bool
                Use unbiased estimator of HSIC. CKA may still be biased.

        Returns:
            The value of CKA between X and Y.

        Examples
        --------
        Use precomputed linear kernels to compare two representations.

        .. code-block:: python

            from cebra_lens import CKA

            metric = CKA()
            score = metric.cka(metric.gram_linear(layer_a), metric.gram_linear(layer_b))
        """
        gram_x = self.center_gram(gram_x, unbiased=debiased)
        gram_y = self.center_gram(gram_y, unbiased=debiased)

        # Note: To obtain HSIC, this should be divided by (n-1)**2 (biased variant) or
        # n*(n-3) (unbiased variant), but this cancels for CKA.
        scaled_hsic = gram_x.ravel().dot(gram_y.ravel())

        normalization_x = np.linalg.norm(gram_x)
        normalization_y = np.linalg.norm(gram_y)
        return scaled_hsic / (normalization_x * normalization_y)

    def gram_linear(self, x: npt.NDArray) -> npt.NDArray:
        """Compute Gram (kernel) matrix for a linear kernel.

        Args:
            x : npt.NDArray
                A num_examples x num_features matrix of features.

        Returns:
            A num_examples x num_examples Gram matrix of examples.

        Examples
        --------
        Build a kernel with one row and column per sample.

        .. code-block:: python

            import numpy as np
            from cebra_lens import CKA

            features = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
            gram = CKA().gram_linear(features)
        """

        return x.dot(x.T)

    def compare(self, x: npt.NDArray, y: npt.NDArray) -> np.float64:
        """Compare two (samples, features) arrays using linear CKA.

        Rows must describe the same samples in the same order. The feature
        counts may differ. CKA is undefined for a constant representation.

        Examples
        --------
        Compare two layers evaluated on identical samples.

        .. code-block:: python

            from cebra_lens import CKA

            score = CKA().compare(capture_a.layers["embedding"],
                                  capture_b.layers["embedding"])
        """
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        if x.ndim != 2 or y.ndim != 2:
            raise ValueError("CKA expects two (samples, features) arrays.")
        if len(x) != len(y) or len(x) < 2:
            raise ValueError("CKA requires at least two matched samples in both arrays.")
        if not np.any(np.ptp(x, axis=0)) or not np.any(np.ptp(y, axis=0)):
            return np.float64(np.nan)
        return self.cka(self.gram_linear(x), self.gram_linear(y))

    def _compute_cka(self, embeddings_1: List[npt.NDArray],
                     embeddings_2: List[npt.NDArray]) -> npt.NDArray:
        """
        Compute the Centered Kernel Alignment (CKA) between two sets of embeddings for each layer.

        This function calculates the CKA score between corresponding layers of two sets of embeddings,
        assuming the same number of layers and matching samples at each layer.

        Args:
            embeddings_1 : List[npt.NDArray]
                A list of embeddings for the first set. Each element represents the embeddings for a specific layer.
            embeddings_2 : List[npt.NDArray]
                A list of embeddings for the second set. Each element represents the embeddings for a specific layer.

        Returns:
            cka_matrix : npt.NDArray
                A one-row array containing the CKA values for each layer.
        """

        if len(embeddings_1) != len(embeddings_2):
            raise ValueError(
                "CKA similarity comparison is done between same or similar model architectures. The number of layers in embeddings_1 and embeddings_2 must be the same."
            )
        cka_matrix = np.zeros((1, len(embeddings_1)))
        for i, (left, right) in enumerate(zip(embeddings_1, embeddings_2)):
            cka_matrix[0, i] = self.compare(left.T, right.T)
        return cka_matrix

    def _compute_per_layer(
        self,
        embeddings_1: List[npt.NDArray],
        embeddings_2: List[npt.NDArray],
        flag=False,
    ) -> npt.NDArray:
        """Compute the Centered Kernel Alignment (CKA) between two sets of embeddings.

        Args:
            embeddings_1 : List[npt.NDArray]
                A list of embeddings for the first set. Each element represents the embeddings for a specific layer.
            embeddings_2 : List[npt.NDArray]
                A list of embeddings for the second set. Each element represents the embeddings for a specific layer.
            flag : bool
                If True, compute CKA for each layer of the first set against the second set.

        Returns:
            cka_matrix : npt.NDArray
                A matrix containing the CKA values for each layer.
        """
        cka_matrix = np.zeros((len(embeddings_1), len(embeddings_1[0])))
        for j in tqdm(range(len(embeddings_1))):
            if flag:
                # the situation when there multiple models inside model labels and the same number of
                # models inside each label
                cka_matrix[j, :] = self._compute_cka(embeddings_1[j],
                                                     embeddings_2[j])
            else:
                cka_matrix[j, :] = self._compute_cka(embeddings_1[j],
                                                     embeddings_2)
        return cka_matrix

    def compute(self, activations: Dict[str, npt.NDArray],
                comparison: Tuple[str, str]) -> npt.NDArray:
        """Compute multi-layer Centered Kernel Alignment (CKA) between different sets of activations.

        This function calculates the CKA score between activations from different models and layers,
        comparing them based on the specified models and layers.

        Args:
            activations : Dict[str, npt.NDArray]
                A dictionary where keys are strings which represent the model label and values are 2d lists 
                with the corresponding activations per layer.
            comparison : Tuple[str, str]
                A tuple containing the model labels to compare.

        Returns:
            cka_matrix : npt.NDArray
                A CKA matrix with rows representing instances of the model and columns representing the layers.

        Examples
        --------
        Compare two single-run groups using the feature-by-sample format.

        .. code-block:: python

            from cebra_lens import CKA

            activations = {"a": [[layer_a.T]], "b": [[layer_b.T]]}
            by_layer = CKA().compute(activations, ("a", "b"))
        """

        self.comparisonX = comparison[0]
        self.comparisonY = comparison[1]
        self.cka_matrix = None

        activations_1 = activations[self.comparisonX]
        activations_2 = activations[self.comparisonY]

        if len(activations_1) != len(activations_2):
            # if the number of models in a label is different from the other model label
            # choose embeddings_1 for the one with more models, and then embeddings_2 just compare with
            # the first model
            if len(activations_1) > len(activations_2):
                embeddings_1 = activations_1
                embeddings_2 = activations_2[0]

            elif len(activations_1) < len(activations_2):
                embeddings_1 = activations_2
                embeddings_2 = activations_1[0]

            self.cka_matrix = self._compute_per_layer(embeddings_1,
                                                      embeddings_2)

        # example when compare intra model single_TR v single_TR, only compare to the first instantiation
        elif self.comparisonX == self.comparisonY:
            embeddings_1 = activations_1
            embeddings_2 = activations_2[0]
            self.cka_matrix = self._compute_per_layer(embeddings_1,
                                                      embeddings_2)

        else:
            # when the model labels have the same number of models, but are different labels
            embeddings_1 = activations_1
            embeddings_2 = activations_2
            self.cka_matrix = self._compute_per_layer(embeddings_1,
                                                      embeddings_2, True)

        return self.cka_matrix

    @property
    def __name__(self) -> str:
        return "cka"

    def plot(
            self,
            cka_matrices: Dict[str, npt.NDArray],
            annot: bool,
            show_cbar: bool = True,
            cbar_label: str = "CKA score",
            color_map: str = "magma",
            figsize: tuple = (15, 5),
            ax: Optional[matplotlib.axes.Axes] = None,
    ):
        """Plot the CKA matrices as heatmaps.

        Args:
            cka_matrices : Dict[str, npt.NDArray]
                A dictionary where keys are model labels and values are CKA matrices.
            annot : bool
                If True, display the CKA values on the heatmap.
            show_cbar : bool
                If True, display the color bar on the heatmap.
            cbar_label : str
                Label for the color bar.
            color_map : str
                Color map to use for the heatmap.
            figsize : tuple
                Size of the figure for the heatmap.
            ax : Optional[matplotlib.axes.Axes]
                If provided, the heatmap will be plotted on this axes. If None, a new figure and axes will be created.
        
        Returns:
            matplotlib.axes.Axes
                The axes on which the heatmap is plotted.

        Examples
        --------
        Draw a heatmap of precomputed CKA scores.

        .. code-block:: python

            import numpy as np
            from cebra_lens import CKA

            CKA().plot({"a_v_b": np.array([[0.4, 0.7, 0.8]])}, annot=True)
        """
        return utils_plot.plot_cka_heatmaps(
            cka_matrices,
            annot,
            show_cbar,
            cbar_label,
            color_map,
            figsize,
            ax,
        )
