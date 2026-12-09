"file containing all the functions relative to distance computing"

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
from scipy.spatial.distance import cdist, pdist
from sklearn.preprocessing import StandardScaler

from ..utils_plot import *
from .base import _BaseMetric
from .misc import _label_columns, bin_labels, label_types_of, sample_conditions


class DistanceMetric:
    """Base class for distance metrics.

    This class provides methods to compute distances between embeddings and centroids.
    """

    def compute_centroid(
        self, embedding: npt.NDArray, indices: List[np.int64]
    ) -> np.float64:
        """Compute the centroid of a single embedding (e.g. single layer) for specified bin indices.

        Args:
            embedding : npt.NDArray
                The embedding data array of shape Neurons X Samples.
            indices : List[np.int64]
                A list of indices specifying the bin data to compute the centroid.

        Returns:
            np.float64
                The computed centroid value.

        Examples
        --------
        Find the centroid of samples 0 and 2 in a layer array.

        .. code-block:: python

            import numpy as np
            from cebra_lens import DistanceMetric

            layer = np.array([[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]])
            centroid = DistanceMetric().compute_centroid(layer, np.array([0, 2]))
        """
        bin_data = embedding[:, np.ravel(indices)]  # Get data for the current bin
        return np.mean(bin_data, axis=1)  # Compute centroid

    def scale_embedding(
        self, embedding: npt.NDArray, metric: str = "cosine"
    ) -> npt.NDArray:
        """Scale the embedding data based on the specified metric.

        Args:
            embedding : npt.NDArray
                The embedding data array of shape Neurons X Samples.
            metric : str
                The distance metric to use for scaling the embedding, either "cosine" or "euclidean".

        Returns:
            npt.NDArray
                The scaled embedding data.

        Examples
        --------
        Standardize each feature across samples for Euclidean distance.

        .. code-block:: python

            from cebra_lens import DistanceMetric

            scaled = DistanceMetric().scale_embedding(embedding.T, "euclidean")
        """

        if metric == "euclidean":
            scaler = StandardScaler()
            return scaler.fit_transform(
                embedding.T
            ).T  # Standardize across each dimension
        elif metric == "cosine":
            return embedding
        else:
            raise NotImplementedError(
                f"The scaling for metric {metric} is not yet implemented. Please use 'cosine' or 'euclidean'."
            )

    def compute_centroids(
        self, embedding: npt.NDArray, indices: List[np.float64], metric: str = "cosine"
    ) -> List[np.float64]:
        """Compute the centroid of a single embedding (e.g. single layer) for all the bins.

        Args:
            embedding : npt.NDArray
                The embedding data array of shape Neurons X Samples.
            indices : List[np.ndarray]
                The sample indices of each bin.
            metric : str, optional
                The distance metric to use for scaling the embedding (default is "cosine").

        Returns:
            list : List[np.float64]
                A list of computed centroid values.

        Examples
        --------
        Compute one activation centroid for each pair of samples.

        .. code-block:: python

            import numpy as np
            from cebra_lens import DistanceMetric

            layer = np.array([[1.0, 3.0, 5.0, 7.0], [2.0, 4.0, 6.0, 8.0]])
            bins = np.array([[0, 1], [2, 3]])
            centroids = DistanceMetric().compute_centroids(layer, bins)
        """

        embedding_scaled = self.scale_embedding(embedding, metric)
        return [
            self.compute_centroid(embedding_scaled, bin_indices)
            for bin_indices in indices
        ]


class Intrabin(DistanceMetric):
    """Class to compute intra-bin distances for a given embedding data and indices.

    Attributes:
        indices : List[np.ndarray]
            The sample indices of each bin.
        metric : str, optional
            The distance metric to use for computing distances (default is "cosine").
    """

    def __init__(self, indices: List[np.ndarray], metric: Optional[str] = "cosine"):
        self.indices = indices
        self.metric = metric

    def _compute_distance(self, embedding: npt.NDArray) -> np.float64:
        """
        Computes the mean intra-bin distance for the given embedding data and indices.

        Args:
            embedding : npt.NDArray
                The embedding data array of shape Neurons X Samples.

        Returns:
            np.float64
                The mean intra-bin distance.
        """

        distances = []
        embedding_scaled = self.scale_embedding(embedding, self.metric)
        for bin_indices in self.indices:
            bin_data = embedding_scaled[:, np.ravel(bin_indices)].T

            intra_distances = pdist(
                bin_data, metric=self.metric
            )  # Pairwise distances within the bin -> distances is list of x1x2,x1x3,x1x4...
            mean_intra_distance = np.mean(
                intra_distances
            )  # Mean of the pairwise distances
            distances.append(mean_intra_distance)

        return np.mean(distances)

    def plot(
        self,
        distance_dict: Dict[str, npt.NDArray],
        title: str = "Intra-bin distance",
        figsize: tuple = (15, 5),
    ) -> matplotlib.figure.Figure:
        """
        Plots the intra-bin distances.

        Args:
            distance_dict : Dict[str, npt.NDArray]
                A dictionary containing the distances for each layer.
            title : str, optional
                The title of the plot (default is "Intra-bin distance").
            figsize : tuple, optional
                The size of the figure for the plot (default is (15, 5)).

        Returns:
            matplotlib.figure.Figure
                The figure object containing the plot.

        Examples
        --------
        Draw precomputed within-bin distances for two layers.

        .. code-block:: python

            import numpy as np
            from cebra_lens import Intrabin

            metric = Intrabin(np.array([[0, 1], [2, 3]]))
            metric.plot({"trained": [[0.3, 0.2]]})
        """
        return plot_distance(
            distance_dict, title, figsize, y_axis=f"{self.metric} distance"
        )


class Interrep(DistanceMetric):
    """Class to compute inter-repetition distances for a given embedding data, indices, and repetition indices.

    Attributes:
        indices : List[np.ndarray]
            The sample indices of each bin.
        repetition_indices : List[List[np.ndarray]]
            For each bin, the sample indices of each repetition within it.
        metric : str, optional
            The distance metric to use for computing distances (default is "cosine").
    """

    def __init__(
        self,
        indices: List[np.ndarray],
        repetition_indices: List[List[np.ndarray]],
        metric: Optional[str] = "cosine",
    ):
        self.indices = indices
        self.repetition_indices = repetition_indices
        self.metric = metric

    def _compute_distance(self, embedding: npt.NDArray) -> np.float64:
        """
        Computes the mean distance between different repetitions for the given embedding data, indices, and repetition indices.

        Args:
            embedding : npt.NDArray
                The embedding data array of shape Neurons X Samples.

        Returns:
            np.float64
                The mean distance between different repetitions.
        """

        distances = []
        embedding_scaled = self.scale_embedding(embedding, self.metric)
        for bin_repetitions in self.repetition_indices:
            repetition_centroids = [
                self.compute_centroid(embedding_scaled, rep_indices)
                for rep_indices in bin_repetitions
            ]

            # Compute pairwise distances between centroids using cosine distance
            bin_distances = cdist(
                repetition_centroids, repetition_centroids, metric=self.metric
            )

            # Extract non-diagonal elements to get distances between different repetitions
            non_diagonal_distances = bin_distances[
                ~np.eye(bin_distances.shape[0], dtype=bool)
            ]
            mean_distance = np.mean(non_diagonal_distances)
            distances.append(mean_distance)

        return np.mean(distances)

    def plot(
        self,
        distance_dict: Dict[str, npt.NDArray],
        title: str = "Inter-repetition distance",
        figsize: tuple = (15, 5),
    ) -> matplotlib.figure.Figure:
        """
        Plots the inter-repetition distances.

        Args:
            distance_dict : Dict[str, npt.NDArray]
                A dictionary containing the distances for each layer.
            title : str, optional
                The title of the plot (default is "Inter-repetition distance").
            figsize : tuple, optional
                The size of the figure for the plot (default is (15, 5)).

        Returns:
            matplotlib.figure.Figure
                The figure object containing the plot.

        Examples
        --------
        Display precomputed distances across repetitions.

        .. code-block:: python

            import numpy as np
            from cebra_lens import Interrep

            metric = Interrep(np.array([[0, 1], [2, 3]]),
                              np.array([[0, 2], [1, 3]]))
            metric.plot({"trained": [[0.4, 0.2]]})
        """
        return plot_distance(
            distance_dict, title, figsize, y_axis=f"{self.metric} distance"
        )


class Interbin(DistanceMetric):
    """Class to compute inter-bin distances for a given embedding data and indices.

    Attributes:
        indices : List[np.ndarray]
            The sample indices of each bin.
        metric : str, optional
            The distance metric to use for computing distances (default is "cosine").
    """

    def __init__(self, indices: List[np.ndarray], metric: Optional[str] = "cosine"):
        self.indices = indices
        self.metric = metric

    # Function to compute centroids and inter-bin distances for a given embedding
    def _compute_distance(self, embedding: npt.NDArray) -> np.float64:
        """
        Computes the mean inter-bin distance for the given embedding data (e.g. single layer) and indices.

        Args:
            embedding : npt.NDArray
                The embedding data array of shape Neurons X Samples.

        Returns:
            np.float64
                The mean inter-bin distance across the embedding (e.g. across one layer).
        """

        centroids = self.compute_centroids(
            embedding=embedding, indices=self.indices, metric=self.metric
        )

        # Compute pairwise distances between centroids using metric
        distances = cdist(centroids, centroids, metric=self.metric)

        # Compute the mean inter-bin distance for each layer, excluding self-distances
        non_diagonal_distances = distances[~np.eye(distances.shape[0], dtype=bool)]
        mean_distance = np.mean(non_diagonal_distances)

        return mean_distance

    def plot(
        self,
        distance_dict: Dict[str, npt.NDArray],
        title: str = "Inter-bin distance",
        figsize: tuple = (15, 5),
    ) -> matplotlib.figure.Figure:
        """
        Plots the inter-bin distances.

        Args:
            distance_dict : Dict[str, npt.NDArray]
                A dictionary containing the distances for each layer.
            title : str, optional
                The title of the plot (default is "Inter-bin distance").
            figsize : tuple, optional
                The size of the figure for the plot (default is (15, 5)).

        Returns:
            matplotlib.figure.Figure
                The figure object containing the plot.

        Examples
        --------
        Draw precomputed distances between bins over two layers.

        .. code-block:: python

            import numpy as np
            from cebra_lens import Interbin

            metric = Interbin(np.array([[0, 1], [2, 3]]))
            metric.plot({"trained": [[0.3, 0.5]]})
        """
        return plot_distance(
            distance_dict, title, figsize, y_axis=f"{self.metric} distance"
        )


class Distance(_BaseMetric):
    """Compute distances within conditions, between conditions, or between repetitions.

    The samples are grouped into conditions by their labels, see
    :func:`~cebra_lens.quantification.misc.bin_labels`, and every sample is used.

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
            The distance metric to use for computing distances (default is "cosine").
        distance_label : str, optional
            ``"intrabin"``, ``"interbin"`` (default), or ``"interrep"``.
        repetitions : array-like, optional
            For ``"interrep"``, the repetition (trial, stimulus repeat) of each sample.
            The distance is between the centroids of the repetitions within a condition.
    """

    def __init__(
        self,
        data,
        label,
        label_types: Optional[Union[str, List[str]]] = None,
        num_bins: Optional[Union[int, List[int]]] = None,
        metric: str = "cosine",
        distance_label: str = "interbin",
        repetitions=None,
    ):

        super().__init__()
        self.data = data
        self.label = _label_columns(label)
        self.label_types = label_types_of(self.label, label_types)
        self.metric = metric
        self.distance_label = distance_label
        conditions, self.condition_names = bin_labels(
            self.label, self.label_types, num_bins
        )
        self.indices = sample_conditions(conditions)
        self.repetition_indices = None
        if distance_label == "interrep":
            if repetitions is None:
                raise ValueError(
                    "Inter-repetition distance needs `repetitions`, the repetition of each sample."
                )
            repetitions = np.ravel(_label_columns(repetitions))
            if len(repetitions) != len(self.label):
                raise ValueError("`repetitions` needs one value per sample.")
            self.repetition_indices = [
                [
                    bin_idx[repetitions[bin_idx] == r]
                    for r in np.unique(repetitions[bin_idx])
                ]
                for bin_idx in self.indices
            ]
            if any(len(reps) < 2 for reps in self.repetition_indices):
                raise ValueError(
                    "Inter-repetition distance needs at least two repetitions in every condition."
                )

    def compute(
        self, activations: List[Union[np.float64, npt.NDArray]]
    ) -> List[np.float64]:
        """
        Computes specified type of distance for multiple layers of embedding data.

        Args:
            activations : List[Union[np.float64, npt.NDArray]]
                List of 2D numpy array representing the activation of neurons per layer.

        Returns:
            List[np.float64]
                A list of computed distances for each layer.

        Examples
        --------
        Compute the distance between discrete conditions in a captured embedding.

        .. code-block:: python

            from cebra_lens import Distance

            metric = Distance(captured.layers["input"], captured.align(condition_labels),
                              label_types="discrete", distance_label="interbin")
            by_layer = metric.compute([captured.layers["embedding"].T])
        """
        if self.distance_label == "interbin":
            distance = Interbin(self.indices, self.metric)
        elif self.distance_label == "intrabin":
            distance = Intrabin(self.indices, self.metric)
        elif self.distance_label == "interrep":
            distance = Interrep(self.indices, self.repetition_indices, self.metric)
        else:
            raise NotImplementedError(
                f"Distance {self.distance_label} not yet implemented. Please use 'interbin','interrep' or 'intrabin'."
            )

        return super().iterate_over_layers(activations, distance._compute_distance)

    @property
    def __name__(self):
        return self.distance_label

    def plot(
        self,
        distance_dict: Dict[str, npt.NDArray],
        title: str = None,
        figsize: tuple = (15, 5),
    ) -> matplotlib.figure.Figure:
        """
        Plots the computed distances.

        Args:
            distance_dict : Dict[str, npt.NDArray]
                A dictionary containing the distances for each layer.
            title : str, optional
                The title of the plot (default is None, which will use the distance type).
            figsize : tuple, optional
                The size of the figure for the plot (default is (15, 5)).

        Returns:
            matplotlib.figure.Figure
                The figure object containing the plot.

        Examples
        --------
        Plot precomputed distances for a group of runs.

        .. code-block:: python

            distance_metric.plot({"trained": [by_layer]})
        """
        y_axis = f"{self.metric} distance"
        return plot_distance(distance_dict, title, figsize, y_axis)
