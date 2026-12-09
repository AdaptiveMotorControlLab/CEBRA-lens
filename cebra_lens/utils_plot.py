"""Matplotlib interface to CEBRA-Lens."""

import random
from abc import *
from typing import Dict, List, Optional, Tuple, Union
from .quantification.decoder import DecodeResult

import cebra
import matplotlib.axes
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import numpy.typing as npt
import seaborn as sns
import torch


def style():
    """Apply the CEBRA-Lens defaults to subsequent Matplotlib figures.

    Examples
    --------
    Apply the style temporarily while drawing a plain Matplotlib figure.

    .. code-block:: python

        import matplotlib.pyplot as plt
        from cebra_lens import style

        with plt.rc_context():
            style()
            fig, ax = plt.subplots()
            ax.plot([1, 2, 3], [0.4, 0.6, 0.7])
    """
    plt.rcParams.update({
        "text.color": "black",
        "axes.labelcolor": "black",
        "axes.labelsize": 20,
        "axes.titlesize": 18,
        "xtick.labelcolor": "black",
        "xtick.labelsize": 15,
        "ytick.labelcolor": "black",
        "ytick.labelsize": 15,
        "font.weight": "regular",
        "svg.fonttype": "none",
        "axes.facecolor": "none",
        "figure.facecolor": "none",
        "savefig.transparent": True,
        "axes.grid": False,
        "axes.edgecolor": "black",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.bottom": True,
        "axes.spines.left": True,
    })


def _style_axes(ax, *, despine=True, trim=False):
    ax.figure.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    ax.grid(False, which="both")
    ax.tick_params(axis="both", which="major", labelsize=15)
    ax.xaxis.label.set_fontsize(20)
    ax.yaxis.label.set_fontsize(20)
    ax.title.set_fontsize(18)
    if despine:
        sns.despine(ax=ax, offset=10, trim=trim)


class _BasePlot:
    """Base plotting class.

    Attributes:
        axis : matplotlib.axes.Axes, optional
            Optional axis to create the plot on.
        figsize : Tuple[np.float64, np.float64]
            Figure width and height in inches.
    """

    def __init__(
        self,
        axis: Optional[matplotlib.axes.Axes],
        figsize: Tuple[np.float64, np.float64],
    ):
        if axis is None:
            self.fig, self.ax = plt.subplots(figsize=figsize,
                                             constrained_layout=True)
        else:
            self.ax = axis
            self.fig = self.ax.figure

    @abstractmethod
    def plot(self, **kwargs):
        raise NotImplementedError()


class _GenericPlot(_BasePlot):
    """Generic plot class for plotting RDM, distance, and decoding results.

    Attributes:
        axis : matplotlib.axes.Axes, optional
            Optional axis to create the plot on.
        figsize : Tuple[np.float64, np.float64]
            Figure width and height in inches.
        title : str
            Title of the plot.

    """

    def __init__(self, axis: Optional[matplotlib.axes.Axes], figsize: Tuple,
                 title: str):
        super().__init__(axis, figsize)
        self.title = title
        self.unique_keys = []
        self.colors = []

    def plot(self, plot_data: Dict[str, npt.NDArray], y_axis: str) -> None:
        """Create a plot where the x-axis corresponds to layer and the y-axis to the calculated metric per layer.

        Args:
            plot_data: Dict[str, npt.NDArray]
                Dictionary containing the data to be plotted. Where the keys represent the model label, 
                and the values are the metric values per layer for each model inside a model label category.
            y_axis: str
                The label for the y-axis of the plot, e.g. "Distance", "Decoding accuracy", etc.
        """
        for idx, (key, data_list) in enumerate(plot_data.items()):
            color = self.colors[idx]
            layer_values = []

            for values in data_list:
                layer_values.append(values)
                sns.lineplot(
                    x=np.arange(1,
                                len(values) + 1),
                    y=values,
                    linestyle="-",
                    marker="D",
                    color=color,
                    linewidth=0.8,
                    markersize=3,
                    alpha=0.35,
                    ax=self.ax,  # Ensure correct axis usage
                )

            layer_values = np.array(layer_values)

            mean_values = (layer_values if layer_values.ndim == 1 else np.mean(
                layer_values, axis=0))

            sns.lineplot(
                x=np.arange(1,
                            len(mean_values) + 1),
                y=mean_values,
                linestyle="-",
                marker="D",
                color=color,
                linewidth=2,
                markersize=5,
                label=f"Mean {key}",
                legend=False,
                ax=self.ax,
            )

        self.ax.set_title(self.title, pad=12)
        self.ax.set_xlabel("Layer")
        self.ax.set_ylabel(y_axis)
        self.ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        self.ax.legend(frameon=False, fontsize=13)
        _style_axes(self.ax, trim=True)


class RDMPlotOracle(_GenericPlot):
    """Plot the correlation of Representational Dissimilarity Matrices (RDMs) with Oracle data.

    Attributes:
        results_dict : Dict[str, npt.NDArray]
            Dictionary containing the correlations to be plotted. Please refer to the ``plot_data`` argument in the ``plot`` function from the inherited class.
        title : str
            Title of the plot.
        figsize : Tuple[np.float64, np.float64]
            Figure width and height in inches.
        axis : matplotlib.axes.Axes, optional
            Optional axis to create the plot on.
    """

    def __init__(
        self,
        results_dict: Dict[str, npt.NDArray],
        title: str = "Correlation of RDM with Oracle data across layers",
        figsize: Tuple[np.float64, np.float64] = (15, 5),
        axis: Optional[matplotlib.axes.Axes] = None,
    ):
        super().__init__(axis, figsize, title)

        self.results_dict = results_dict
        self.plot_data = self._transform()
        self.unique_keys = list(
            self.results_dict.keys())  # Define unique keys here
        self.colors = sns.color_palette("husl", len(self.unique_keys))

    def _transform(self):
        """Transforms ``results_dict`` into a dictionary.
        
        Key stays the same but the values are now corresponding to the correlation 
        between RDM and Oracle data across layers for model label.

        Returns:
            Dict[str,List[List[np.float64]]]
                Dictionary where the keys correspond to the model labels, and the value to the 
                correlation between RDM and Oracle data for each layer for each model inside a model label category.
        """
        data = {}
        for key, data_list in self.results_dict.items():
            layer_values = []
            for inner_list in data_list:
                # getting the oracle data
                values = [arr[1] for arr in inner_list]
                layer_values.append(values)
            data[key] = layer_values
        return data

    def plot(self):
        """Plots correlation of RDM with Oracle data across layers

        Examples
        --------
        Draw the oracle correlations from a grouped RDM calculation.

        .. code-block:: python

            from cebra_lens import RDMPlotOracle

            RDMPlotOracle(rdm_results).plot()
        """
        return super().plot(self.plot_data, "Correlation with Oracle RDM")


class DistancePlot(_GenericPlot):
    """Plot the distances across layers for models in ``results_dict``.

    Attributes:
        results_dict : Dict[str, npt.NDArray]
            Dictionary containing the distances to be plotted. Please refer to the ``plot_data`` argument in the ``plot`` function from the inherited class.
        title: str
            Title of the plot.
        figsize: Tuple[np.float64, np.float64]
            Figure width and height in inches.
        axis: matplotlib.axes.Axes, optional
            Optional axis to create the plot on.
    """

    def __init__(
        self,
        results_dict: Dict[str, npt.NDArray],
        title: str = "Distance across layers",
        figsize: Tuple[np.float64, np.float64] = (15, 5),
        axis: Optional[matplotlib.axes.Axes] = None,
    ):
        super().__init__(axis, figsize, title)

        self.results_dict = results_dict
        self.plot_data = self._transform()
        self.unique_keys = list(
            self.results_dict.keys())  # Define unique keys here
        self.colors = sns.color_palette("husl", len(self.unique_keys))

    def _transform(self) -> Dict[str, List[List[np.float64]]]:
        """Transforms ``results_dict`` into a dictionary.
        
        The returned dictionary is such that the keys stay the same, but the values are 
        now corresponding to the distance metric across layers for model label.

        Returns:
            Dict[str,List[List[np.float64]]]
                Dictionary where the keys correspond to the model labels, and the value to the distance metric for each layer for each model inside a model label category.
        """
        data = {}
        for idx, (key, data_list) in enumerate(self.results_dict.items()):
            layer_values = []

            for i, inner_list in enumerate(data_list):

                values = [arr for arr in inner_list]
                layer_values.append(values)
            data[key] = layer_values
        return data

    def plot(self, y_axis: str):
        """Plots distance metric across layers

        Examples
        --------
        Draw precomputed layer distances with a custom vertical label.

        .. code-block:: python

            from cebra_lens import DistancePlot

            DistancePlot({"trained": [[0.2, 0.4]]}).plot("Cosine distance")
        """
        return super().plot(self.plot_data, y_axis)


class DecodingPlot(_GenericPlot):
    """Plot the decoding scores as a scatter plot across layers for models in ``results_dict``.

    Attributes:
        results_dict : Dict[str, npt.NDArray]
            Dictionary containing the decoding scores to be plotted. Please refer to the ``plot_data`` argument in the ``plot`` function from the inherited class.
        dataset_label: str, optional
            The dataset type. Currently only "visual" and "HPC" are supported.
        title: str
            Title of the plot.
        label: int, optional
            The index of the label to plot. If None, the first label will be used.
        plot_error: bool, optional
            If True, will plot the error scores instead of R^2 scores (default is False).
        figsize: Tuple[np.float64, np.float64]
            Figure width and height in inches.
        axis: matplotlib.axes.Axes, optional
            Optional axis to create the plot on.
    """

    def __init__(
        self,
        results_dict: Dict[str, Dict[int, DecodeResult]],
        dataset_label: str = None,
        title: str = None,
        label: int = None,
        label_types: List[str] = None,
        plot_error: bool = False,
        figsize: Tuple[np.float64, np.float64] = (15, 5),
        axis: Optional[matplotlib.axes.Axes] = None,
    ):

        # Use the first DecodeResult to infer the label type : regression or classification
        first_group_results = next(iter(results_dict.values()))
        first_layer_result = next(iter(first_group_results[0].values()))

        this_type = first_layer_result.label_types[label]

        if not plot_error:
            base_title = "Layer-wise decoding performance"
        else:
            base_title = "Layer-wise decoding error"

        # if no dataset_label but a per‑label plot, add label index
        if dataset_label is None and label is not None:
            title = f"{base_title} (Label {label})"
        else:
            title = base_title


        super().__init__(axis, figsize, title)
        if dataset_label is None and label is None:
            raise ValueError(
                "Please define the label score you want to plot. This is the index value corresponding "
                "to the label you want to plot in the decoding results.")
        self.label = label
        self.plot_error = plot_error
        self.dataset_label = dataset_label
        self.this_type = this_type
        self.results_dict = results_dict
        self.plot_data = self._transform()
        self.unique_keys = list(
            self.results_dict.keys())  # Define unique keys here
        self.colors = sns.color_palette("husl", len(self.unique_keys))

    def _y_axis_label(self) -> str:
        """Pick the correct y-axis label from self.this_type and self.plot_error."""
        if self.this_type == "classification":
            return (
                "Error (1 - accuracy)"
                if self.plot_error else
                "Accuracy (%)"
            )
        else:  # regression
            return (
                "Mean absolute error"
                if self.plot_error else
                "R² score"
            )

    def _transform(self) -> Dict[str, List[List[float]]]:
        """Transforms ``results_dict`` into a dictionary where the key stays the same, but the values 
        are now corresponding to the decoding scores across layers for model label.

        Returns:
            Dict[str,List[List[np.float64]]]
                Dictionary where the keys correspond to the model labels, and the value to the decoding scores for each layer for each model inside a model label category.
        """
        out: Dict[str, List[List[float]]] = {}
        for group_label, layer_map in self.results_dict.items():
            runs: List[List[float]] = []
            for run_layers in layer_map:
                values = []
                for layer_idx in sorted(run_layers.keys()):
                    res = run_layers[layer_idx]
                    # choose per-label vector or overall score
                    if self.dataset_label is None:
                        vector = (
                            res.per_label_error if self.plot_error else res.per_label_score
                        )
                        # index into chosen label (default 0 if None)
                        values.append(vector[self.label or 0])
                    else:
                        # dataset-specific: overall_score for single-value metrics
                        if res.overall_score is not None:
                            values.append(res.overall_score)
                        else:
                            values.append(res.per_label_score[0])
                runs.append(values)
            out[group_label] = runs
        return out

    def plot(self):
        """Plots decoding accuracy (or error) across layers.

        Examples
        --------
        Draw layer-wise decoding scores for one target.

        .. code-block:: python

            from cebra_lens import DecodingPlot

            DecodingPlot({"trained": [layer_scores]}, label=0).plot()
        """
        y_axis = self._y_axis_label()
        return super().plot(self.plot_data, y_axis)



def plot_rdm_correlation(
    rdm_dict: Dict[str, List[npt.NDArray]],
    title: str = "RDM comparison to Oracle",
    figsize: Tuple[np.float64, np.float64] = (15, 5),
    ax: Optional[matplotlib.axes.Axes] = None,
    **kwargs,
) -> plt.Figure:
    """
    Plots the correlation of Representational Dissimilarity Matrices (RDMs) with Oracle data.

    Args:
        rdm_dict : Dict[str, List[npt.NDArray]]
            Dictionary containing the RDMs to be plotted.
        title : str, optional
            The title for the plot (default is "RDM comparison to Oracle").
        figsize : Tuple, optional
            A Tuple representing the figure size (default is (15, 5)).
        ax : matplotlib.axes.Axes, optional

    Returns:
        fig : matplotlib.figure.Figure
            The generated figure containing the RDM comparison plot.

    Examples
    --------
    Plot the correlation column of a grouped oracle RDM result.

    .. code-block:: python

        import numpy as np
        from cebra_lens import plot_rdm_correlation

        matrix = np.array([[0.0, 0.8], [0.8, 0.0]])
        plot_rdm_correlation({"trained": [[(matrix, 0.3), (matrix, 0.6)]]})
    """

    return RDMPlotOracle(results_dict=rdm_dict,
                         title=title,
                         figsize=figsize,
                         axis=ax).plot(**kwargs)


def plot_distance(
    distance_dict: Dict[str, npt.NDArray],
    title: str = "Inter-repetition distance",
    figsize: Tuple[np.float64, np.float64] = (15, 5),
    y_axis: str = None,
    **kwargs,
) -> plt.Figure:
    """
    Plots the distances across layer for models in ``distance_dict``.

    Args:
        distance_dict : Dict[str, npt.NDArray]
            A dictionary containing the distances to be plotted. Please refer to the ``plot_data`` argument in the ``plot`` function from the inherited class.
        title : str, optional
            The title for the plot (default is "Inter-repetition distance").
        figsize : Tuple, optional
            A Tuple representing the figure size (default is (15, 5)).
        y_axis: str, optional
            The label for the y-axis of the plot, e.g. "Euclidean distance".

    Returns:
        fig : matplotlib.figure.Figure
            The generated figure containing the RDM comparison plot.

    Examples
    --------
    Plot two runs of distance measurements over three layers.

    .. code-block:: python

        from cebra_lens import plot_distance

        plot_distance({"trained": [[0.2, 0.4, 0.6], [0.3, 0.4, 0.5]]},
                      y_axis="Cosine distance", figsize=(5, 4))
    """

    return DistancePlot(
        results_dict=distance_dict,
        title=title,
        figsize=figsize,
    ).plot(y_axis=y_axis, **kwargs)


def plot_layer_decoding(
    results_dict: Dict[str, Dict[int, DecodeResult]],
    title: str = "Decoding by layer",
    dataset_label: str = None,
    label: int = None,
    label_types: List[str] = None,
    plot_error: bool = False,
    figsize: Tuple[np.float64, np.float64] = (15, 5),
    **kwargs,
) -> plt.Figure:
    """
    Plots the decoding score across layer for models in results_dict.

    Args:
        results_dict : Dict[str, npt.NDArray]
            A dictionary containing the decoding results to be plotted. Please refer to the ``plot_data`` argument in the ``plot`` function from the inherited class.
        title : str, optional
            The title for the plot (default is "Decoding by layer").
        dataset_label : str, optional
            The dataset type. Currently only "visual" is supported.
        label : int, optional
            The index of the label to plot. If None, the first label will be used.
        plot_error : bool, optional
            If True, will plot the error scores instead of R^2 scores (default is False).
        figsize : Tuple, optional
            A Tuple representing the figure size (default is (15, 5)).

    Returns:
        fig : matplotlib.figure.Figure
            The generated figure containing the decoding scored per layer per model.

    Examples
    --------
    Plot test scores for two layers of one run.

    .. code-block:: python

        from cebra_lens import DecodeResult, plot_layer_decoding

        first = DecodeResult(0.4, [0.6], [0.4], ["regression"])
        second = DecodeResult(0.7, [0.3], [0.7], ["regression"])
        plot_layer_decoding({"trained": [{0: first, 1: second}]}, label=0)
    """

    return DecodingPlot(
        results_dict=results_dict,
        title=title,
        dataset_label=dataset_label,
        label=label,
        label_types=label_types,
        plot_error=plot_error,
        figsize=figsize,
    ).plot(**kwargs)


class ModelDecodingPlot(_BasePlot):
    """Plotting decoding scores across models.

    Attributes:
        results_dict : Dict[str, npt.NDArray]
            A dictionary where the keys are model category labels or model file names and the values are 2D arrays containing decoding results.
        palette : str
            The color palette to use for the plot. Default is "hls".
        dataset_label : str
            The dataset type. Currently only "visual" is supported.
        axis : matplotlib.axes.Axes, optional
            The axis on which to plot. If None, a new axis will be created.
        label : int, optional
            The index of the label to plot.
        plot_error : bool, optional
            If True, will plot the error scores instead of R^2 scores (default is False).
    """

    def __init__(
        self,
        results_dict: Dict[str, npt.NDArray],
        palette: str,
        dataset_label: str,
        axis: Optional[matplotlib.axes.Axes],
        label: int = None,
        plot_error: bool = False,
    ):

        self.figsize = (max(3.5, len(results_dict) * 1.5), 4)
        super().__init__(
            axis, self.figsize
        )  # Call parent constructor to initialize self.fig and self.ax
        self.results_dict = results_dict
        self.palette = sns.color_palette(
            palette, len(results_dict))  # Define a color palette
        self.dataset_label = dataset_label  # Define dataset label
        self.plot_error = plot_error
        self.label = label
        if self.dataset_label is None and self.label is None:
            raise ValueError(
                "Please define the label score you want to plot. This is the index value corresponding to the label you want to plot in the decoding results."
            )

    def plot(self, **kwargs) -> None:
        """Plotting logic to plot the decoding scores across models.
        
        The x-axis are the model labels, and the y-axis are the decoding scores values.

        Examples
        --------
        Draw the distribution of final-embedding scores for one target.

        .. code-block:: python

            from cebra_lens import DecodeResult, ModelDecodingPlot

            score = DecodeResult(0.8, [0.2], [0.8], ["regression"])
            ModelDecodingPlot({"trained": [{0: score}]}, palette="hls",
                              dataset_label=None, axis=None, label=0).plot()
        """

        x_positions = list(range(1,
                                 len(self.results_dict) +
                                 1))  # X positions for scatter points

        rng = np.random.default_rng(0)
        for i, (key, results) in enumerate(self.results_dict.items()):
            if (self.dataset_label == "visual"):
                # for visual dataset get accuracy
                score = [dict_el[0][2] for dict_el in results]
                self.plot_label = "Accuracy"
                measure = "(%)"
            elif self.dataset_label == "HPC":
                # for HPC dataset get position error
                score = [dict_el[0][1] for dict_el in results]
                self.plot_label = "Position Error"
                measure = "(cm)"
            else:
                if self.plot_error:
                    # between error and R^2 score, you want to plot the error
                    score = [dict_el[0][1][self.label] for dict_el in results]
                    self.plot_label = "Error score"
                # choice of label to plot, self.metric
                else:
                    score = [dict_el[0][2][self.label] for dict_el in results]
                    self.plot_label = "$R^2$ score"
                measure = ""

            mean_error = np.mean(score)
            color = self.palette[i]
            jitter = rng.uniform(-0.15, 0.15, len(score)) if len(score) > 1 else 0
            self.ax.scatter(x_positions[i] + jitter, score, color="black",
                            s=12, alpha=0.75)
            self.ax.scatter(
                x_positions[i],
                mean_error,
                color=color,
                s=50,
                label=f"Mean {key}",
                zorder=5,  # Bring mean point to the top
            )
        self.ax.set_xlabel("Model")
        self.ax.set_ylabel(f"{self.plot_label} {measure}")
        self.ax.set_title("Decoding by model", pad=12)
        self.ax.set_xticks(x_positions)
        self.ax.set_xlim(0.5, len(x_positions) + 0.5)
        _style_axes(self.ax, trim=len(x_positions) > 1)
        self.ax.set_xticks(x_positions, labels=list(self.results_dict),
                           rotation=45, ha="right", rotation_mode="anchor")


def plot_decoding(
    results_dict: Dict[str, npt.NDArray],
    palette: str = "hls",
    dataset_label: str = None,
    label: int = None,
    plot_error: bool = False,
    ax: Optional[matplotlib.axes.Axes] = None,
    **kwargs,
) -> plt.Figure:
    """
    Plots the decoding scores across multiple models for a label.

    Args:
        results_dict : Dict[str, npt.NDArray]
            A dictionary where the keys are model category labels or model file names and the values are 2d-arrays containing decoding results.
        palette: str, optional (default is "hls")
            The color palette to use for the plot.
        dataset_label : str, optional
            The dataset type. Currently only "visual" is supported.
        label : int, optional
            The index of the label to plot. If None, the first label will be used.
        plot_error : bool, optional
            If True, will plot the error scores instead of R^2 scores (default is False).
        ax : matplotlib.axes.Axes, optional
            The axis on which to plot. If None, a new axis will be created.

    Returns:
        fig : matplotlib.figure.Figure
            The generated figure displaying the comparison of decoding scores across models.

    Examples
    --------
    Plot the grouped scores for the first decoded target.

    .. code-block:: python

        from cebra_lens import DecodeResult, plot_decoding

        score = DecodeResult(0.8, [0.2], [0.8], ["regression"])
        plot_decoding({"trained": [{0: score}]}, label=0)
    """
    return ModelDecodingPlot(
        results_dict=results_dict,
        axis=ax,
        palette=palette,
        dataset_label=dataset_label,
        label=label,
        plot_error=plot_error,
    ).plot(**kwargs)


class _EmbeddingPlot:
    """Plot the embedding visualization across layers.

    Attributes:
        embeddings : List[npt.NDArray]
            A list of embeddings. If it contains only one list inside 
            then it is to plot embeddings, but if it contains two sets of data inside 
            then it is for embedding comparison across layers
        labels : npt.NDArray
            An array of labels corresponding to the data labels.
        dataset_label : str
            A string representing the label for the data being plotted.
        axis : matplotlib.axes.Axes, optional
            The axis on which to plot the embeddings.
        sample_plot : int
            The number of samples to plot from the embeddings.
        comparison_groups : Tuple
            A Tuple containing the type of embedding and a list 
            of two strings representing the labels for the two sets of embeddings
    """

    def __init__(
        self,
        embeddings: List[npt.NDArray],
        labels: Union[npt.NDArray, str] = "grey",
        dataset_label: str = None,
        axis: Optional[matplotlib.axes.Axes] = None,
        sample_plot: int = None,
        comparison_groups: Tuple = None,
    ):
        self.labels = labels
        self.dataset_label = dataset_label
        if axis is None:
            self.figsize = (15, 10)
        self.axs = self._define_ax(axis, embeddings)

        self.embeddings = embeddings

        if comparison_groups is None and len(embeddings) == 2:
            raise ValueError(
                f"Please provide a comparison_groups tuple if you want to plot two sets of embeddings."
            )
        elif comparison_groups is not None and len(embeddings) != 2:
            raise ValueError(
                f"Please provide two sets of embeddings if you want to plot a comparison_groups tuple, got {len(embeddings)} sets instead."
            )

        num_samples = max(embeddings[0][0].shape)
        self.sample_plot = (num_samples if sample_plot is None else min(
            sample_plot, num_samples))
        if len(embeddings) == 1:
            self.embeddings = embeddings[0]
        else:
            self.comparison_groups = comparison_groups

    def _multi_padding_check(self, embeddings_1, embeddings_2):
        """Check if the two embeddings have the same number of layer. 
        
        Note: 
            If not, pad the shorter one with empty arrays.

        Args:
            embeddings_1 : List[npt.NDArray]
                The first list of embeddings.
            embeddings_2 : List[npt.NDArray]
                The second list of embeddings.
        """

        self.num_layers_1 = len(embeddings_1)
        self.num_layers_2 = len(embeddings_2)

        # Padding the shorter embedding to match the number of layers in the longer embedding
        if self.num_layers_1 > self.num_layers_2:
            embeddings_2 += [np.empty_like(embeddings_2[0])
                             ] * (self.num_layers_1 - self.num_layers_2)
        elif self.num_layers_2 > self.num_layers_1:
            embeddings_1 += [np.empty_like(embeddings_1[0])
                             ] * (self.num_layers_2 - self.num_layers_1)

    def _define_ax(self, axis: Optional[matplotlib.axes.Axes],
                   embeddings: List[npt.NDArray]) -> matplotlib.axes.Axes:
        """Define the ax on which to generate the plot.

        Args:
            axis: matplotlib.axes.Axes, optional
                A required ``matplotlib.axes.Axes``. If None, then add an axis to the current figure.

        Returns:
            A ``matplotlib.axes.Axes`` on which to generate the plot.
        """
        if axis is None:
            if len(embeddings) == 2:
                self._multi_padding_check(embeddings[0], embeddings[1])
                self.fig, self.ax = plt.subplots(
                    2,
                    max(self.num_layers_1, self.num_layers_2),
                    figsize=(15, 10),
                    squeeze=False,
                    subplot_kw={"projection": "3d"},
                )
            else:
                self.fig, self.ax = plt.subplots(
                    1,
                    len(embeddings[0]),
                    figsize=(15, 10),
                    subplot_kw={"projection": "3d"},
                )
        else:
            self.ax = np.asarray(axis, dtype=object)
            self.fig = self.ax.flat[0].figure
        if len(embeddings) == 1:
            self.ax = np.atleast_1d(self.ax)
        return self.ax

    def _plot_hippocampus(
            self,
            ax: matplotlib.axes.Axes,
            embedding: npt.NDArray,
            label: npt.NDArray,
            idx_order: Tuple[int, int, int] = (0, 1, 2),
    ) -> matplotlib.axes.Axes:
        """Plot the hippocampus embedding.

        Args:
            ax : matplotlib.axes.Axes
                The axis on which to plot the embedding.
            embedding : npt.NDArray
                The embedding data to be plotted, shape Samples X num Neurons.
            label : str
                The label data corresponding to the embedding, shape Samples X num Labels.
            idx_order : Tuple[int, int, int], optional
                The order of indices to use for the x, y, and z axes in the 3D plot (default is (0, 1, 2)).

        Returns:
            ax : matplotlib.axes.Axes
                The axis with the plotted embedding.
        """

        r_ind = label[:, 1] == 1
        l_ind = label[:, 2] == 1
        r_cmap = "cool"
        l_cmap = "magma"
        r_c = label[r_ind, 0]
        l_c = label[l_ind, 0]

        idx1, idx2, idx3 = idx_order
        r = ax.scatter(
            embedding[r_ind, idx1],
            embedding[r_ind, idx2],
            embedding[r_ind, idx3],
            c=r_c,
            cmap=r_cmap,
            s=0.05,
            alpha=0.75,
        )
        l = ax.scatter(
            embedding[l_ind, idx1],
            embedding[l_ind, idx2],
            embedding[l_ind, idx3],
            c=l_c,
            cmap=l_cmap,
            s=0.05,
            alpha=0.75,
        )

        return ax

    def plot_embedding_layers(
        self,
        axs: List[matplotlib.axes.Axes],
        embeddings: List[npt.NDArray],
        group_name: str,
        **kwargs,
    ):
        """
        Plots the embedding layers on the provided axes. Used in tSNE and in normal CEBRA.

        Args:
            axs : List[matplotlib.axes.Axes]
                List of matplotlib axes objects where the embeddings will be plotted.
            embeddings : List[npt.NDArray]
                List of numpy arrays containing the embeddings for each layer. Each array is shape Samples X num Neurons.
            group_name : str
                Title of the plot (e.g., 'single' or 'multi').
        """
        num_layers = len(embeddings)
        self.fig.suptitle(
            f"{group_name}",
            fontsize=20,
        )
        if not isinstance(self.labels, str):
            labels = [self.labels[:self.sample_plot]] * num_layers
        else:
            labels = [self.labels] * num_layers

        titles = [f"Layer {layer}" for layer in range(1, num_layers)]
        titles.append("Output layer")

        for i, (label, ax) in enumerate(zip(labels, axs)):
            if (embeddings[i].shape[0] < embeddings[i].shape[1]
                ):  # should be num Samples X num Neurons
                embedding = embeddings[i].T
            else:
                embedding = embeddings[i]

            embedding = embedding[:self.sample_plot, :]

            if self.dataset_label == "HPC":
                ax = self._plot_hippocampus(ax, embedding, label)
            else:
                ax = cebra.plot_embedding(
                    embedding=embedding,
                    embedding_labels=label,
                    ax=ax,
                    title="",
                    **kwargs,
                )

            _style_axes(ax, despine=False)
            ax.xaxis.pane.fill = False
            ax.yaxis.pane.fill = False
            ax.zaxis.pane.fill = False
            ax.xaxis.pane.set_edgecolor("w")
            ax.yaxis.pane.set_edgecolor("w")
            ax.zaxis.pane.set_edgecolor("w")

            ax.set_title(titles[i], y=1)
            ax.axis("off")

    def plot_embedding(self, group_name: str, **kwargs):
        """Plot embedding layers for a single model."""
        self.plot_embedding_layers(axs=self.axs,
                                   embeddings=self.embeddings,
                                   group_name=group_name,
                                   **kwargs)
        self.fig.tight_layout()
        return self.fig


def compare_embeddings_layers(
    embeddings_1: List[npt.NDArray],
    embeddings_2: List[npt.NDArray],
    labels: npt.NDArray,
    comparison_groups: Tuple = ("tSNE", ["Untrained", "Trained"]),
    dataset_label: str = None,
    sample_plot: int = None,
    ax: Optional[matplotlib.axes.Axes] = None,
    **kwargs,
) -> plt.Figure:
    """
    Compare embeddings across layers for two datasets.

    Args:
        embeddings_1 : List[npt.NDArray]
            List of embeddings for the first dataset.
        embeddings_2 : List[npt.NDArray]
            List of embeddings for the second dataset.
        labels : npt.NDArray
            Array of labels for the data points.
        comparison_groups : Tuple, optional
            Labels describing the embeddings (default is ("tSNE", ["Untrained", "Trained"]) ).
        dataset_label : str, optional
            Dataset identifier.
        sample_plot : int, optional
            Number of samples to plot from the embeddings (default is None, which means all samples will be plotted).
        ax : matplotlib.axes.Axes, optional
            Matplotlib axes object (default is None).

    Returns:
        fig : matplotlib.figure.Figure
            The generated figure containing the embedding comparison plots.

    Examples
    --------
    Show two sets of three-dimensional layer projections side by side.

    .. code-block:: python

        import numpy as np
        from cebra_lens import compare_embeddings_layers

        rng = np.random.default_rng(0)
        first, second = rng.normal(size=(2, 40, 3))
        compare_embeddings_layers([first], [second], labels="gray", sample_plot=40)
    """

    embeddings = _EmbeddingPlot(
        embeddings=[embeddings_1, embeddings_2],
        labels=labels,
        comparison_groups=comparison_groups,
        dataset_label=dataset_label,
        sample_plot=sample_plot,
        axis=ax,
    )

    embeddings.plot_embedding_layers(
        axs=embeddings.ax[0, :],
        embeddings=embeddings.embeddings[0],
        group_name=embeddings.comparison_groups[1][0],
        **kwargs,
    )
    embeddings.plot_embedding_layers(
        axs=embeddings.ax[1, :],
        embeddings=embeddings.embeddings[1],
        group_name=embeddings.comparison_groups[1][1],
        **kwargs,
    )

    embeddings.fig.suptitle(
        f"CEBRA across layers comparison",
        fontsize=20,
    )
    embeddings.fig.tight_layout()
    return embeddings.fig


def plot_embeddings(
    data: Union[Dict[str, List[npt.NDArray]], List[npt.NDArray]],
    labels: Union[npt.NDArray, str] = "grey",
    group_name: str = None,
    dataset_label: str = None,
    sample_plot: int = None,
    ax: Optional[matplotlib.axes.Axes] = None,
    **kwargs,
) -> plt.Figure:
    """
    Plots embeddings for a input models in data.

    Args:
        data : Union[Dict[str, List[npt.NDArray]], List[npt.NDArray]]
            A dictionary where the keys are group names and the values are lists of embeddings, or a list of embeddings.
        labels : npt.NDArray
            An array of labels corresponding to the data labels.
        group_name : str, optional
            The name of the group to be used if data is not a dictionary (default is None).
        dataset_label : str, optional
            A string representing the label for the data being plotted (default is "HPC").
        sample_plot : int, optional
            The number of samples to plot from the embeddings (default is None, which means all samples will be plotted).
        ax : matplotlib.axes.Axes, optional
            The axis on which to plot the embeddings (default is None, which means a new axis will be created).
        **kwargs : additional keyword arguments
            Additional keyword arguments to be passed to the plotting function.

    Returns:
        fig : matplotlib.figure.Figure
            The generated figure containing the embedding plots.

    Examples
    --------
    Color a three-dimensional embedding by its sample labels.

    .. code-block:: python

        import numpy as np
        from cebra_lens import plot_embeddings

        points = np.random.default_rng(0).normal(size=(60, 3))
        plot_embeddings([points], labels=np.arange(60), group_name="Trained",
                        sample_plot=60)
    """
    if not isinstance(labels, str) and len(labels.shape) > 1:
        raise ValueError(
            "Labels should be a 1D array. If you have multiple labels,"
            "please pass the one you want to plot.")

    data_dict = data
    if not isinstance(data, Dict):
        if group_name is None:
            raise ValueError(
                "If data is not a dictionary, group_name must be provided.")
        data_dict = {group_name: [data]}

    fig = None
    for group_name, models in data_dict.items():
        for i, embs in enumerate(models):
            fig = _EmbeddingPlot(
                embeddings=[embs],
                labels=labels,
                dataset_label=dataset_label,
                sample_plot=sample_plot,
                axis=ax,
            ).plot_embedding(group_name=f"{group_name} instance {i}", **kwargs)
    return fig


class _ActivationPlot:
    """Class for plotting activations of a neural network model.

    Attributes:
        input_data : torch.Tensor
            The input data tensor to be plotted.
        embeddings : List[npt.NDArray]
            A list of npt.NDArray representing the embeddings/activations of each layer. Each array is shape Samples X num Neurons.
        figsize : Tuple[np.float64, np.float64]
            The size of the figure (width, height).
        axis : matplotlib.axes.Axes, optional
            The axis on which to plot the activations. If None, a new axis will be created.
        sample_plot : int
            The number of samples to plot along the time axis (default is 100).
        cmap : str
            The colormap to use for the embeddings (default is "magma").
        title : str
            The title of the plot (default is "Trained activations").
    """

    def __init__(
        self,
        # input_data: torch.Tensor,
        embeddings: List[npt.NDArray],
        figsize: Tuple[np.float64, np.float64],
        axis: Optional[matplotlib.axes.Axes],
        sample_plot: int = 100,
        cmap: str = "magma",
        title: str = "Trained activations",
    ):
        self.figsize = figsize
        # self.input_data = input_data
        self.embeddings = embeddings
        self.sample_plot = sample_plot
        self.cmap = cmap
        self.title = title
        self.num_layers = len(embeddings)
        self._define_ax(axis)
        self.fig.suptitle(title, fontsize=20)

    def _define_ax(
            self,
            axis: Optional[matplotlib.axes.Axes]) -> matplotlib.axes.Axes:
        """Define the ax on which to generate the plot.

        Args:
        axis: matplotlib.axes.Axes, optional
            A required ``matplotlib.axes.Axes``. If None, then add an axis to the current figure.

        Returns:
            A ``matplotlib.axes.Axes`` on which to generate the plot.
        """
        if axis is None:
            self.fig, self.axes = plt.subplots(self.num_layers,
                                               1,
                                               figsize=self.figsize,
                                               squeeze=False,
                                               constrained_layout=True)
            self.axes = self.axes[:, 0]
        else:
            self.fig = axis.figure
            self.axes = [axis] + [
                axis.figure.add_subplot(self.num_layers, 1, i + 2)
                for i in range(self.num_layers)
            ]

    def plot(self):
        """Handles plotting logic."""
        for i in range(self.num_layers):
            self.axes[i].imshow(
                self.embeddings[i][:, 0:self.sample_plot],
                cmap=self.cmap,
                aspect="auto",
            )
            if i == self.num_layers - 1:
                layer_title = "Output Layer"
            else:
                layer_title = f"Layer {i + 1}"
            self.axes[i].set_title(layer_title, pad=10)
            self.axes[i].set_ylabel("Unit")
            if i == self.num_layers - 1:
                self.axes[i].set_xlabel("Time")
            _style_axes(self.axes[i])


def plot_activations(
    # input_data: torch.Tensor,
    data: Union[Dict[str, List[npt.NDArray]], List[npt.NDArray]],
    sample_plot: int = 100,
    cmap: str = "magma",
    plot_title: str = "Trained activations per layer",
    figsize: Tuple = (10, 20),
    ax: Optional[matplotlib.axes.Axes] = None,
    **kwargs,
) -> plt.Figure:
    """
    Plots the activations of a neural network model.

    Args:
        input_data : torch.Tensor
            The input data tensor to be plotted.
        data : Union[Dict[str, List[npt.NDArray]], List[npt.NDArray]]
            A list of npt.NDArray representing the embeddings/activations of each layer. Each array is shape Samples X num Neurons or a dictionary where the keys are group names and the values are lists of embeddings.
        sample_plot : int, optional
            The number of samples to plot along the time axis (default is 100).
        cmap : str, optional
            The colormap to use for the embeddings (default is "magma").
        plot_title : str, optional
            The title of the plot (default is "Trained activations").
        figsize : Tuple, optional
            The size of the figure (default is (10, 20)).
        ax : matplotlib.axes.Axes, optional
            The axis on which to plot the activations. If None, a new axis will be created.

    Returns:
        fig : matplotlib.figure.Figure
            The matplotlib figure object containing the plots.

    Examples
    --------
    Show the first 50 time samples from two layers.

    .. code-block:: python

        import numpy as np
        from cebra_lens import plot_activations

        rng = np.random.default_rng(0)
        layers = [rng.normal(size=(12, 100)), rng.normal(size=(4, 100))]
        plot_activations(layers, sample_plot=50, figsize=(5, 5))
    """

    data_dict = data
    if not isinstance(data, Dict):
        data_dict = {plot_title: [data]}

    for group_name, models in data_dict.items():
        for i, embs in enumerate(models):
            fig = _ActivationPlot(
                # input_data=input_data,
                embeddings=embs,
                sample_plot=sample_plot,
                cmap=cmap,
                title=f"{group_name} instance {i} activations across layers",
                figsize=figsize,
                axis=ax,
            ).plot(**kwargs)


class _HeatMapsPlot:
    """Class for plotting CKA heatmaps.

    Attributes:
        cka_matrices : Dict[str, npt.NDArray]
            A dictionary where the keys are the comparison names and the values are the CKA matrices.
        annot : bool
            If True, shows the values in the heatmap cells.
        axis : matplotlib.axes.Axes
            The axis on which to plot the heatmaps. If None, a new axis will be created.
        show_cbar : bool
            If True, shows the color bar.
        cbar_label : str
            Label for the color bar.
        color_map : str
            The color map to use for the heatmaps.
        figsize : Tuple[np.float64, np.float64]
            The size of the figure (width, height).
    """

    def __init__(
            self,
            cka_matrices: Dict[str, npt.NDArray],
            annot: bool,
            axis: Optional[matplotlib.axes.Axes],
            show_cbar: bool = True,
            cbar_label: str = "CKA score",
            color_map: str = "magma",
            figsize: Tuple = (15, 5),
    ):
        self.cka_matrices = cka_matrices
        self.annot = annot
        self.show_cbar = show_cbar
        self.cbar_label = cbar_label
        self.color_map = color_map
        self.figsize = figsize
        self.num_comparisons = len(cka_matrices)
        self.axs = self._define_ax(axis)

    def _define_ax(
            self,
            axis: Optional[matplotlib.axes.Axes]) -> matplotlib.axes.Axes:
        """Define the ax on which to generate the plot.

        Args:
            axis: matplotlib.axes.Axes, optional
                A required ``matplotlib.axes.Axes``. If None, then add an axis to the current figure.

        Returns:
            A ``matplotlib.axes.Axes`` on which to generate the plot.
        """
        if axis is None:
            self.fig, axis = plt.subplots(1, self.num_comparisons,
                                          figsize=self.figsize,
                                          constrained_layout=True)
        else:
            self.fig = np.asarray(axis, dtype=object).flat[0].figure
        return np.atleast_1d(axis).ravel()[:self.num_comparisons]

    def plot(self):
        """Handles plotting logic."""
        for i, (key, value) in enumerate(self.cka_matrices.items()):
            value = np.asarray(value)
            sns.heatmap(value,
                        ax=self.axs[i],
                        annot=self.annot,
                        annot_kws={"fontsize": 12},
                        vmin=0,
                        vmax=1,
                        cmap=self.color_map,
                        cbar=False)

            num_layers = value.shape[1]
            num_models = value.shape[0]

            self.axs[i].set_title(key.replace("_", " "), pad=10)
            self.axs[i].set_xlabel("Layer")
            if i == 0:
                self.axs[i].set_ylabel("Model run")
                self.axs[i].set_yticks(np.arange(num_models) + 0.5)
                self.axs[i].set_yticklabels(
                    [m for m in range(1, num_models + 1)])
            else:
                self.axs[i].set_ylabel("")
                self.axs[i].set_yticks([])

            self.axs[i].set_xticks(np.arange(num_layers) + 0.5)
            self.axs[i].set_xticklabels(
                [f"L{l}" for l in range(1, num_layers + 1)])
            _style_axes(self.axs[i])

        if self.show_cbar:
            colorbar = self.fig.colorbar(self.axs[0].collections[-1],
                                         ax=self.axs.tolist(),
                                         orientation="horizontal",
                                         fraction=0.08, pad=0.14,
                                         label=self.cbar_label)
            _style_axes(colorbar.ax, despine=False)
        self.fig.suptitle("Representation similarity (CKA)", fontsize=20)


def plot_cka_heatmaps(
    cka_matrices: Dict[str, npt.NDArray],
    annot: bool,
    show_cbar: bool = True,
    cbar_label: str = "CKA score",
    color_map: str = "magma",
    figsize: Tuple = (15, 5),
    ax: Optional[matplotlib.axes.Axes] = None,
) -> plt.Figure:
    """
    This function generates heatmaps for various CKA matrices to visualize the similarity between different sets of embeddings.

    Args:
        cka_matrices : Dict[str, npt.NDArray]
            Dictionary of CKA matrices where the keys are the comparison names and the values the matrices.
        annot : bool
            If True, shows the values in the heatmap cells.
        show_cbar : bool
            If True, shows the color bar.
        cbar_label : str
            Label for the color bar.
        color_map : str or matplotlib.colors.Colormap
            The palette to use for the heatmap.
        figsize : Tuple
            Size of the figure for the subplots (width, height).

    Returns: 
        fig : matplotlib.figure.Figure
            The matplotlib figure object containing the CKA heatmaps.

    Examples
    --------
    Show two runs across three layers with a shared CKA scale.

    .. code-block:: python

        from cebra_lens import plot_cka_heatmaps

        plot_cka_heatmaps({"A_v_B": [[0.4, 0.6, 0.8], [0.3, 0.5, 0.7]]},
                          annot=True, figsize=(5, 4))
    """
    return _HeatMapsPlot(
        cka_matrices=cka_matrices,
        annot=annot,
        show_cbar=show_cbar,
        cbar_label=cbar_label,
        color_map=color_map,
        figsize=figsize,
        axis=ax,
    ).plot()


class _RDMPlots:
    """Class for plotting Representational Dissimilarity Matrices (RDMs).

    Attributes:
        rdms : List[Tuple[npt.NDArray,np.float64]]
            A list of RDMs to be plotted. Each RDM should be a 2D array-like structure.
        axis : matplotlib.axes.Axes
            The axis on which to plot the RDMs. If None, a new axis will be created.
        discrete : bool
            If True, the RDMs are discrete. If False, they are continuous.
        num_bins : int
            The number of bins to use for discretizing the RDMs if they are continuous.
        labels : npt.NDArray
            An array of labels corresponding to the data labels. This is used for setting tick labels.
        titles : List[str]
            A list of titles for each RDM plot. The length of this list should match the length of `rdms`.
        metric : str
            The distance metric which was used for computing the RDMs. Default is 'correlation'.
        dataset_label : str
            The type of dataset being used for decoding (default is "visual").
        cmap : str
            The color map to use for the plotting (default is "viridis").
        figsize : Tuple[np.float64, np.float64]
            The size of the figure (width, height).
    """

    def __init__(
        self,
        rdms: List[npt.NDArray],
        axis: Optional[matplotlib.axes.Axes],
        discrete: bool = None,
        num_bins: int = None,
        labels: npt.NDArray = None,
        titles: List[str] = None,
        metric: str = "Correlation",
        dataset_label: str = None,
        cmap: str = "viridis",
        figsize: Tuple[np.float64, np.float64] = None,
    ):

        self.rdms = rdms
        if titles is None:
            titles = [f"Layer {i+1}" for i in range(len(rdms))]
            titles[-1] = "Output Layer"

        self.titles = titles
        self.metric = metric
        self.discrete = discrete
        self.dataset_label = dataset_label
        self.cmap = cmap
        self.figsize = figsize
        self.num_bins = num_bins
        self.ax = self._define_ax(axis)

        if len(self.rdms) != len(self.titles):
            raise ValueError(
                "The two lists (rdms and titles) must have the same length.")

        # Generate tick labels specific to the dataset
        if dataset_label == "visual":
            self.tick_labels = [str(i) for i in range(0, 930, 30)]
        elif self.dataset_label == "HPC":
            self.tick_positions = (np.arange(0, 34, 2) / 10
                                   )  # Ticks at 0, 0.2, 0.4,..., 1.6
            self.tick_labels = [
                "0.0",
                "0.2",
                "0.4",
                "0.6",
                "0.8",
                "1.0",
                "1.2",
                "1.4",
                "0.0",
                "0.2",
                "0.4",
                "0.6",
                "0.8",
                "1.0",
                "1.2",
                "1.4",
                "1.6",
            ]

        else:
            if discrete is None:
                raise ValueError(
                    "If dataset_label is not 'visual' or 'HPC', discrete must be specified."
                )
            if discrete == False:
                max_value = max(labels).item()
                min_value = min(labels).item()
                step_distance = (max_value - min_value) / self.num_bins
                self.tick_labels = []
                for i in range(num_bins + 1):
                    lower_bin_border = round(min_value + i * step_distance, 2)
                    self.tick_labels.append(str(lower_bin_border))

            else:
                self.tick_labels, _ = np.unique(labels, return_inverse=True)

    def _define_ax(
            self,
            axis: Optional[matplotlib.axes.Axes]) -> matplotlib.axes.Axes:
        """Define the ax on which to generate the plot.

        Args:
            axis : matplotlib.axes.Axes, optional
                A required ``matplotlib.axes.Axes``. If None, then add an axis to the current figure.

        Returns:
            A ``matplotlib.axes.Axes`` on which to generate the plot.
        """
        if axis is None:
            figsize = self.figsize or (max(6, 4 * len(self.rdms)), 6)
            self.fig, axis = plt.subplots(1, len(self.rdms), figsize=figsize,
                                          constrained_layout=True)
        else:
            self.fig = np.asarray(axis, dtype=object).flat[0].figure
        return np.atleast_1d(axis).ravel()[:len(self.rdms)]

    def plot(self):
        """Handles plotting logic.
        
        For different datasets, it sets the ticks and labels accordingly, 
        also depending on whether the RDMs are discrete or continuous.
        """

        for i, rdm in enumerate(self.rdms):
            cax = self.ax[i].imshow(rdm, cmap=self.cmap, aspect="equal")
            self.ax[i].set_title(self.titles[i], pad=10)

            if self.dataset_label == "HPC":
                # Set the x and y ticks
                self.ax[i].set_xticks(self.tick_positions * len(rdm) // 1.6 /
                                      2)  # Scale ticks to the range of data
                self.ax[i].set_yticks(self.tick_positions * len(rdm) // 1.6 /
                                      2)  # Same for y-axis

                # Set the tick labels to show 0, 0.2, ..., 1.6
                self.ax[i].set_xticklabels(self.tick_labels)
                self.ax[i].set_yticklabels(self.tick_labels)
                if i == 0:
                    self.ax[i].text(
                        -0.25,
                        0.6,
                        "Direction 1",
                        color="black",
                        fontsize=14,
                        transform=self.ax[i].transAxes,
                        rotation=90,
                    )
                    self.ax[i].text(
                        -0.25,
                        0.1,
                        "Direction 2",
                        color="black",
                        fontsize=14,
                        transform=self.ax[i].transAxes,
                        rotation=90,
                    )
                self.ax[i].text(
                    0.1,
                    -0.25,
                    "Direction 1",
                    color="black",
                    fontsize=14,
                    transform=self.ax[i].transAxes,
                )
                self.ax[i].text(
                    0.6,
                    -0.25,
                    "Direction 2",
                    color="black",
                    fontsize=14,
                    transform=self.ax[i].transAxes,
                )
            else:
                num_ticks = len(self.tick_labels)
                if self.discrete == True:
                    size = rdm.shape[0]
                    num_categories = len(self.tick_labels)
                    block_size = size / num_categories
                    tick_positions = (np.arange(num_categories) + 0.5) * block_size - 0.5

                    self.ax[i].set_xticks(tick_positions)
                    self.ax[i].set_yticks(tick_positions)
                    self.ax[i].set_xticklabels(self.tick_labels)
                    self.ax[i].set_yticklabels(self.tick_labels)
                else:
                    self.ax[i].set_xticks(
                        np.linspace(0, rdm.shape[1] - 1, num_ticks))
                    self.ax[i].set_yticks(
                        np.linspace(0, rdm.shape[0] - 1, num_ticks))
                    self.ax[i].set_xticklabels(self.tick_labels)
                    self.ax[i].set_yticklabels(self.tick_labels)

            ax = self.ax[i]
            tick_indices = np.linspace(0, len(self.tick_labels) - 1,
                                       min(9, len(self.tick_labels)), dtype=int)
            labels = np.asarray(self.tick_labels)[tick_indices]
            ax.set_xticks(ax.get_xticks()[tick_indices], labels,
                          rotation=45, ha="right")
            ax.set_yticks(ax.get_yticks()[tick_indices], labels)
            _style_axes(ax)

        self.fig.suptitle("Representational Dissimilarity Matrix (RDM)",
                          fontsize=20)
        colorbar = self.fig.colorbar(cax, ax=self.ax.tolist(),
                                     orientation="horizontal",
                                     fraction=0.08, pad=0.16,
                                     label=self.metric)
        _style_axes(colorbar.ax, despine=False)


def plot_rdm(
    rdms: Dict[str, List[npt.NDArray]],
    labels: npt.NDArray,
    discrete: bool = None,
    num_bins: int = None,
    titles: Optional[List[str]] = None,
    metric: Optional[str] = "Correlation",
    dataset_label: Optional[str] = "visual",
    cmap: Optional[str] = "viridis",
    figsize: Optional[Tuple[np.float64, np.float64]] = None,
    ax: Optional[matplotlib.axes.Axes] = None,
) -> plt.Figure:
    """Plot Representational Dissimilarity Matrices (RDMs) with given titles and metric.

    Args:
        rdms : Dict[str, List[npt.NDArray]]
            A dictionary containing for key a group name, a for values a list of models and for each layer their respective rdms and correlation to Oracle rdm matrix.
        labels : npt.NDArray
            An array of labels for the data points, used for tick labels. Default is None.
        discrete : bool, optional
            If True, the RDMs will be plotted with discrete tick labels. If False, continuous labels will be used. Default is None.
        num_bins : int, optional
            The number of bins to use for discrete tick labels if `discrete` is True. Default is None.
        titles : List[str]
            A list of titles for each RDM plot. The length of this list should match the length of `rdms`.
        metric : str, optional
            The metric used for the RDM, which will be displayed as the colorbar label. Default is "Normalized Euclidean distance".
        dataset_label : str, optional
            The label of the dataset, which determines the tick labels. Default is "visual".
            Currently supported values are "visual" and "HPC".
        cmap : str, optional
            The color map to use for the plotting.
        figsize : Tuple[np.float64,np.float64], optional
            The size of the figure (width, height). Default is None.
        ax : matplotlib.axes.Axes, optional
            The axis on which to plot the RDMs. If None, a new axis will be created.

    Returns:
        fig : matplotlib.figure.Figure
            The figure object containing the plotted RDMs.

    Examples
    --------
    Plot one matrix for two stimulus conditions.

    .. code-block:: python

        import numpy as np
        from cebra_lens import plot_rdm

        matrix = np.array([[0.0, 0.8], [0.8, 0.0]])
        plot_rdm([matrix], labels=np.array([0, 1]), discrete=True,
                 dataset_label=None, titles=["Embedding"])
    """

    return _RDMPlots(
        rdms=rdms,
        labels=labels,
        discrete=discrete,
        num_bins=num_bins,
        titles=titles,
        metric=metric,
        dataset_label=dataset_label,
        cmap=cmap,
        figsize=figsize,
        axis=ax,
    ).plot()


def plot_rdm_all(
    rdms: Dict[str, npt.NDArray],
    labels: npt.NDArray = None,
    discrete: bool = None,
    titles: Optional[List[str]] = None,
    num_bins: int = None,
    metric: Optional[str] = "Correlation",
    dataset_label: Optional[str] = None,
    cmap: Optional[str] = "viridis",
    figsize: Optional[Tuple[np.float64, np.float64]] = None,
    ax: Optional[matplotlib.axes.Axes] = None,
) -> plt.Figure:
    """Plotting function for RDMs 
    
    RDMs are inside a dictionary for which the values are 
    lists of RDMs for models for group labels.

    Args:
        rdms : Dict[str, List[npt.NDArray]]
            A dictionary where the keys are group names and the values are lists of RDM 
            matrices for each model in the group.
        labels : npt.NDArray, optional
            An array of labels for the data points, used for tick labels. Default is None.
        discrete : bool, optional
            If True, the RDMs will be plotted with discrete tick labels. If False, continuous 
            labels will be used. Default is None.
        titles : List[str], optional
            A list of titles for each RDM plot. The length of this list should match the 
            number of RDMs in `rdms`. Default is None.
        num_bins : int, optional
            The number of bins to use for discrete tick labels if `discrete` is True. 
            Default is None.
        metric : str, optional
            The metric used for the RDM, which will be displayed as the colorbar label. 
            Default is "Correlation".
        dataset_label : str, optional
            The label of the dataset, which determines the tick labels. Default is None.
        cmap : str, optional
            The color map to use for the plotting. Default is "viridis".
        figsize : Tuple[np.float64, np.float64], optional
            The size of the figure (width, height). Default is None.
        ax : matplotlib.axes.Axes, optional
            The axis on which to plot the RDMs. If None, a new axis will be created.

    Returns:
        fig : matplotlib.figure.Figure
            The figure object containing the plotted RDMs.

    Examples
    --------
    Plot the matrices from each run in a grouped RDM result.

    .. code-block:: python

        import numpy as np
        from cebra_lens import plot_rdm_all

        matrix = np.array([[0.0, 0.8], [0.8, 0.0]])
        plot_rdm_all({"trained": [[(matrix, None)]]}, labels=np.array([0, 1]),
                     discrete=True, titles=["Embedding"])
    """
    for key, data_list in rdms.items():
        for inner_list in data_list:
            # getting the rdm matrices for each layer per model in group
            values = [arr[0] for arr in inner_list]
            plot_rdm(
                rdms=values,
                labels=labels,
                discrete=discrete,
                num_bins=num_bins,
                metric=metric,
                titles=titles,
                dataset_label=dataset_label,
                cmap=cmap,
                figsize=figsize,
                ax=ax,
            )
