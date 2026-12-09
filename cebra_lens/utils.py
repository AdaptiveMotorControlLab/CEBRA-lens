import pathlib
from typing import Any, Dict, List, Union

import cebra
import numpy as np
import numpy.typing as npt
import torch
from torch import nn
from tqdm import tqdm

from .quantification.cka_metric import CKA
from .quantification.decoder import Decoding
from .quantification.rdm_metric import RDM
from .quantification.tsne import Tsne
from .representations import Representations
from .utils_allen import get_datasets as get_datasets_visual
from .utils_hpc import get_datasets as get_datasets_hpc


def get_data(
    dataset_label: str = None, session_id: int = None
) -> list[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
    """Returns datasets based on the specified dataset label. If you are using a non standard dataset, you can add a new data loading function add it here.

    Args:
        dataset_label : str
            The label of the dataset to load. Options are "visual" or "HPC".
        session_id : int, optional
            The session ID for the multisession datasets. This is used to load specific sessions of the dataset.

    Returns:
        list[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]
            A list containing the datasets: train_data, test_data, train_label, test_label.

    Examples
    --------
    Load the demo train and test splits after configuring the CEBRA data directory.

    .. code-block:: python

        from cebra_lens import get_data

        train, test, train_labels, test_labels = get_data("visual")
    """

    if dataset_label == "visual":
        return get_datasets_visual(session_id=session_id)
    elif dataset_label == "HPC":
        return get_datasets_hpc(session_id=session_id)
    else:
        raise ValueError(
            f"Dataset label {dataset_label} is not recognized. Please use 'visual' or 'HPC', or add data loading function here."
        )


def _metric_input(run, metric_class):
    if not isinstance(run, Representations) or isinstance(metric_class, Tsne):
        return run
    if isinstance(metric_class, Decoding):
        raise TypeError(
            "Grouped Decoding expects fitted models. Use decoding() with "
            "selected layers and aligned targets from train and test captures."
        )
    if isinstance(metric_class, RDM):
        return list(run.layers.values())
    return [layer.T for layer in run.layers.values()]


def compute_metric(
    model_data: Dict[str, Union[Representations, List[Any]]],
    metric_class: Any,
    **kwargs,
) -> Dict[str, npt.NDArray[Any]]:
    """Computes metrics for each model using a provided metric class.

    Args:
        model_data : dict
            Map each group to a capture or a list of runs. For layer metrics,
            runs can be ``Representations`` or the usual activation arrays.
            Use ``select_layers()`` to choose the layers and their order.
            For CKA, layers are paired by position and captures must refer to
            the same samples in the same order.
        metric_class : object
            Object with a `compute` method that takes a single data sample and returns a computed metric.
        output_only : bool, optional
            This is relevant for class Decoding, which can compute the metric only for the output layer.
            If True, the metric class will compute the metric only for the output layer.
        bool_oracle : bool, optional
            This is relevant for class RDM, which can compute along side the RDMs also the correlation between the RDMs and the Oracle RDM.

    Returns:
        Dict[str, npt.NDArray]
            Dictionary mapping model labels to arrays of computed metric values.

    Examples
    --------
    Compare the final embeddings of two captures on the same samples.

    .. code-block:: python

        import cebra_lens as lens

        groups = {"a": capture_a.select_layers("embedding"),
                  "b": capture_b.select_layers("embedding")}
        scores = lens.compute_metric(groups, lens.CKA([("a", "b")]))
    """
    result_dict = {}

    if isinstance(metric_class, Decoding) and not isinstance(model_data, Dict):
        raise ValueError(
            "model_data should be a dictionary mapping model grouns to lists of model data."
        )

    groups = {
        name: [runs] if isinstance(runs, Representations) else runs
        for name, runs in model_data.items()
    }

    if isinstance(metric_class, CKA):
        activations = {
            name: [_metric_input(run, metric_class) for run in runs]
            for name, runs in groups.items()
        }
        for comparison in tqdm(metric_class.comparisons):
            captures = [
                run
                for name in comparison
                for run in groups[name]
                if isinstance(run, Representations)
            ]
            if captures and any(
                not np.array_equal(run.sample_indices, captures[0].sample_indices)
                for run in captures[1:]
            ):
                raise ValueError(
                    "Grouped CKA requires captures with matching sample indices."
                )
            cka_matrix = metric_class.compute(activations, comparison)
            result_dict[f"{comparison[0]}_v_{comparison[1]}"] = cka_matrix

    else:
        for group_name, samples in groups.items():

            computed_values = [
                metric_class.compute(_metric_input(sample, metric_class), **kwargs)
                for sample in tqdm(samples, desc=f"Processing {group_name}")
            ]
            if not isinstance(metric_class, RDM):
                computed_values = np.array(computed_values)

            result_dict[group_name] = computed_values

        metric_class.output_information()

    return result_dict


def plot_metric(
    data_dict: Union[Dict[str, npt.NDArray[Any]], npt.NDArray],
    metric_class: object,
    group_name: str = "Model group",
    **kwargs,
) -> None:
    """Plots metrics for each model using a provided metric class.

    Args:
        data_dict : Union[Dict[str, npt.NDArray[Any]], npt.NDArray]
            Dictionary mapping model labels to arrays of computed metric values or metric values for a single model.
        metric_class : object
            Object with a `plot` method that takes a single data sample and returns a plot.
        group_name : str, optional
            This is relevant is the user wants to plot data from a single model, so we can transform it into a dictionary form which is acceptable. Here the group_name will be a placeholder group label values for the single model. Default is "Model group".

    Examples
    --------
    Plot the results of a grouped CKA comparison.

    .. code-block:: python

        from cebra_lens import CKA, plot_metric

        plot_metric({"first_v_second": [[0.8, 0.9]]}, CKA(), annot=True)
    """
    if not isinstance(data_dict, Dict) and not isinstance(metric_class, Tsne):
        if isinstance(metric_class, RDM):
            data_dict = {group_name: data_dict}
        else:
            raise ValueError(
                "data_dict should be a dictionary mapping model groups to lists of model data."
            )
    return metric_class.plot(data_dict, **kwargs)


def model_loader(
    model_dir: str,
    groups: Dict[str, str] = {},
    backend: str = "torch",
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, List[cebra.integrations.sklearn.cebra.CEBRA]]:
    """Load and categorize CEBRA models from a directory.

    Parameters
    ----------
    model_dir : str
        Directory containing model ``.pt`` or ``.pth`` files.
    groups : dict of str to str, optional
        Map model filenames without extensions to group labels. Each
        unlisted model uses its filename stem as its group label.
    backend : str, optional
        Checkpoint backend passed to CEBRA.
    device : str or torch.device, optional
        Device on which to load the models.

    Returns
    -------
    dict of str to list of CEBRA
        Loaded CEBRA models grouped by label.

    Examples
    --------
    Map checkpoints from different runs to the same group::

        groups = {
            "allen_single_session_mouse4_0k_UT_torch": "single_UT",
            "allen_multi_session_10k_2_torch": "multi_TR",
            "allen_multi_session_10k_3_torch": "multi_TR",
        }
    """
    models_folder_path = pathlib.Path(model_dir)
    if not models_folder_path.exists():
        raise FileNotFoundError(f"Folder {models_folder_path} not found.")

    models = {}
    for file in models_folder_path.iterdir():
        if str(file).endswith((".pt", ".pth")):
            loaded_model = cebra.CEBRA.load(
                file, backend=backend, map_location=torch.device(device)
            ).to(device)
            key = groups.get(file.stem, file.stem)
            models.setdefault(key, []).append(loaded_model)
            print(f"Model {file.stem} loaded successfully.")

    return models
