"""Functions to retrieve and handle layer activations"""

from typing import Dict, List, Optional, Tuple, Type

import cebra
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn

from cebra_lens import utils_wrapper



def _cut_array(array: npt.NDArray,
               cut_indices: Tuple[np.int64, np.int64]) -> npt.NDArray:
    """Slices the input array based on the provided cut indices.
    
    This is used to remove the padding from activations in `get_activations_model`.
    
    Args:
        array : numpy.ndarray
            The input array to be sliced.
        cut_indices : Tuple[np.int64, np.int64]
            A tuple containing two integers, start and end indices for slicing.

    Returns:
        npt.NDArray
            The sliced array. If both start and end indices are 0, the whole array is returned.
    """

    start, end = cut_indices
    if start == 0 and end == 0:
        # If both start and end are 0, take the whole array
        return array

    end_idx = None if end == 0 else end

    # Construct a slicing tuple like [:, :, ..., start:end_idx] to slice along the last axis
    slicers = [slice(None)] * (array.ndim - 1) + [slice(start, end_idx)]
    return array[tuple(slicers)]

def get_cut_indices(
    model_: cebra.integrations.sklearn.cebra.CEBRA,
    layer_type: Type[nn.Module],
    conv_layer_info: Optional[List[int]] = [],
) -> List[Tuple[int, int]]:
    """Compute indices for removing padding from activation layers.

    Args:
        model_ : cebra.integrations.sklearn.cebra.CEBRA
            CEBRA model instance.
        layer_type : Type[nn.Module]
            The type of layer whose activations were extracted.
        conv_layer_info : Optional[List[int]]
            A list of the kernel sizes for the convolutional layers extracted, needed for receptive field calculation.

    Returns:
        cut_indices: List[Tuple[int,int]]
            A list of tuples, a tuple for each activation layer, where the first element is the amount of elements which need to be removed from the beginning and the abs(last element) the amount needed to be remove from the end.
            Example:
            cut_indices = [(4,-4), (3,-3), (2,-2), (1,-1), (0,0), (0,0)]

    Examples
    --------
    Find the crop for each convolutional layer of a fitted offset encoder.

    .. code-block:: python

        from torch import nn
        from cebra_lens import get_cut_indices

        encoder = model.solver_._get_model(session_id=None)
        kernels = [layer.kernel_size[0] for layer in encoder.modules()
                   if isinstance(layer, nn.Conv1d)]
        cuts = get_cut_indices(encoder, nn.Conv1d, kernels)
    """
    cut_indices = []
    offset = model_.get_offset()
    if layer_type == nn.Conv1d:
        # fix it so it's using only model_
        reduction = len(offset) - 1
        for k in conv_layer_info:
            reduction = max(0, reduction - (k - 1))
            left = reduction // 2  # lower
            right = reduction - left
            if offset.left > offset.right:
                right = left
                left = reduction - right
            cut_indices.append((left, -right))
        # add for output layer
        cut_indices.append((0, 0))
    elif layer_type == None:
        raise NotImplementedError(
            "Padding handling not implemented to handle activations for all layer types.",
            "Set layer_type to nn.Conv1d to use the default padding handling.")
    else:
        # need to analyze the padding from the last output of Conv1 and apply the same cut
        raise NotImplementedError(
            f"Padding handling not implemented for {layer_type}.")
    return cut_indices


def get_activations_model(
    model: cebra.integrations.sklearn.cebra.CEBRA,
    data: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    session_id: int = None,
    pad_before_transform: bool = True,
    activations_keys_prefix: str = "model",
    instance: int = 0,
    layer_type: Type[nn.Module] = nn.Conv1d,
    *,
    named_layers: bool = False,
) -> Dict[str, npt.NDArray]:
    """Extract activations from a single model layer.
    
    This function extracts activations from the specified layer of 
    a model and stores them in a dictionary.

    Args:
        model : cebra.integrations.sklearn.cebra.CEBRA
            The cebra model from which to extract activations.
        data : torch.Tensor
            Input of shape (samples, features). For unified solvers, pass a list
            containing one input array per session.
        labels : list of arrays, optional
            One alignment-label array per session for unified solvers.
        session_id : int, optional
            Reference session for unified solvers, or model index for multi-session solvers.
            For single-session, no need to input it.
        pad_before_transform : bool
            Keep one output per reference sample for unified solvers by padding edges.
            A CEBRA estimator uses its own padding setting.
        instance : int
            The instance number for the model, used to differentiate between models from the same model category.
        layer_type : Type[nn.Module]
            The type of layer to extract activations from. None means it extracts activations from all layers.
            Default is nn.Conv1d, which is the most common layer type used in CEBRA models.
        named_layers : bool
            Return module paths and the final "embedding", all in (features, samples)
            format on the final embedding's sample grid.

    Returns:
        activations : Dict[str, npt.NDArray]
            A dictionary containing the activations from the layers of the model. Where the keys are str 'model_label_instance_layer_num , and the values are the activations for that model instance and layer. E.g.  {'model1_layer_1': [0.1, 0.2], 'model1_layer_2': [0.3, 0.4]}
    
    Notes:
        If the model includes padding, the padding is removed from the activations for easier downstream use.

    Examples
    --------
    Extract the named convolutional layers and output of a fitted model.

    .. code-block:: python

        from cebra_lens import get_activations_model

        layers = get_activations_model(model, neural_data, named_layers=True)
        embedding = layers["embedding"].T
    """

    activations = {}
    encoder = utils_wrapper._get_encoder(model, session_id)
    unified = utils_wrapper._is_unified(model)
    aligned = unified or named_layers
    hook_encoder = encoder
    if aligned:
        if any(
                isinstance(module, cebra.models.ResampleModelMixin)
                for module in encoder.modules()):
            raise NotImplementedError(
                "Layer activations for resampling encoders require a sample mapping."
            )
        if isinstance(encoder,
                      cebra.models.multiobjective.SubspaceMultiobjectiveModel):
            hook_encoder = encoder.module
        if len(encoder.get_offset()) > 1 and layer_type is not nn.Conv1d:
            raise NotImplementedError(
                "Temporal alignment for activations requires nn.Conv1d.")

    hook_kwargs = {}
    if aligned:
        hook_kwargs.update(include_output=False, named_layers=named_layers)
    activations, handles, conv_layer_info = _attach_hooks(
        activations=activations,
        model=hook_encoder,
        activations_keys_prefix=activations_keys_prefix,
        instance=instance,
        layer_type=layer_type,
        **hook_kwargs,
    )
    try:
        embedding = utils_wrapper.transform(
            model=model,
            data=data,
            label=labels,
            session_id=session_id,
            pad_before_transform=pad_before_transform)
    finally:
        for handle in handles:
            handle.remove()

    if aligned:
        if layer_type is nn.Conv1d:
            cut_indices = get_cut_indices(encoder, layer_type, conv_layer_info)
        else:
            cut_indices = [(0, 0)] * len(handles)
        for (key, chunks), cut in zip(activations.items(), cut_indices):
            if not chunks:
                raise ValueError(f"{key} was not evaluated during inference.")
            if chunks[0].ndim == 2:
                layer = np.concatenate(chunks, axis=0).T
            else:
                layer = np.concatenate(
                    [_cut_array(chunk[0], cut) for chunk in chunks], axis=1)
            if layer.shape[1] != len(embedding):
                raise ValueError(f"{key} does not align with the embedding.")
            activations[key] = layer
        output_key = (
            "embedding" if named_layers else
            f"{activations_keys_prefix}_{instance}_layer_{len(handles) + 1}")
        if torch.is_tensor(embedding):
            embedding = embedding.detach().cpu().numpy()
        activations[output_key] = embedding.T
        return activations

    pad_before_transform = getattr(model, "pad_before_transform",
                                   pad_before_transform)
    if pad_before_transform:
        cut_indices = get_cut_indices(encoder, layer_type, conv_layer_info)
    else:
        cut_indices = [(0, 0)] * len(handles)
    # for any activation that was captures in time chunks:
    # remove the padding from each chunk using cut indices,
    # then, concatenate them along the time axis
    for i, (key, batch_list) in enumerate(list(activations.items())):
        if not isinstance(batch_list, list):
            continue
        sliced_chunks = [
            _cut_array(chunk, cut_indices[i])
            for chunk in batch_list
        ]
        # now every chunk.shape == (1, channels, time)
        axis = sliced_chunks[0].ndim - 1
        activations[key] = np.concatenate(sliced_chunks, axis=axis)
    # squeeze (1, channels, time) to (channels, time), so downstream tools (e.g., k‑NN regression) receive the 2D array they require
    for key, arr in list(activations.items()):
        if arr.ndim == 3 and arr.shape[0] == 1:
            activations[key] = arr[0]

    return activations


def process_activations(
    models: Dict[str, List[cebra.integrations.sklearn.cebra.CEBRA]],
    data: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    session_id: int = None,
    pad_before_transform: bool = True,
    activations: Optional[Dict[str, npt.NDArray]] = None,
    layer_type: Type[nn.Module] = None,
) -> Dict[str, npt.NDArray]:
    """Extracts activations from multiple models and stores them in a dictionary.
    
    This function demonstrates how to use the `get_activations_model` function by extracting activations from multiple models
    and storing them in a dictionary.

    Args:
        models : Dict[str, List[ cebra.integrations.sklearn.cebra.CEBRA]]
            A dictionary containing different sets of models.
        data : torch.Tensor
            The input data for which activations are to be extracted. Shape of samples X channels (neurons).
        session_id : int
            The session identifier used for selecting the appropriate model in multi-session solvers.
        activations : Dict[str, npt.NDArray]
            A dictionary to store the activations. If passed as an argument, the new keys will be concatenated to the existing dictionary.
        layer_type : Type[nn.Module]
            The type of layer from which to extract activations (e.g., nn.Conv1d).

    Returns:
        activations : Dict[str, npt.NDArray]
            A dictionary containing the activations from all the models passed as input. A dictionary where keys are strings in the format 'model_identifier_layer_num' and values are activations.

    Examples
    --------
    Collect a flat dictionary of convolutional activations for each run.

    .. code-block:: python

        from torch import nn
        from cebra_lens import process_activations

        layers = process_activations({"trained": [model_a, model_b]},
                                     neural_data, layer_type=nn.Conv1d)
    """

    if activations is None:
        activations = {}
    for model_name, instances in models.items():
        for i, model in enumerate(instances):
            activations.update(
                get_activations_model(
                    model=model,
                    data=data,
                    labels=labels,
                    session_id=session_id,
                    pad_before_transform=pad_before_transform,
                    activations_keys_prefix=model_name,
                    instance=i,
                    layer_type=layer_type,
                ))

    return activations


# Function to create a hook that stores the activations in the dictionary
def _get_activation(activations_keys_prefix: str, activations: Dict):
    """Creates a forward hook to capture activations from a model layer.
    
    This function returns a hook that captures the output of a model layer during the forward pass and stores it in a dictionary.
    
    Args:
        activations_keys_prefix : str
            The prefix to use for the activation key, corresponding to the type of model (eg. "single", "multi").
        activations : Dict
            A dictionary to store the activations. The key will be the name of the layer, and the value will be the activations.
    
    Returns:
        hook : function
            A forward hook function that captures the activations.
        activations : Dict
            The dictionary where the activations will be stored. The key is the name of the layer, and the value is the activations.
    """
    activations.setdefault(activations_keys_prefix, [])
    def hook(model, input, output):
        arr = output.detach().cpu().numpy()
        activations[activations_keys_prefix].append(arr)

    return hook, activations


#NOTE(celia): this function is not super flexible to handle different layer types,
# but it is a good starting point.
def _attach_hooks(
    activations: Dict[str, npt.NDArray],
    model: cebra.integrations.sklearn.cebra.CEBRA,
    activations_keys_prefix: str,
    instance: int,
    layer_type: Type[nn.Module] = None,
    include_output: bool = True,
    named_layers: bool = False,
):
    """Attaches forward hooks to the specified layers of a given model to capture activations.
    
    This function attaches hooks to the specified layers of the model to capture 
    activations during the forward pass.

    Args:
        activations : Dict[str, npt.NDArray]
            A dictionary to store the activations. Please refer to ``activations`` returned by ``get_activations_model``.
        model : cebra.integrations.sklearn.cebra.CEBRA
            The model to which hooks will be attached.
        activations_keys_prefix : str
            A base name for the activation keys (e.g., "single", "multi") so that the keys are 
            unique for each model instance. The keys will be in the format 
            '{activations_keys_prefix}_{instance}_layer_{num_layer}'.
        instance : int
            The instance number for the model, used to differentiate between models from the same model category.
        layer_type : Type[nn.Module]
            The type of layer from which to extract activations (e.g., nn.Conv1d).

    Returns:
        activations : Dict[str, npt.NDArray]
            The updated dictionary containing the activations captured by the hooks. Please refer to ``activations`` returned by ``get_activations_model``.
    """

    handles, conv_layer_info = [], []
    names = {
        module: name
        for name, module in model.named_modules()
    } if named_layers else {}
    layers = list(model.net)
    for i, layer in enumerate(layers):
        if include_output and i == len(layers) - 1:
            selected = [layer]
        elif layer_type is None:
            selected = layer.modules()
        else:
            selected = (module for module in layer.modules()
                        if isinstance(module, layer_type))
        for module in selected:
            key = (
                names[module] if named_layers else
                f"{activations_keys_prefix}_{instance}_layer_{len(handles) + 1}"
            )
            if named_layers and key in activations:
                continue
            hook, _ = _get_activation(key, activations)
            handles.append(module.register_forward_hook(hook))
            if layer_type is nn.Conv1d and isinstance(module, nn.Conv1d):
                conv_layer_info.append(module.kernel_size[0])

    return activations, handles, conv_layer_info


def aggregate_activations(
    activations: Dict[str, npt.NDArray], ) -> Dict[str, npt.NDArray]:
    """Aggregate activations by model identifier aka instance.
    
    This function takes a dictionary of activations where the keys are strings containing model identifiers and layer information,
    and the values are the corresponding activations. It aggregates the activations by model identifier, ignoring the layer information.

    Args:
        activations : Dict[str, npt.NDArray]
            A dictionary where keys are strings in the format 'model_identifier_layer_num' and values are activations.

    Returns:
        Dict[str, npt.NDArray]
            A dictionary where keys are model identifiers and values are lists of activations corresponding to those model identifiers.


    Examples
    --------
    Combine successive layers of an existing activation dictionary.

    .. code-block:: python

        import numpy as np
        from cebra_lens import aggregate_activations

        by_run = aggregate_activations({
            "model_0_layer_1": np.zeros((3, 12)),
            "model_0_layer_2": np.ones((2, 12)),
        })
        first_layer, second_layer = by_run["model_0"]
    """

    aggregated_activations = {}

    for key, value in activations.items():
        model_identifier = key.rsplit("_layer", 1)[0]

        if model_identifier not in aggregated_activations:
            aggregated_activations[model_identifier] = []

        aggregated_activations[model_identifier].append(value)
    return aggregated_activations


def get_activations(
    models: Dict[str, List[cebra.integrations.sklearn.cebra.CEBRA]],
    data: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    session_id: int = None,
    pad_before_transform: bool = True,
    activations: Optional[Dict[str, npt.NDArray]] = None,
    layer_type: Optional[Type[nn.Module]] = nn.Conv1d,
) -> Dict[str, npt.NDArray]:
    """Extract and organize activations from models.

    Args:
        models : Dict[str, List[CEBRA]]
            Dictionary of models categorized by label.
        data : torch.Tensor
            Input tensor for the models, shape (samples, features).
        session_id : int
            Session identifier used for selecting the appropriate model.
        activations : Dict[str, npt.NDArray], optional
            Optional dictionary to store activations.
        layer_type : Type[nn.Module], optional
            Optional layer type (e.g., nn.Conv1d) to extract specific activations.

    Returns:
        Dict[str, npt.NDArray]
            Dictionary with model label prefixes as keys and lists of activation arrays as values.

    Examples
    --------
    Collect grouped convolutional activations from two fitted models on the same data.

    .. code-block:: python

        from cebra_lens import get_activations

        runs = get_activations({"trained": [model_a, model_b]}, neural_data)
        first_run = runs["trained"][0]
    """
    activations = activations or {}

    aggregated_activations = aggregate_activations(
        process_activations(
            models=models,
            data=data,
            labels=labels,
            session_id=session_id,
            pad_before_transform=pad_before_transform,
            activations=activations,
            layer_type=layer_type,
        ))

    activations_dict = {}
    for key, value in aggregated_activations.items():
        prefix = "_".join(key.split("_")[:-1])
        activations_dict.setdefault(prefix, []).append(value)

    return activations_dict
