"""Collect reusable, sample-aligned representations from fitted CEBRA models."""

from dataclasses import dataclass
from typing import Dict, Optional, Type

import numpy as np
import torch

from . import utils_wrapper
from .activations import get_activations_model


def _array(value):
    return value.detach().cpu().numpy() if torch.is_tensor(
        value) else np.asarray(value)


@dataclass
class Representations:
    """Named arrays of shape (samples, features), sharing one sample grid."""

    layers: Dict[str, np.ndarray]
    sample_indices: np.ndarray
    input_sample_count: int

    def align(self, values) -> np.ndarray:
        """Select the corresponding rows from labels or other per-sample data.

        Examples
        --------
        Select the labels that correspond to a capture from the same input.

        .. code-block:: python

            layer_labels = captured.align(condition_labels)
        """
        values = _array(values)
        if values.ndim == 0 or len(values) != self.input_sample_count:
            raise ValueError("Expected one row per original input sample.")
        return values[self.sample_indices]

    def select_layers(self, *names: str) -> "Representations":
        """Reuse the named layers in the given order on the same sample grid.

        Examples
        --------
        Compare the saved input and output when the capture includes both.

        .. code-block:: python

            selected = captured.select_layers("input", "embedding")
        """
        if not names or len(set(names)) != len(names):
            raise ValueError("Select at least one layer and name each layer once.")
        return Representations(
            {name: self.layers[name] for name in names},
            self.sample_indices,
            self.input_sample_count,
        )


def get_representations(
    model,
    data,
    *,
    session_id: Optional[int] = None,
    alignment_labels=None,
    layer_type: Optional[Type[torch.nn.Module]] = None,
    include_input: bool = False,
    pad_before_transform: bool = True,
) -> Representations:
    """Collect named layers and the final embedding for one set of inputs.

    By default, capture convolutional layers for convolutional encoders and
    linear layers for per-sample encoders. The returned arrays all use the
    final embedding's sample grid, including when inference omits edge padding.
    A CEBRA estimator uses its own padding setting.

    For Unified CEBRA, provide per-session arrays and alignment labels.
    Sample indices refer to the selected reference session. With
    `include_input=True`, the input is the concatenated neural data after
    session alignment. For other CEBRA models, it is the input array.

    Examples
    --------
    Fit a small model and compare one layer with its embedding.

        >>> import cebra
        >>> import cebra_lens as lens
        >>> import numpy as np
        >>> neural = np.random.default_rng(0).normal(size=(64, 4)).astype(np.float32)
        >>> behavior = neural[:, 0]
        >>> model = cebra.CEBRA(model_architecture="offset10-model", device="cpu",
        ...                     max_iterations=2, batch_size=8, output_dimension=3,
        ...                     pad_before_transform=False)
        >>> _ = model.fit(neural[:32], behavior[:32])
        >>> captured = lens.get_representations(model, neural[32:], include_input=True)
        >>> embedding = captured.layers["embedding"]
        >>> labels = captured.align(behavior[32:])
        >>> embedding.shape, labels.shape
        ((23, 3), (23,))
        >>> similarity = lens.CKA().compare(captured.layers["net.0"], embedding)
    """
    unified = utils_wrapper._is_unified(model)
    if unified and (session_id is None or alignment_labels is None):
        raise ValueError(
            "Unified capture requires session_id and per-session alignment labels."
        )
    encoder = utils_wrapper._get_encoder(model, session_id)
    input_count = len(data[session_id]) if unified else len(data)
    if layer_type is None:
        conv = any(
            isinstance(module, torch.nn.Conv1d)
            for module in encoder.modules())
        layer_type = torch.nn.Conv1d if conv else torch.nn.Linear

    captured = get_activations_model(model,
                                     data,
                                     labels=alignment_labels,
                                     session_id=session_id,
                                     pad_before_transform=pad_before_transform,
                                     layer_type=layer_type,
                                     named_layers=True)
    output_count = captured["embedding"].shape[1]
    start = 0
    if output_count != input_count:
        offset = encoder.get_offset()
        if output_count != input_count - len(offset) + 1:
            raise ValueError(
                "Embedding rows do not match the encoder's input sample grid.")
        start = offset.left
    indices = np.arange(start, start + output_count)

    layers = {}
    if include_input:
        raw = model.aligned_inputs(data, alignment_labels,
                                   session_id) if unified else data
        layers["input"] = _array(raw)[indices]
    layers.update(
        (name, activation.T) for name, activation in captured.items())
    return Representations(layers, indices, input_count)
