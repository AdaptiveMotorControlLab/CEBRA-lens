# 📊 Analyze a representation

## Run a first analysis

This example fits a small CEBRA model on synthetic data and compares the
geometry of the neural input and the embedding on held-out samples. With a
fitted model of your own, start at `get_representations()` and pass your
evaluation data as an array of shape `(samples, features)`.

```python
import cebra
import cebra_lens as lens
import numpy as np

rng = np.random.default_rng(42)
position = rng.uniform(-1, 1, 128).astype(np.float32)
neural = rng.normal(size=(128, 6)).astype(np.float32)
neural[:, :3] += position[:, None]

model = cebra.CEBRA(
    model_architecture="offset10-model",
    device="cpu",
    max_iterations=10,
    batch_size=8,
    output_dimension=3,
    pad_before_transform=False,
).fit(neural[:96], position[:96])

captured = lens.get_representations(model, neural[96:], include_input=True)
embedding = captured.layers["embedding"]
conditions = captured.align(position[96:] > 0)
similarity = lens.CKA().compare(captured.layers["input"], embedding)
```

Every captured layer uses the final embedding's sample grid. For temporal
encoders, the grid can omit edge samples. Use `captured.sample_indices` to
trace rows back to the evaluation input and `align()` to select labels or
timestamps on that grid. List the available layer names with
`list(captured.layers)`.

## Choose layers, metrics, and comparisons

For grouped analysis, a model group can hold one capture or a list of runs.
Use `select_layers()` to set the layers and their order. For example, plot
the dissimilarity matrices for two layers on the same evaluation samples.

```python
runs = {"model": captured.select_layers("input", "embedding")}
metric = lens.RDM(captured.layers["input"], conditions, is_discrete_labels=True)
rdms = lens.compute_metric(runs, metric)
lens.plot_metric(rdms, metric, titles=["Input", "Embedding"])
```

To compare models with CKA, capture both on the same evaluation samples in
the same order. Grouped CKA pairs layers by their selected order, so layers
can have different names or widths. The sample indices track positions
within each input. You supply the correspondence between models' inputs.

For held-out decoding, capture the training and test splits separately.
Pass the selected layers and their aligned targets to `lens.decoding()` or
to a probe you fit yourself. Decoding scores describe how readable a variable
is for the chosen probe. Use the same split and probe to compare layers.

## Analyze multiple sessions

Pass `session_id` to select the session of interest. For a solver that aligns
sessions during inference, pass one array and one set of `alignment_labels`
per session in the same order. The capture uses the selected reference
session's sample indices. For held-out decoding, use alignment variables that
would be available at inference.

See [Metrics](api/metrics.rst) for CKA, RDMs, decoding, distances, and t-SNE.
For a new metric, start with the [custom metric template](examples/metric_template.md).
