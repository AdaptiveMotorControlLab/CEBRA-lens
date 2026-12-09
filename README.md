# CEBRA-Lens

<img src="docs/docs/images/cebra-lens.png" title="cebra-lens" alt="cebra-lens" width="150" align="right" style="margin-top:80px;" />

[CEBRA](https://github.com/AdaptiveMotorControlLab/cebra) learns representations
of neural activity. **CEBRA-Lens** captures the input, intermediate layers,
and final embedding on the same samples so you can see how the model
organizes that activity. Two models can decode behavior equally well while
organizing trials differently. Looking across layers can reveal where trials
start to group by behavior, or where a variable becomes easier for a decoder
to read out.

## Questions you can ask

- **Where does structure emerge?** Use dissimilarity matrices and within- or
  between-condition distances to see where relationships between trials or
  stimuli become apparent.
- **How do representations change across layers and models?** Use CKA to
  compare their geometry on matched samples.
- **What information is explicitly readable at each layer?** Train a probe
  on one split and evaluate it on held-out data. A linear probe tests linear
  readout, and the included KNN decoder tests local readout.
- **What do individual units code for?** Relate unit activations to aligned
  stimuli, behavior, or neural variables to describe their selectivity.
- **How do the training objective and model family shape internal codes?**
  Compare the same measurements across objectives, model families, or runs
  on the same evaluation samples.

## 🛠️ Quick start

Follow the [installation guide](docs/docs/installation.md) to set up a Python
environment, then run the small example in the
[analysis guide](docs/docs/usage.md).

## Capture representations and choose an analysis

Pass a fitted CEBRA model and your evaluation data to capture its named layers
and final embedding. Reuse the same arrays for multiple analyses. CEBRA-Lens
does not load data: pass your own arrays, or load the demo datasets with
`cebra.datasets.init()` as the demo notebooks do.

```python
import cebra_lens as lens

representations = lens.get_representations(model, neural_data, include_input=True)
print(list(representations.layers))

embedding = representations.layers["embedding"]
labels = representations.align(condition_labels)
```

Each array has shape `(samples, features)`. `sample_indices` maps its rows back
to the original input, including when the encoder omits padding. Use `align()`
to select the corresponding rows from labels, timestamps, or other metadata.

Compare the geometry of the input and embedding with CKA. Use
`select_layers()` to plot an RDM for each on the same samples. For grouped
layer analysis, `compute_metric()` takes a dictionary that maps each group
name to one capture or a list of captures, one per run.

```python
inputs = representations.layers["input"]
similarity = lens.CKA().compare(inputs, embedding)

model_runs = {"model": representations.select_layers("input", "embedding")}
rdm_metric = lens.RDM(inputs, labels, label_types="discrete")
rdms = lens.compute_metric(model_runs, rdm_metric)
lens.plot_metric(rdms, rdm_metric, titles=["Input", "Embedding"])
```

CKA also accepts arrays with different feature counts from different models,
as long as their rows describe the same samples in the same order. For decoding,
capture each split separately and pass the selected layers and aligned targets
to `lens.decoding` or your own decoder.

Pass `session_id` when selecting a session. For solvers that align sessions
during inference, pass the neural arrays and `alignment_labels` in the same
session order. The selected session supplies the sample indices, and
`layers["input"]` contains the aligned, concatenated channels when requested.
For held-out decoding with `lens.Decoding`, supply `train_alignment_labels`
and `test_alignment_labels` separately when the target is unavailable at
inference.

## 🦓🔍 Analysis methods

- **Decoding.** Evaluate a KNN decoder on held-out data for a selected layer.
  Get per-target scores, errors, and predictions, using R² and median absolute
  error for regression or accuracy and misclassification rate for
  classification. Each label column is one target; `label_types` names each
  as regression or classification, since integer-valued targets such as frame
  indices are otherwise decoded as classes.
- **Layer visualization.** Plot individual unit activations, the first three
  embedding coordinates, or a t-SNE projection. [t-SNE analysis](https://arxiv.org/abs/2201.00005)
- **Centered Kernel Alignment (CKA).** Compare the geometry of layers on
  matched samples, including across models. [CKA example in model comparison](https://arxiv.org/abs/2210.16156)
- **Representational dissimilarity matrices (RDMs).** Plot pairwise distances
  between selected samples and, optionally, compare with a reference matrix
  based on their conditions. [Representational similarity analysis](https://www.frontiersin.org/journals/systems-neuroscience/articles/10.3389/neuro.06.004.2008/full)
- **Distance metrics.** Measure how representations vary within condition
  bins, between bins, or across repeated stimulus presentations.

Decoding, RDMs, and distances read each label column as `"continuous"` or
`"discrete"`. RDMs and distances group samples into conditions: one per value
of a discrete column, and `num_bins` equal-width bins of a continuous one.
Several columns combine into joint conditions, such as position bins by
running direction. Pass `label_types` when the inferred type is wrong:
integer-valued labels such as frame indices are otherwise read as discrete.

```python
lens.RDM(inputs, frames, label_types="continuous", num_bins=30)
lens.Distance(inputs, frames, label_types="continuous", num_bins=30,
              distance_label="interrep", repetitions=movie_repeat)
```

See the [metrics API](docs/docs/api/metrics.rst) and
[custom metric template](docs/docs/examples/metric_template.md).

## 📓 Example notebooks

### Hippocampus

Decode position on a linear track and compare representations across track
positions and running directions. [Hippocampus demo](demos/UsageDemoGENERAL.ipynb) · [Dataset study](https://www.science.org/doi/full/10.1126/science.aad1935)

![Hippocampus demo summary showing embeddings, CKA, position decoding, reference RDM correlation, and within-condition distances](docs/docs/images/hippocampus-summary.png)

### Allen visual cortex

Decode movie frames and compare representations across movie intervals and
stimulus repetitions. [Allen visual demo](demos/UsageDemoVISUAL.ipynb) · [Dataset study](https://www.nature.com/articles/s41593-019-0550-9)

![Allen visual cortex demo summary showing embeddings, CKA, frame decoding, reference RDM correlation, and within-condition distances](docs/docs/images/allen-visual-summary.png)

Both notebooks load the archived baseline and trained runs 1–4 for
single-session and multi-session CEBRA. For Unified CEBRA, they use one trained
encoder shared across all animals and one untrained control. Set
`retrain = True` to use local fits for all three model families.
[Demo data and setup](docs/docs/repo_org.md) · [Pretrained models on Zenodo](https://zenodo.org/records/15737779)

## Acknowledgements

- This repository contains code from [Eloise Habek](https://github.com/eloisehabek)'s
  semester project *Engineering software for neural representation analysis*
  (Spring 2025), which built on [Riccardo Carpineto](https://github.com/riccardoprog)'s
  semester project *Exploring nonlinear encoders for robust vision decoding*
  (Fall 2024).
- [Ananda Wolz](https://github.com/anandawolz) completed the master's thesis
  *CEBRA-Lens: Interpreting Joint-Models of Neural and Behavioral Data* (Spring 2025).
- The works were supervised by [Célia Benquet](https://github.com/CeliaBenquet) and [Mackenzie Mathis](https://github.com/MMathisLab) at the [M-Lab of Adaptive Intelligence](https://mlabofai.org).
- We thank the [DeepDraw project](https://elifesciences.org/articles/81499) for some [source code](https://github.com/amathislab/DeepDraw) and analysis methods.

## Contributing Guide

👋 Contributions are welcome.

1. **Fork the repository** and create a new branch:
   ```bash
   git checkout -b your-feature-name
   ```

2. **Make your changes** and ensure they are well-tested and well-documented.

3. **Format your Python code** with the same Black version used in CI.
   ```bash
   make format
   ```
4. **Open a Pull Request** to the `main` branch with a clear description of your changes.
