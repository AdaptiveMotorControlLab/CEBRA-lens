# 📚 Repository organization

## Demo data and models

- The [hippocampus demo](../../demos/UsageDemoGENERAL.ipynb) uses rat hippocampus
  recordings that CEBRA downloads on first use. Unified CEBRA aligns
  animals by position and running direction.
- The [Allen visual demo](../../demos/UsageDemoVISUAL.ipynb) uses four VISp
  recordings and features for the movie stimulus. Extract the
  [Figshare archive](https://figshare.com/s/60adb075234c2cc51fa3?file=36869049)
  and set `data_dir` in the notebook to the folder containing `allen/` if the
  notebook cannot find the data automatically.

Both demos load the published single-session and multi-session checkpoints.
Unified CEBRA uses one trained encoder shared across all four animals and
one untrained control. The first local fit can take time, especially on CPU.
Subsequent runs reuse the saved checkpoints. Set `retrain = True` to use local
fits for all model types. [Published checkpoints](https://zenodo.org/records/15737779)

Both demos end with a summary figure and save a PNG for the
[documentation home page](../../README.md).

## Repository layout

- `cebra_lens/` contains the capture, metrics, and plotting APIs.
- `demos/` contains the analysis notebooks and the [custom metric template](examples/metric_template.md).
- `docs/` contains the book pages. [Build the book locally](../README.md).
- `tests/` contains the library tests.
