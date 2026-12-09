# 📚 Repository organization

## Demo data and models

- The [hippocampus demo](../../demos/UsageDemoGENERAL.ipynb) uses rat hippocampus
  recordings that CEBRA downloads on first use.
- The [Allen visual demo](../../demos/UsageDemoVISUAL.ipynb) uses four VISp
  recordings and features for the movie stimulus. Extract the
  [Figshare archive](https://figshare.com/s/60adb075234c2cc51fa3?file=36869049)
  and set `data_dir` in the notebook to the folder containing `allen/` if the
  notebook cannot find the data automatically.

Both demos load the published single-session and multi-session checkpoints and
fit Unified CEBRA locally when needed. The first fit can take time, especially
on CPU. Subsequent runs reuse local checkpoints. Set `retrain = True` to use
local fits for all model types. [Published checkpoints](https://zenodo.org/records/15737779)

## Repository layout

- `cebra_lens/` contains the capture, metrics, and plotting APIs.
- `demos/` contains the analysis notebooks and the [custom metric template](examples/metric_template.md).
- `docs/` contains the book pages. [Build the book locally](../README.md).
- `tests/` contains the library tests.
