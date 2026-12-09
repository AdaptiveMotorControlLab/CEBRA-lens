# 🛠️ Installation

Create an environment with Python 3.12 and activate it.

```bash
conda create -n cebra-lens python=3.12
conda activate cebra-lens
```

Choose the CPU or CUDA build for your machine using the
[PyTorch installation selector](https://pytorch.org/get-started/locally/).
If you are loading checkpoints you trained yourself, use the package versions
from the training environment when possible.

From the root of the CEBRA-Lens checkout, install the package. Its dependencies
include CEBRA 0.7.0 or newer.

```bash
python -m pip install -e .
```

To run the example notebooks, install the CEBRA dataset and demo extras in
the same environment and launch Jupyter from the checkout.

```bash
python -m pip install 'cebra[datasets,demos]>=0.7.0'
jupyter lab
```

Select that environment as the notebook kernel. Check GPU access inside the
kernel with `torch.cuda.is_available()`. The demos use CUDA when it is available.

See the [analysis guide](usage.md) for a small runnable example and
[repository organization](repo_org.md) for demo data and checkpoints.
