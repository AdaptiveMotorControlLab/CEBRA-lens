"""Shared fixtures for testing CEBRA-Lens with real encoders."""

from unittest.mock import patch

import cebra
import pytest
import torch


def _initialize_for_inference(model, *args):
    # Keep CEBRA's normal inference metadata setup without running its optimizer.
    with patch.object(cebra.solver.Solver, "_get_loader", return_value=()):
        model.fit(*args)
    return model


@pytest.fixture
def make_cebra_estimator():
    """Initialize a CEBRA estimator on synthetic or supplied data."""

    def make(input_dim=10, *, data=None, **kwargs):
        if data is None:
            generator = torch.Generator().manual_seed(0)
            data = torch.rand((5, input_dim), generator=generator)
        estimator = cebra.CEBRA(device="cpu", max_iterations=1, **kwargs)
        return _initialize_for_inference(estimator, data, data[:, 0])

    return make


def _make_sessions(lengths, seed):
    generator = torch.Generator().manual_seed(seed)
    labels = [torch.linspace(0, 1, length)[:, None] for length in lengths]
    data = [
        label + torch.randn(len(label), channels, generator=generator) * 0.1
        for label, channels in zip(labels, (3, 5))
    ]
    return data, labels


def _initialize_session_solver(architecture, regularized, data, labels):
    model = cebra.models.init(architecture, num_neurons=8, num_units=12, num_output=4)
    dataset_type = (
        cebra.data.UnifiedxCEBRADataset if regularized else cebra.data.UnifiedDataset
    )
    dataset = dataset_type(
        *[
            cebra.data.TensorDataset(neural, continuous=label)
            for neural, label in zip(data, labels)
        ]
    )
    dataset.configure_for(model)
    optimizer = torch.optim.Adam(model.parameters())
    loader_kwargs = dict(num_steps=1, batch_size=12, time_offset=2)
    if regularized:
        loader = cebra.data.UnifiedContrastiveMultiObjectiveLoader(
            dataset, **loader_kwargs
        )
        config = cebra.solver.MultiObjectiveConfig(loader)
        config.set_slice(0, 4)
        config.set_loss("FixedCosineInfoNCE", temperature=1.0)
        config.set_distribution("unified_time_delta", time_delta=2)
        config.push()
        config.finalize()
        solver = cebra.solver.UnifiedSolverxCEBRA(
            model=model,
            criterion=config.criterion,
            optimizer=optimizer,
            feature_ranges=config.feature_ranges,
            renormalize=True,
            regularizer=cebra.models.jacobian_regularizer.JacobianReg(),
            use_sam=False,
            tqdm_on=False,
        )
    else:
        loader = cebra.data.UnifiedLoader(dataset, **loader_kwargs)
        solver = cebra.solver.UnifiedSolver(
            model=model,
            criterion=cebra.models.InfoNCE(),
            optimizer=optimizer,
            tqdm_on=False,
        )
    return _initialize_for_inference(solver, loader)


@pytest.fixture
def make_sessions():
    """Build synthetic sessions of different lengths and channel counts."""
    return _make_sessions


@pytest.fixture
def initialize_session_solver():
    """Initialize a session-aligning solver for inference tests."""
    return _initialize_session_solver
