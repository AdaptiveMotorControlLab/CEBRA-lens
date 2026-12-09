"""Shared fixtures for tests that fit CEBRA solvers."""

import cebra
import pytest
import torch


def _make_sessions(lengths, seed):
    generator = torch.Generator().manual_seed(seed)
    labels = [torch.linspace(0, 1, length)[:, None] for length in lengths]
    data = [
        label + torch.randn(len(label), channels, generator=generator) * 0.1
        for label, channels in zip(labels, (3, 5))
    ]
    return data, labels


def _fit_solver(architecture, regularized, data, labels):
    model = cebra.models.init(architecture,
                              num_neurons=8,
                              num_units=12,
                              num_output=4)
    dataset_type = (cebra.data.UnifiedxCEBRADataset
                    if regularized else cebra.data.UnifiedDataset)
    dataset = dataset_type(*[
        cebra.data.TensorDataset(neural, continuous=label)
        for neural, label in zip(data, labels)
    ])
    dataset.configure_for(model)
    optimizer = torch.optim.Adam(model.parameters())
    loader_kwargs = dict(num_steps=2, batch_size=12, time_offset=2)
    if regularized:
        loader = cebra.data.UnifiedContrastiveMultiObjectiveLoader(
            dataset, **loader_kwargs)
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
        scheduler = cebra.solver.LinearRampUp(
            n_splits=1,
            step_to_switch_on_reg=0,
            step_to_switch_off_reg=2,
            start_weight=0.01,
            end_weight=0.01,
            stay_constant_after_switch_off=True)
        solver.fit(loader, scheduler_regularizer=scheduler)
    else:
        loader = cebra.data.UnifiedLoader(dataset, **loader_kwargs)
        solver = cebra.solver.UnifiedSolver(
            model=model,
            criterion=cebra.models.InfoNCE(),
            optimizer=optimizer,
            tqdm_on=False,
        )
        solver.fit(loader)
    return solver


@pytest.fixture
def make_sessions():
    """Build synthetic sessions of different lengths and channel counts."""
    return _make_sessions


@pytest.fixture
def fit_session_solver():
    """Fit a small session-aligning solver for integration tests."""
    return _fit_solver
