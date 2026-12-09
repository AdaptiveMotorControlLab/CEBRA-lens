"""Shared model doubles for testing the CEBRA-Lens inference boundary."""

from unittest.mock import MagicMock

import cebra
import pytest
import torch
from torch import nn


class _TestEncoder(nn.Module):
    """Small PyTorch encoder whose layers can be hooked by the Lens tests."""

    def __init__(self, input_dim, output_dim, architecture):
        super().__init__()
        self.temporal = architecture == "offset10-model"
        if self.temporal:
            self.net = nn.Sequential(
                nn.Conv1d(input_dim, 6, kernel_size=5),
                nn.Conv1d(6, output_dim, kernel_size=6),
            )
        else:
            self.net = nn.Sequential(nn.Linear(input_dim, output_dim))

    def get_offset(self):
        return cebra.data.Offset(5, 5) if self.temporal else cebra.data.Offset(0, 1)

    @torch.no_grad()
    def embed(self, data, pad_before_transform, batch_size):
        samples = torch.as_tensor(data, dtype=torch.float32)
        if not self.temporal:
            return torch.cat(
                [self.net(chunk) for chunk in samples.split(batch_size or len(samples))]
            )

        offset = self.get_offset()
        context = len(offset) - 1
        samples = samples.T.unsqueeze(0)
        if pad_before_transform:
            samples = nn.functional.pad(
                samples, (offset.left, offset.right - 1), mode="replicate"
            )
        length = samples.shape[-1] - context
        batch_size = batch_size or length
        outputs = [
            self.net(samples[..., start : start + batch_size + context])[0].T
            for start in range(0, length, batch_size)
        ]
        return torch.cat(outputs)


@pytest.fixture
def make_cebra_estimator():
    """Provide the CEBRA estimator interface with a small stand-in encoder."""

    def make(
        input_dim=10,
        *,
        data=None,
        model_architecture="offset1-model",
        batch_size=None,
        output_dimension=4,
        pad_before_transform=True,
    ):
        encoder = _TestEncoder(
            input_dim if data is None else data.shape[1],
            output_dimension,
            model_architecture,
        )

        def transform(data, session_id=None):
            return encoder.embed(data, pad_before_transform, batch_size).numpy()

        estimator = MagicMock(spec=cebra.CEBRA)
        estimator.pad_before_transform = pad_before_transform
        estimator.offset_ = encoder.get_offset()
        estimator.solver_ = MagicMock(spec=cebra.solver.Solver)
        estimator.solver_._get_model.return_value = encoder
        estimator.transform = transform
        return estimator

    return make


@pytest.fixture
def make_sessions():
    """Build synthetic sessions of different lengths and channel counts."""

    def make(lengths, seed):
        generator = torch.Generator().manual_seed(seed)
        labels = [torch.linspace(0, 1, length)[:, None] for length in lengths]
        data = [
            label + torch.randn(len(label), channels, generator=generator) * 0.1
            for label, channels in zip(labels, (3, 5))
        ]
        return data, labels

    return make


@pytest.fixture
def initialize_session_solver():
    """Provide the Unified interface with deterministic stand-in alignment."""

    def make(architecture, regularized, data, _labels):
        encoder = _TestEncoder(
            sum(session.shape[1] for session in data), 4, architecture
        )
        solver_type = (
            cebra.solver.UnifiedSolverxCEBRA
            if regularized
            else cebra.solver.UnifiedSolver
        )
        solver = MagicMock(spec=solver_type)
        if regularized:
            model = MagicMock(
                spec=cebra.models.multiobjective.SubspaceMultiobjectiveModel
            )
            model.module = encoder
            model.modules = encoder.modules
            model.get_offset = encoder.get_offset
        else:
            model = encoder
        solver.model = model
        solver._get_model.return_value = model

        def aligned_inputs(inputs, labels, session_id):
            if len(inputs) != len(labels) or any(
                len(session) != len(label) for session, label in zip(inputs, labels)
            ):
                raise ValueError("Expected one alignment label per session sample.")
            count = len(inputs[session_id])
            aligned = [
                session[torch.linspace(0, len(session) - 1, count).round().long()]
                for session in inputs
            ]
            return torch.cat(aligned, dim=1)

        def transform(
            inputs, labels, session_id, pad_before_transform=True, batch_size=128
        ):
            samples = solver.aligned_inputs(inputs, labels, session_id)
            return encoder.embed(samples, pad_before_transform, batch_size)

        solver.aligned_inputs.side_effect = aligned_inputs
        solver.transform = transform
        return solver

    return make
