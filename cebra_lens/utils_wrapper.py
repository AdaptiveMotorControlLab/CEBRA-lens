"""Model access and inference for CEBRA-Lens."""

import inspect

import cebra


def _is_unified(model):
    """Return whether a CEBRA solver aligns multiple sessions at inference."""
    unified_types = tuple(
        cls
        for cls in (
            getattr(cebra.solver, "UnifiedSolver", None),
            getattr(cebra.solver, "UnifiedSolverxCEBRA", None),
        )
        if cls is not None
    )
    return isinstance(model, unified_types)


def _get_encoder(model, session_id):
    """Resolve the PyTorch encoder used to produce the requested embedding."""
    solver = model.solver_ if isinstance(model, cebra.CEBRA) else model
    if not isinstance(solver, cebra.solver.Solver):
        raise TypeError(f"Expected a CEBRA estimator or solver, got {type(model)}.")
    return solver._get_model(session_id=session_id)


def transform(model, data, label, **transform_kwargs):
    """Embed data using alignment labels when required by the solver."""
    if _is_unified(model) and label is None:
        raise ValueError("Unified inference requires per-session alignment labels.")
    if isinstance(model, cebra.solver.Solver):
        if "labels" in inspect.signature(model.transform).parameters:
            transform_kwargs["labels"] = label
        return model.transform(inputs=data, **transform_kwargs)
    if isinstance(model, cebra.CEBRA):
        transform_kwargs.pop("pad_before_transform", None)
        return model.transform(data, **transform_kwargs)
    raise TypeError(f"Expected a CEBRA estimator or solver, got {type(model)}.")
