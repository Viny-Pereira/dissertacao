"""
pyprnn/runtime.py

Small, architecture-independent API invoked directly by the embedded Jem/Jive C++ driver.
"""
import numpy as np
import torch


def evaluate_with_tangent(model, strain):
    """
    Evaluates macroscopic trial stress and its exact consistent tangent stiffness
    matrix d(sigma)/d(epsilon) via PyTorch autograd for a single integration point.

    Args:
        model: Loaded `PRNNSequence` instance in `eval()` mode (`float64`).
        strain: 1D NumPy array or sequence of macroscopic Voigt strain components.

    Returns:
        Tuple `(stress, tangent)` as contiguous `float64` NumPy arrays.

    Raises:
        ValueError: If output shape mismatches input shape or contains NaN/Inf values.
    """
    with torch.enable_grad():
        x = torch.as_tensor(np.asarray(strain), dtype=torch.float64).clone().requires_grad_(True)
        stress = model.evaluate(x)
        if stress.shape != x.shape:
            raise ValueError("Macro stress must have the same component count as strain")
        rows = [
            torch.autograd.grad(stress[i], x, retain_graph=i + 1 < stress.numel())[0]
            for i in range(stress.numel())
        ]
        tangent = torch.stack(rows)
    stress = stress.detach().numpy().copy()
    tangent = tangent.detach().numpy().copy()
    if not np.isfinite(stress).all() or not np.isfinite(tangent).all():
        raise ValueError("Nonfinite Python PRNN response")
    return stress, tangent


def observe(model, strain):
    """
    Evaluates macroscopic stress for Jive post-processing without mutating any
    pending Newton-Raphson trial state.

    Args:
        model: Loaded `PRNNSequence` instance in `eval()` mode (`float64`).
        strain: 1D NumPy array or sequence of macroscopic Voigt strain components.

    Returns:
        Macroscopic stress vector as a contiguous `float64` NumPy array.

    Raises:
        ValueError: If the returned stress contains NaN/Inf values.
    """
    with torch.no_grad():
        stress = model.observe(
            torch.as_tensor(np.asarray(strain), dtype=torch.float64)
        ).detach().numpy().copy()
    if not np.isfinite(stress).all():
        raise ValueError("Nonfinite Python PRNN stress")
    return stress