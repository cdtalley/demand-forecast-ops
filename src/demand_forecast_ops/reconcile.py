"""Hierarchical forecast reconciliation: bottom-up, OLS and MinT (shrinkage).

Base forecasts for every level are generally *incoherent*: store forecasts do not add up to
the total. Reconciliation finds bottom-level forecasts ``b = G @ base`` and then re-aggregates
``S @ b`` so the whole hierarchy is coherent. The methods differ only in ``G``:

* bottom-up:  ``G = [0 | I]`` ignores everything except the bottom forecasts.
* OLS:        ``G = (S'S)^-1 S'`` treats every series' base error as equally noisy.
* MinT:       ``G = (S' W^-1 S)^-1 S' W^-1`` weights by the base-error covariance ``W`` and is
  the minimum-variance unbiased combination (Wickramasuriya, Athanasopoulos, Hyndman 2019).

``W`` is estimated from in-sample one-step residuals with Schafer-Strimmer shrinkage of the
correlations toward zero, the same family as ``mint_shrink`` in hierarchicalforecast. This is
an own implementation so it can be unit-tested against its defining properties.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

Method = Literal["base", "bottom_up", "ols", "mint_shrink"]


def shrink_covariance(resid: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Shrunk covariance of residuals ``(n_obs, n_series)``.

    Variances stay as estimated. Off-diagonal correlations are scaled by ``1 - lambda`` where
    ``lambda`` is the Schafer-Strimmer analytic optimum, clipped to ``[0, 1]``.
    """
    n, p = resid.shape
    x = resid - resid.mean(axis=0, keepdims=True)
    sd = np.sqrt((x**2).sum(axis=0) / max(n - 1, 1)) + eps
    z = x / sd
    corr = z.T @ z / max(n - 1, 1)
    # variance of each sample correlation, summed over off-diagonals
    w = z[:, :, None] * z[:, None, :]
    w_mean = w.mean(axis=0)
    var_r = n / (max(n - 1, 1) ** 3) * ((w - w_mean) ** 2).sum(axis=0)
    off = ~np.eye(p, dtype=bool)
    denom = float((corr[off] ** 2).sum())
    lam = float(np.clip(var_r[off].sum() / denom, 0.0, 1.0)) if denom > 0 else 1.0
    corr_shrunk = (1 - lam) * corr
    np.fill_diagonal(corr_shrunk, 1.0)
    return corr_shrunk * np.outer(sd, sd)


def projection_matrix(S: np.ndarray, method: Method, W: np.ndarray | None = None) -> np.ndarray:
    """The ``G`` matrix, shape ``(n_bottom, n_all)``."""
    n_all, n_b = S.shape
    if method == "bottom_up":
        g = np.zeros((n_b, n_all))
        g[:, n_all - n_b :] = np.eye(n_b)
        return g
    if method == "ols":
        return np.linalg.solve(S.T @ S, S.T)
    if method == "mint_shrink":
        if W is None:
            raise ValueError("mint_shrink needs a residual covariance W")
        w_inv_s = np.linalg.solve(W, S)  # W^-1 S
        return np.linalg.solve(S.T @ w_inv_s, w_inv_s.T)
    raise ValueError(f"unknown reconciliation method: {method}")


def apply_projection(base: np.ndarray, S: np.ndarray, g: np.ndarray, non_negative: bool = True):
    """Reconcile with a precomputed ``G`` (the same ``G`` serves every base model at an origin)."""
    bottom = base @ g.T
    if non_negative:
        bottom = np.maximum(bottom, 0.0)
    return bottom @ S.T


def reconcile(
    base: np.ndarray,
    S: np.ndarray,
    method: Method,
    W: np.ndarray | None = None,
    non_negative: bool = True,
) -> np.ndarray:
    """Reconcile base forecasts ``(..., n_all)`` into a coherent set of the same shape.

    With ``non_negative`` the reconciled bottom forecasts are clipped at zero before being
    re-aggregated, so units can never be negative and the result stays exactly coherent.
    """
    if method == "base":
        return base
    return apply_projection(base, S, projection_matrix(S, method, W), non_negative)


def is_coherent(forecasts: np.ndarray, S: np.ndarray, tol: float = 1e-6) -> bool:
    """True if every series equals the sum of its bottom-level descendants."""
    n_b = S.shape[1]
    bottom = forecasts[..., -n_b:]
    return bool(np.allclose(forecasts, bottom @ S.T, atol=tol * max(1.0, np.abs(forecasts).max())))
