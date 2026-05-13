"""
Region-aware adjustment of the baseline FVI outlook (post `simulate_future_fvi`).

Preserves the core extrapolation in `fvi_model` while applying theater-specific drift,
volatility, and ecological risk escalation encoded in `REGION_PROFILES`.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd


def adjust_forecast_for_region(
    future: pd.DataFrame,
    monthly: pd.DataFrame,
    profile: Mapping[str, Any],
) -> pd.DataFrame:
    """
    Apply AO-specific trajectory modulation on top of the analytical baseline forecast.
    """
    f = future.copy()
    adj = f["fvi_forecast"].astype(float).values.copy()
    h = np.arange(1, len(adj) + 1, dtype=float)
    drift = float(profile.get("forecast_drift", -0.008))
    behavior = str(profile.get("forecast_behavior", "")).lower()
    vol = float(monthly["fvi"].astype(float).std() or 0.04)
    risk = float(profile.get("degradation_risk", 0.5))

    adj = adj + drift * h * (0.85 + 0.35 * risk)

    if "instability" in behavior or "fragmented" in behavior:
        adj = adj + 0.055 * vol * np.sin(1.65 * h) * (0.8 + risk)
    if "seasonal" in behavior:
        adj = adj + 0.035 * vol * np.cos(h * np.pi / 3.5)
    if "thermal" in behavior or "boreal" in str(profile.get("ecosystem_type", "")).lower():
        adj = adj + drift * 0.4 * (h**1.35) / max(len(adj), 1)
    if "humidity" in behavior or "stable" in behavior:
        adj = adj - drift * 0.25 * h * 0.35

    f["fvi_forecast"] = np.clip(adj, 0.05, 0.98)
    return f
