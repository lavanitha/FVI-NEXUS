"""
End-to-end analytics pipeline: indicator ingest → FVI → supervised heads → clustering → outlook.

Core FVI mathematics and baseline temporal extrapolation remain in `fvi_nexus.ml.fvi_model`.
Region orchestration (profiles, forecast adjustment, dual classifiers) is composed here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fvi_nexus.config.regions import get_region_profile
from fvi_nexus.ml import fvi_model
from fvi_nexus.ml.classification_bundle import ClassifierEvalBundle, train_rf_and_xgb_eval
from fvi_nexus.ml.clustering import fit_ecological_clusters
from fvi_nexus.ml.forecast_region import adjust_forecast_for_region
from fvi_nexus.utils.data_generation import generate_monthly_indicators


@dataclass
class AnalyticsContext:
    region: str
    year: int
    profile: dict[str, Any]
    raw: pd.DataFrame
    monthly: pd.DataFrame
    latest: pd.Series
    aug: pd.DataFrame
    X: np.ndarray
    y: np.ndarray
    rf_eval: ClassifierEvalBundle
    xgb_eval: ClassifierEvalBundle | None
    label_encoder: Any
    rf_model: Any
    xgb_model: Any | None
    ml_label: str
    ml_label_xgb: str | None
    probs: np.ndarray
    probs_xgb: np.ndarray | None
    classes: list
    future_baseline: pd.DataFrame
    future: pd.DataFrame
    clusters: object


def attach_forecast_confidence(monthly: pd.DataFrame, future: pd.DataFrame, profile: dict[str, Any]) -> pd.DataFrame:
    """
    Confidence envelopes around the region-adjusted outlook; dispersion scales with profile volatility.
    """
    f = future.copy()
    diffs = np.diff(monthly["fvi"].astype(float).values)
    sigma0 = float(np.std(diffs)) if len(diffs) else 0.05
    pheno_vol = float(profile.get("phenology_volatility", 0.1))
    ndvi_var = float(profile.get("ndvi_variance", 0.03))
    sigma0 = max(sigma0 * (0.85 + 0.35 * pheno_vol / 0.12), 0.018) * (1.0 + 0.4 * (ndvi_var / 0.05))
    sigmas = sigma0 * np.sqrt(np.arange(1, len(f) + 1, dtype=float))
    z = 1.645
    mid = f["fvi_forecast"].astype(float).values
    upper = np.clip(mid + z * sigmas, 0.0, 1.0)
    lower = np.clip(mid - z * sigmas, 0.0, 1.0)
    f["fvi_upper"] = upper
    f["fvi_lower"] = lower
    return f


def run_analytics_pipeline(region: str, year: int, n_clusters: int | None = None) -> AnalyticsContext:
    profile = dict(get_region_profile(region))
    if n_clusters is None:
        n_clusters = int(np.clip(round(4.0 + (float(profile.get("cluster_bias", 1.0)) - 1.0) * 2.2), 3, 6))

    raw = generate_monthly_indicators(region, year)
    monthly = fvi_model.compute_fvi_dataframe(raw)
    latest = monthly.iloc[-1]
    aug, X, y = fvi_model.build_training_frame(region, year)

    rf_eval, xgb_eval, le = train_rf_and_xgb_eval(X, y, random_state=42)
    rf_model = rf_eval.model
    xgb_model = xgb_eval.model if xgb_eval is not None else None

    ml_label, probs, classes = fvi_model.predict_current_health(rf_model, latest)

    probs_xgb = None
    ml_label_xgb = None
    if xgb_model is not None:
        feature_cols = ["ndvi", "lst_c", "spectral_entropy", "phenology_score"]
        row = np.array([[float(latest[c]) for c in feature_cols]], dtype=float)
        enc = xgb_model.predict(row)[0]
        ml_label_xgb = str(le.inverse_transform(np.array([int(enc)], dtype=int))[0])
        probs_xgb = xgb_model.predict_proba(row)[0]

    future_baseline = fvi_model.simulate_future_fvi(monthly, horizon_months=6)
    future_adj = adjust_forecast_for_region(future_baseline, monthly, profile)

    clusters = fit_ecological_clusters(X, profile=profile, random_state=42)

    return AnalyticsContext(
        region=region,
        year=year,
        profile=profile,
        raw=raw,
        monthly=monthly,
        latest=latest,
        aug=aug,
        X=X,
        y=y,
        rf_eval=rf_eval,
        xgb_eval=xgb_eval,
        label_encoder=le,
        rf_model=rf_model,
        xgb_model=xgb_model,
        ml_label=ml_label,
        ml_label_xgb=ml_label_xgb,
        probs=probs,
        probs_xgb=probs_xgb,
        classes=list(classes),
        future_baseline=future_baseline,
        future=future_adj,
        clusters=clusters,
    )
