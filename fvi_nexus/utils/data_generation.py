"""
Environmental indicator time-series construction.

All monthly fields are synthesized from the AO's ecological intelligence profile
(`REGION_PROFILES`) so each theater exhibits distinct NDVI, thermal, entropy, and phenology behavior.
The FVI fusion layer (`fvi_nexus.ml.fvi_model`) consumes these columns unchanged.
"""

from __future__ import annotations

import hashlib
from typing import Any, Mapping

import numpy as np
import pandas as pd

from fvi_nexus.config.regions import get_region_profile


def _stable_seed(region: str, year: int) -> int:
    h = hashlib.sha256(f"{region}|{year}".encode()).hexdigest()
    return int(h[:8], 16) % (2**31 - 1)


def normalize_minmax(values: np.ndarray, vmin: float | None = None, vmax: float | None = None) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    lo = float(v.min() if vmin is None else vmin)
    hi = float(v.max() if vmax is None else vmax)
    if hi - lo < 1e-9:
        return np.zeros_like(v)
    return np.clip((v - lo) / (hi - lo), 0.0, 1.0)


def generate_monthly_indicators(region: str, year: int) -> pd.DataFrame:
    """
    Assemble a 12-month indicator stack driven entirely by the AO ecological profile.

    Outputs columns required by the FVI pipeline: ndvi, lst_c, spectral_entropy, phenology_score.
    LST embeds a seasonal anomaly structure relative to the theater baseline (thermal stress realism).
    """
    p = get_region_profile(region)
    rng = np.random.default_rng(_stable_seed(region, year))
    months = np.arange(1, 13, dtype=float)

    ndvi_mean = float(p.get("ndvi_mean", 0.6))
    ndvi_var = float(p.get("ndvi_variance", 0.03))
    southern = bool(p.get("southern_hemisphere_bias", False))
    phase = np.pi * (months - 3.0) / 6.0
    seasonal_ndvi = float(ndvi_var**0.5) * 2.8 * np.sin(phase + (np.pi if southern else 0.0))
    risk = float(p.get("degradation_risk", 0.5))
    ndvi_noise = rng.normal(0, float(ndvi_var) ** 0.5 * 0.65, 12)
    ndvi = np.clip(ndvi_mean + seasonal_ndvi - 0.04 * risk + ndvi_noise, 0.12, 0.96)

    lst0 = float(p.get("lst_baseline", 22.0))
    lst_sig = float(p.get("lst_variability", 6.0))
    thermal_sev = float(p.get("thermal_severity", 0.5))
    lst_season = lst_sig * 0.55 * np.sin(phase + np.pi / 3.0)
    lst_anom = thermal_sev * lst_sig * 0.12 * np.sin(2.1 * phase + 0.7 * risk * months)
    lst_noise = rng.normal(0, 0.35 + 0.25 * thermal_sev, 12)
    lst_c = lst0 + lst_season + lst_anom + lst_noise

    ent0 = float(p.get("entropy_baseline", 0.45))
    ent_v = float(p.get("entropy_variability", 0.08))
    entropy = np.clip(ent0 + ent_v * np.sin(phase / 2.0 + risk) + rng.normal(0, ent_v * 0.35, 12), 0.04, 0.97)

    pheno0 = float(p.get("phenology_baseline", 0.65))
    pheno_vol = float(p.get("phenology_volatility", 0.1))
    moisture = float(p.get("moisture_sensitivity", 0.5))
    pheno_dev = np.abs(
        pheno_vol * (1.0 + 0.5 * moisture) * np.sin(phase * 1.25 + 0.4 * risk * months) + rng.normal(0, pheno_vol * 0.25, 12)
    )
    phenology_score = np.clip(pheno0 * (1.0 - 0.35 * normalize_minmax(pheno_dev)) + rng.normal(0, 0.02, 12), 0.02, 0.99)

    df = pd.DataFrame(
        {
            "month": months.astype(int),
            "ndvi": ndvi,
            "lst_c": lst_c,
            "spectral_entropy": entropy,
            "phenology_score": phenology_score,
        }
    )
    df["lst_anomaly"] = lst_c - lst0
    df["region"] = region
    df["year"] = year
    return df


def augment_ml_dataset(
    base: pd.DataFrame,
    profile: Mapping[str, Any],
    n_extra: int = 480,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Expand the annual stack into a training panel; perturbation scales come from the AO profile.
    """
    rng = np.random.default_rng(seed + int(hashlib.md5(str(profile.get("region_name", "")).encode()).hexdigest()[:4], 16) % 997)
    ndv_e = float(profile.get("ndvi_variance", 0.03)) ** 0.5 * 0.55
    lst_e = float(profile.get("lst_variability", 4.0)) * 0.22
    ent_e = float(profile.get("entropy_variability", 0.08)) * 0.45
    phen_e = float(profile.get("phenology_volatility", 0.1)) * 0.45
    risk = float(profile.get("degradation_risk", 0.5))

    rows: list[dict[str, float]] = []
    n_per = max(1, n_extra // max(len(base), 1))
    for _, r in base.iterrows():
        for _ in range(n_per):
            rows.append(
                {
                    "ndvi": float(np.clip(r["ndvi"] + rng.normal(0, ndv_e * (1.0 + 0.4 * risk)), 0.05, 0.99)),
                    "lst_c": float(r["lst_c"] + rng.normal(0, lst_e * (1.0 + 0.35 * risk))),
                    "spectral_entropy": float(
                        np.clip(r["spectral_entropy"] + rng.normal(0, ent_e * (1.0 + 0.25 * risk)), 0.01, 0.99)
                    ),
                    "phenology_score": float(
                        np.clip(r["phenology_score"] + rng.normal(0, phen_e * (1.0 + 0.3 * risk)), 0.01, 0.99)
                    ),
                }
            )
    return pd.DataFrame(rows)


__all__ = [
    "normalize_minmax",
    "generate_monthly_indicators",
    "augment_ml_dataset",
]
