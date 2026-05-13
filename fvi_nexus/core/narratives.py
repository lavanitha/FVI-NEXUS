"""
Dynamic environmental intelligence narratives derived from AO profile + computed analytics.
"""

from __future__ import annotations

from typing import Any, Mapping

def build_section_narratives(
    region: str,
    year: int,
    profile: Mapping[str, Any],
    mean_fvi: float,
    mean_ndvi: float,
    thermal_stress: float,
    rf_label: str,
    xgb_label: str | None,
    forecast_behavior: str,
    cluster_n_clusters: int,
) -> dict[str, str]:
    """Return markdown snippets keyed by dashboard section."""
    eco = str(profile.get("ecosystem_type", "forest ecosystem"))
    narr = str(profile.get("narrative_profile", "regional"))
    deg_pat = str(profile.get("degradation_pattern", "heterogeneous stress"))
    risk = float(profile.get("degradation_risk", 0.5))

    thermal_line = (
        "Thermal anomalies indicate elevated canopy stress across portions of the AO."
        if thermal_stress > 52
        else "Thermal loading remains within a moderated envelope for this ecosystem class."
    )
    pheno_line = (
        "Phenological deviation signatures suggest ecological transition dynamics within the annual window."
        if float(profile.get("phenology_volatility", 0.1)) > 0.11
        else "Phenological coherence remains comparatively stable for the theater baseline."
    )
    ml_line = (
        f"Random Forest assigns **{rf_label}** for the latest EO integration window."
        + (f" Gradient boosting (XGBoost) converges on **{xgb_label}**, highlighting ensemble divergence worth analyst review." if xgb_label else "")
    )
    fc_line = {
        "slow_long_term_decline": "Outlook curvature suggests a gradual vitality erosion consistent with chronic disturbance pressure.",
        "fragmented_instability": "Risk projection exhibits oscillatory degradation consistent with fragmented land-cover dynamics.",
        "thermal_driven_degradation": "Forward trajectories align with thermal forcing as a dominant degradation lever.",
        "strong_seasonal_variability": "Forecast structure is dominated by seasonal re-equilibration rather than monotonic collapse.",
        "humidity_buffered_stable": "Humidity-buffered dynamics partially attenuate forward degradation acceleration.",
    }.get(forecast_behavior, "Ecological risk projection follows the theater-specific drift and volatility priors.")

    cluster_line = (
        f"Unsupervised structure resolves **{cluster_n_clusters}** ecological archetypes in feature space for this AO."
    )

    exec_summary = (
        f"**{region}** ({year}) — **{eco}**. Theater vitality mean **{mean_fvi:.3f}** with NDVI centroid **{mean_ndvi:.3f}**. "
        f"Ecological risk index (profile) **{risk:.2f}** with degradation motif **{deg_pat}**. {thermal_line} {pheno_line}"
    )

    spatial = (
        f"Spatial intelligence emphasizes **{narr}** morphology: zonal vitality blends satellite-style indices with "
        f"theater baselines. Degradation pattern **{deg_pat}** informs hotspot emphasis layers."
    )

    return {
        "executive": exec_summary,
        "vitality": f"Cross-sensor fusion retains the weighted FVI structure while exposing **{eco}**-specific drivers.",
        "ml": ml_line,
        "cluster": cluster_line + " Cluster separation should be interpreted alongside supervised heads.",
        "forecast": fc_line,
        "spatial": spatial,
        "system": f"Doctrine profile **{narr}** governs data synthesis, clustering topology, and outlook modulation for this AO.",
    }
