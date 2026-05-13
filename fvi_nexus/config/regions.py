"""
Operational theaters and ecological intelligence profiles.

Every AO drives indicator synthesis, spatial fields, clustering topology, forecast behavior,
and narrative doctrine — no shared static panel across theaters.
"""

from __future__ import annotations

from typing import Any, TypedDict


class RegionProfile(TypedDict, total=False):
    region_name: str
    ecosystem_type: str
    ndvi_mean: float
    ndvi_variance: float
    lst_baseline: float
    lst_variability: float
    entropy_baseline: float
    entropy_variability: float
    phenology_baseline: float
    phenology_volatility: float
    degradation_risk: float
    vitality_baseline: float
    forecast_drift: float
    hotspot_density: float
    cluster_bias: float
    thermal_severity: float
    moisture_sensitivity: float
    narrative_profile: str
    degradation_pattern: str
    map_palette: list[str]
    forecast_behavior: str
    southern_hemisphere_bias: bool
    spatial_wavelength: float
    thermal_hotspot_strength: float


# ---------------------------------------------------------------------------
# Theater registry: geospatial + command codes
# ---------------------------------------------------------------------------
FOREST_REGIONS: dict[str, dict[str, Any]] = {
    "Amazon Basin — Primary AO": {"center": [-5.5, -62.0], "zoom": 5, "code": "AMZ-01"},
    "Congo Basin — Equatorial AO": {"center": [-1.5, 21.5], "zoom": 5, "code": "CNG-02"},
    "Southeast Asia — Maritime AO": {"center": [2.5, 112.0], "zoom": 5, "code": "SEA-03"},
    "Pacific Northwest — Temperate AO": {"center": [47.5, -121.5], "zoom": 6, "code": "PNW-04"},
    "Scandinavian Boreal — High-Latitude AO": {"center": [64.0, 16.0], "zoom": 5, "code": "SCA-05"},
}


REGION_PROFILES: dict[str, RegionProfile] = {
    "Amazon Basin — Primary AO": {
        "region_name": "Amazon Basin",
        "ecosystem_type": "Humid tropical broadleaf",
        "ndvi_mean": 0.72,
        "ndvi_variance": 0.022,
        "lst_baseline": 29.5,
        "lst_variability": 2.8,
        "entropy_baseline": 0.62,
        "entropy_variability": 0.06,
        "phenology_baseline": 0.78,
        "phenology_volatility": 0.08,
        "degradation_risk": 0.42,
        "vitality_baseline": 0.68,
        "forecast_drift": -0.008,
        "hotspot_density": 0.62,
        "cluster_bias": 0.85,
        "thermal_severity": 0.55,
        "moisture_sensitivity": 0.72,
        "narrative_profile": "dense_closed_canopy",
        "degradation_pattern": "slow_edge_drydown",
        "map_palette": ["#064e3b", "#15803d", "#84cc16", "#facc15", "#ea580c", "#b91c1c"],
        "forecast_behavior": "slow_long_term_decline",
        "southern_hemisphere_bias": True,
        "spatial_wavelength": 1.15,
        "thermal_hotspot_strength": 0.45,
    },
    "Congo Basin — Equatorial AO": {
        "region_name": "Congo Basin",
        "ecosystem_type": "Equatorial moist forest",
        "ndvi_mean": 0.70,
        "ndvi_variance": 0.018,
        "lst_baseline": 27.2,
        "lst_variability": 2.1,
        "entropy_baseline": 0.58,
        "entropy_variability": 0.05,
        "phenology_baseline": 0.72,
        "phenology_volatility": 0.06,
        "degradation_risk": 0.35,
        "vitality_baseline": 0.70,
        "forecast_drift": -0.002,
        "hotspot_density": 0.38,
        "cluster_bias": 0.55,
        "thermal_severity": 0.35,
        "moisture_sensitivity": 0.88,
        "narrative_profile": "humidity_resilient_core",
        "degradation_pattern": "patchy_ag_pressure",
        "map_palette": ["#14532d", "#166534", "#22c55e", "#bef264", "#f59e0b", "#dc2626"],
        "forecast_behavior": "humidity_buffered_stable",
        "southern_hemisphere_bias": True,
        "spatial_wavelength": 0.95,
        "thermal_hotspot_strength": 0.28,
    },
    "Southeast Asia — Maritime AO": {
        "region_name": "Southeast Asia",
        "ecosystem_type": "Tropical fragmented mosaic",
        "ndvi_mean": 0.58,
        "ndvi_variance": 0.055,
        "lst_baseline": 30.8,
        "lst_variability": 3.6,
        "entropy_baseline": 0.52,
        "entropy_variability": 0.11,
        "phenology_baseline": 0.55,
        "phenology_volatility": 0.16,
        "degradation_risk": 0.68,
        "vitality_baseline": 0.52,
        "forecast_drift": -0.022,
        "hotspot_density": 0.88,
        "cluster_bias": 1.25,
        "thermal_severity": 0.72,
        "moisture_sensitivity": 0.62,
        "narrative_profile": "fragmented_plantation_mosaic",
        "degradation_pattern": "abrupt_fragmentation",
        "map_palette": ["#422006", "#a16207", "#eab308", "#4ade80", "#15803d", "#991b1b"],
        "forecast_behavior": "fragmented_instability",
        "southern_hemisphere_bias": False,
        "spatial_wavelength": 1.65,
        "thermal_hotspot_strength": 0.72,
    },
    "Pacific Northwest — Temperate AO": {
        "region_name": "Pacific Northwest",
        "ecosystem_type": "Maritime temperate conifer",
        "ndvi_mean": 0.64,
        "ndvi_variance": 0.045,
        "lst_baseline": 16.5,
        "lst_variability": 6.2,
        "entropy_baseline": 0.48,
        "entropy_variability": 0.07,
        "phenology_baseline": 0.68,
        "phenology_volatility": 0.12,
        "degradation_risk": 0.48,
        "vitality_baseline": 0.60,
        "forecast_drift": -0.006,
        "hotspot_density": 0.42,
        "cluster_bias": 0.72,
        "thermal_severity": 0.40,
        "moisture_sensitivity": 0.58,
        "narrative_profile": "seasonal_maritime_conifer",
        "degradation_pattern": "seasonal_stress_pulse",
        "map_palette": ["#0c4a6e", "#0369a1", "#22d3ee", "#86efac", "#fbbf24", "#b45309"],
        "forecast_behavior": "strong_seasonal_variability",
        "southern_hemisphere_bias": False,
        "spatial_wavelength": 1.25,
        "thermal_hotspot_strength": 0.32,
    },
    "Scandinavian Boreal — High-Latitude AO": {
        "region_name": "Scandinavian Boreal",
        "ecosystem_type": "Boreal needleleaf / taiga",
        "ndvi_mean": 0.48,
        "ndvi_variance": 0.035,
        "lst_baseline": 8.5,
        "lst_variability": 11.0,
        "entropy_baseline": 0.40,
        "entropy_variability": 0.08,
        "phenology_baseline": 0.62,
        "phenology_volatility": 0.14,
        "degradation_risk": 0.58,
        "vitality_baseline": 0.48,
        "forecast_drift": -0.018,
        "hotspot_density": 0.48,
        "cluster_bias": 0.95,
        "thermal_severity": 0.78,
        "moisture_sensitivity": 0.42,
        "narrative_profile": "cold_sparse_taiga",
        "degradation_pattern": "thermal_driven_decline",
        "map_palette": ["#1e3a5f", "#334155", "#94a3b8", "#cbd5e1", "#f97316", "#b91c1c"],
        "forecast_behavior": "thermal_driven_degradation",
        "southern_hemisphere_bias": False,
        "spatial_wavelength": 1.4,
        "thermal_hotspot_strength": 0.58,
    },
}


def get_region_meta(region: str) -> dict[str, Any]:
    default_key = next(iter(FOREST_REGIONS))
    return FOREST_REGIONS.get(region, FOREST_REGIONS[default_key])


def get_region_profile(region: str) -> RegionProfile:
    """Ecological intelligence profile for AO; defaults to Amazon if key unknown."""
    default_key = next(iter(REGION_PROFILES))
    p = REGION_PROFILES.get(region)
    if p is None:
        return REGION_PROFILES[default_key]
    return p
