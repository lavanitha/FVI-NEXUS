"""
Ecological GIS intelligence: smooth vitality surface, zonal rendering, theater-specific palettes.

High-resolution field is smoothed (moving average) then aggregated to display cells to reduce
checkerboard artifacts while preserving region-aware gradients and degradation structure.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from branca.colormap import LinearColormap
import folium

from fvi_nexus.config.regions import get_region_meta, get_region_profile
from fvi_nexus.ml.fvi_model import classify_fvi

try:
    from scipy.ndimage import uniform_filter
except ImportError:  # pragma: no cover
    uniform_filter = None  # type: ignore[misc, assignment]


def _base_vitality_field(
    lat: float,
    lon: float,
    lat0: float,
    lon0: float,
    dlat: float,
    dlon: float,
    anchor_fvi: float,
    profile: Mapping[str, Any],
) -> float:
    """Deterministic multi-harmonic vitality surface blended with theater anchor and AO morphology."""
    wl = float(profile.get("spatial_wavelength", 1.0))
    u = (lat - lat0) / max(dlat * 0.82 / wl, 1e-6)
    v = (lon - lon0) / max(dlon * 0.82 / wl, 1e-6)
    hs = float(profile.get("thermal_hotspot_strength", 0.4))
    risk = float(profile.get("degradation_risk", 0.5))
    wave = (
        0.48
        + 0.22 * np.cos(np.pi * u) * np.cos(np.pi * v)
        + 0.09 * np.sin(1.35 * np.pi * u * v)
        + hs * 0.12 * np.exp(-((u - 0.35 * risk) ** 2 + (v + 0.2 * risk) ** 2) / (0.55 + 0.2 * (1 - risk)))
    )
    vb = float(profile.get("vitality_baseline", 0.6))
    blend = 0.52 * float(anchor_fvi) + 0.48 * vb
    return float(np.clip(0.55 * wave + 0.45 * blend, 0.05, 0.98))


def _smooth_grid(vit: np.ndarray) -> np.ndarray:
    if uniform_filter is not None:
        return uniform_filter(vit, size=5, mode="nearest")
    # Fallback: 5×5 box blur
    p = np.pad(vit, 2, mode="edge")
    acc = np.zeros_like(vit, dtype=float)
    for di in range(5):
        for dj in range(5):
            acc += p[di : di + vit.shape[0], dj : dj + vit.shape[1]]
    return acc / 25.0


def compute_graded_zone_statistics(
    region: str,
    mean_fvi: float,
    profile: Mapping[str, Any],
    ni: int = 28,
    nj: int = 32,
) -> dict[str, Any]:
    meta = get_region_meta(region)
    lat0, lon0 = meta["center"]
    dlat, dlon = 5.0, 7.0
    lat_min, lat_max = lat0 - dlat, lat0 + dlat
    lon_min, lon_max = lon0 - dlon, lon0 + dlon
    lats = np.linspace(lat_min, lat_max, ni)
    lons = np.linspace(lon_min, lon_max, nj)
    counts = {"Healthy": 0, "Mildly Degraded": 0, "Moderately Degraded": 0, "Severely Degraded": 0}
    total = 0
    for la in lats:
        for lo in lons:
            v = _base_vitality_field(float(la), float(lo), lat0, lon0, dlat, dlon, mean_fvi, profile)
            lbl = classify_fvi(v)
            counts[lbl] += 1
            total += 1
    sev = counts["Moderately Degraded"] + counts["Severely Degraded"]
    return {
        "cells_total": int(total),
        "degraded_share_pct": float(100.0 * sev / max(total, 1)),
        "severe_share_pct": float(100.0 * counts["Severely Degraded"] / max(total, 1)),
    }


def build_smoothed_vitality_matrix(
    region: str,
    mean_fvi: float,
    ni: int = 36,
    nj: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Returns (lat_centers, lon_centers, vitality_grid, meta) for maps and heatmaps.
    """
    profile = get_region_profile(region)
    meta = get_region_meta(region)
    lat0, lon0 = meta["center"]
    dlat, dlon = 5.0, 7.0
    lat_min, lat_max = lat0 - dlat, lat0 + dlat
    lon_min, lon_max = lon0 - dlon, lon0 + dlon
    anchor_fvi = float(mean_fvi)
    hi_i, hi_j = ni * 2, nj * 2
    lat_hi = np.linspace(lat_min, lat_max, hi_i)
    lon_hi = np.linspace(lon_min, lon_max, hi_j)
    vit_hi = np.zeros((hi_i, hi_j), dtype=float)
    for i in range(hi_i):
        for j in range(hi_j):
            vit_hi[i, j] = _base_vitality_field(float(lat_hi[i]), float(lon_hi[j]), lat0, lon0, dlat, dlon, anchor_fvi, profile)
    vit_sm = _smooth_grid(vit_hi)
    vit_coarse = np.zeros((ni, nj), dtype=float)
    bi, bj = hi_i // ni, hi_j // nj
    for i in range(ni):
        for j in range(nj):
            block = vit_sm[i * bi : (i + 1) * bi, j * bj : (j + 1) * bj]
            vit_coarse[i, j] = float(np.mean(block)) if block.size else 0.5
    lat_c = (np.linspace(lat_min, lat_max, ni, endpoint=False) + (lat_max - lat_min) / ni / 2)[:ni]
    lon_c = (np.linspace(lon_min, lon_max, nj, endpoint=False) + (lon_max - lon_min) / nj / 2)[:nj]
    return lat_c, lon_c, vit_coarse, meta


def build_ecological_intelligence_map(
    region: str,
    year: int,
    region_stats: dict[str, Any],
    ni: int = 36,
    nj: int = 42,
) -> folium.Map:
    profile = get_region_profile(region)
    meta = get_region_meta(region)
    lat0, lon0 = meta["center"]
    zoom = int(meta["zoom"])
    anchor_fvi = float(region_stats.get("mean_fvi", profile.get("vitality_baseline", 0.62)))

    dlat, dlon = 5.0, 7.0
    lat_min, lat_max = lat0 - dlat, lat0 + dlat
    lon_min, lon_max = lon0 - dlon, lon0 + dlon

    m = folium.Map(location=[lat0, lon0], zoom_start=zoom, tiles="CartoDB dark_matter", control_scale=True)

    palette = list(profile.get("map_palette") or ["#b91c1c", "#f97316", "#d9f99d", "#4ade80", "#15803d"])
    colormap = LinearColormap(colors=palette, vmin=0.22, vmax=0.88, caption="Forest vitality surface (smoothed)")
    colormap.add_to(m)

    _, _, vit_coarse, _ = build_smoothed_vitality_matrix(region, anchor_fvi, ni=ni, nj=nj)

    features: list[dict[str, Any]] = []
    lat_edges = np.linspace(lat_min, lat_max, ni + 1)
    lon_edges = np.linspace(lon_min, lon_max, nj + 1)
    for i in range(ni):
        for j in range(nj):
            la0, la1 = float(lat_edges[i]), float(lat_edges[i + 1])
            lo0, lo1 = float(lon_edges[j]), float(lon_edges[j + 1])
            vit = float(vit_coarse[i, j])
            risk = classify_fvi(vit)
            features.append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[lo0, la0], [lo1, la0], [lo1, la1], [lo0, la1], [lo0, la0]]],
                    },
                    "properties": {
                        "vitality": round(vit, 4),
                        "risk_class": risk,
                        "cell": f"Z{i:02d}-{j:02d}",
                    },
                }
            )

    def style_function(feature: dict[str, Any]) -> dict[str, Any]:
        vit = feature["properties"]["vitality"]
        return {
            "fillColor": colormap(vit),
            "color": "#020617",
            "weight": 0.08,
            "fillOpacity": 0.82,
        }

    def highlight_function(feature: dict[str, Any]) -> dict[str, Any]:
        vit = feature["properties"]["vitality"]
        return {"fillColor": colormap(vit), "color": "#5eead4", "weight": 1.0, "fillOpacity": 0.92}

    fg_vitality = folium.FeatureGroup(name="FVI spatial distribution (interpolated surface)", show=True)
    gj = folium.GeoJson(
        data={"type": "FeatureCollection", "features": features},
        style_function=style_function,
        highlight_function=highlight_function,
        tooltip=folium.GeoJsonTooltip(
            fields=["vitality", "risk_class", "cell"],
            aliases=["Vitality index", "Ecological class", "Zone ID"],
            sticky=True,
        ),
    )
    gj.add_to(fg_vitality)
    fg_vitality.add_to(m)

    fg_ref = folium.FeatureGroup(name="AO reference footprint", show=True)
    outline = folium.GeoJson(
        data={
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[lon_min, lat_min], [lon_max, lat_min], [lon_max, lat_max], [lon_min, lat_max], [lon_min, lat_min]]],
            },
            "properties": {"name": region},
        },
        style_function=lambda _: {"fillOpacity": 0, "color": "#38bdf8", "weight": 2, "dashArray": "6 4"},
    )
    outline.add_to(fg_ref)
    fg_ref.add_to(m)

    fg_hot = folium.FeatureGroup(name="Thermal stress emphasis (AO-relative)", show=False)
    hot_cells = [f for f in features if classify_fvi(f["properties"]["vitality"]) in ("Moderately Degraded", "Severely Degraded")]
    if hot_cells:
        folium.GeoJson(
            data={"type": "FeatureCollection", "features": hot_cells},
            style_function=lambda _: {"fillColor": "#f97316", "color": "#fdba74", "weight": 0.6, "fillOpacity": 0.35},
            tooltip=folium.GeoJsonTooltip(fields=["vitality", "risk_class"], aliases=["Vitality", "Class"]),
        ).add_to(fg_hot)
    fg_hot.add_to(m)

    folium.LayerControl(position="topright", collapsed=False).add_to(m)

    code = meta.get("code", "AO")
    popup_html = f"""
    <div style="font-family:system-ui,Segoe UI,sans-serif;min-width:240px;color:#0f172a;">
      <div style="font-weight:700;font-size:14px;margin-bottom:6px;">{region}</div>
      <div style="font-size:12px;line-height:1.45;">
        <div><b>AO code:</b> {code}</div>
        <div><b>Analysis year:</b> {year}</div>
        <div><b>Ecosystem:</b> {profile.get("ecosystem_type", "—")}</div>
        <div><b>Mean FVI:</b> {region_stats.get("mean_fvi", 0):.3f}</div>
        <div><b>Mean NDVI:</b> {region_stats.get("mean_ndvi", 0):.3f}</div>
        <div><b>Latest LST:</b> {region_stats.get("lst_latest", 0):.1f} °C</div>
        <div><b>RF class:</b> {region_stats.get("ml_label", "—")}</div>
        <div><b>XGB class:</b> {region_stats.get("ml_label_xgb", "—")}</div>
      </div>
    </div>
    """
    folium.Marker(
        location=[lat0, lon0],
        popup=folium.Popup(popup_html, max_width=340),
        tooltip="AO intelligence summary",
        icon=folium.Icon(color="darkblue", icon="info-sign"),
    ).add_to(m)

    return m


def map_to_html(map_obj: folium.Map) -> str:
    return map_obj.get_root().render()
