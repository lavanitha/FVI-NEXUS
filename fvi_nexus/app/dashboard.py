"""
FVI Nexus — Forest Vitality Intelligence Command Center (Streamlit).

Region-aware analytics: profiles drive synthesis, dual classifiers (RF + XGBoost),
ecological clustering, AO-adjusted temporal outlook, and GIS-grade spatial layers.
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.io as pio
import streamlit as st
import streamlit.components.v1 as components

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fvi_nexus.app.kpi_portal import kpi_strip_html_document
from fvi_nexus.config.regions import FOREST_REGIONS, get_region_meta
from fvi_nexus.config.theme import INJECTED_CSS
from fvi_nexus.core.narratives import build_section_narratives
from fvi_nexus.core.pipeline import AnalyticsContext, attach_forecast_confidence, run_analytics_pipeline
from fvi_nexus.geospatial.ecological_map import build_ecological_intelligence_map, build_smoothed_vitality_matrix, compute_graded_zone_statistics, map_to_html
from fvi_nexus.ml import fvi_model
from fvi_nexus.visualizations import plotly_charts

pio.templates.default = "plotly_dark"

NAV_SECTIONS = [
    "Forest Vitality Command Center",
    "FVI & Environmental Drivers",
    "Classification Performance",
    "Ecological Clustering",
    "Temporal Forecasting",
    "Spatial Intelligence",
    "System Insights",
]


def _inject_css() -> None:
    st.markdown(INJECTED_CSS, unsafe_allow_html=True)


def _command_hero() -> None:
    st.markdown(
        """
        <div class="hero-wrap glass-panel" style="position:relative;overflow:hidden;">
          <div style="position:absolute;inset:0;background:radial-gradient(800px 200px at 20% 0%,rgba(45,212,191,0.12),transparent);pointer-events:none;"></div>
          <div class="hero-title" style="position:relative;">Forest Vitality Intelligence Command Center</div>
          <div class="hero-sub" style="position:relative;">
            Multi-sensor Earth observation analytics · Random Forest & gradient boosting classification ·
            ecological clustering · AO-specific risk projection · geospatial intelligence overlays
          </div>
          <div class="hero-bar" style="position:relative;"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _operational_status_strip(ctx: AnalyticsContext) -> None:
    meta = get_region_meta(ctx.region)
    code = meta.get("code", "AO")
    st.markdown(
        f"""
        <div style="display:flex;flex-wrap:wrap;gap:10px;margin:8px 0 14px 0;align-items:center;">
          <span style="padding:6px 12px;border-radius:999px;background:rgba(16,185,129,0.15);border:1px solid rgba(52,211,153,0.35);color:#a7f3d0;font-size:0.85rem;font-weight:600;">AO SYNC · {code}</span>
          <span style="padding:6px 12px;border-radius:999px;background:rgba(56,189,248,0.12);border:1px solid rgba(56,189,248,0.35);color:#bae6fd;font-size:0.85rem;">EO STACK · {ctx.year}</span>
          <span style="padding:6px 12px;border-radius:999px;background:rgba(250,204,21,0.1);border:1px solid rgba(250,204,21,0.35);color:#fef08a;font-size:0.85rem;">INFERENCE · RF+XGB</span>
          <span style="padding:6px 12px;border-radius:999px;background:rgba(244,63,94,0.1);border:1px solid rgba(244,63,94,0.35);color:#fecdd3;font-size:0.85rem;">GEOSPATIAL · ACTIVE</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _threat_meter(thermal: float, degradation_pct: float) -> None:
    threat = float(np.clip(0.55 * (thermal / 100.0) + 0.45 * (degradation_pct / 100.0), 0, 1))
    st.progress(threat, text=f"Environmental threat index · {threat * 100:.0f}/100")


def _degradation_alert_ribbon(rule_class: str, rf_label: str) -> None:
    sev = rule_class in ("Moderately Degraded", "Severely Degraded") or rf_label in (
        "Moderately Degraded",
        "Severely Degraded",
    )
    if sev:
        st.markdown(
            f"""
            <div style="padding:10px 14px;border-radius:12px;background:linear-gradient(90deg,rgba(185,28,28,0.35),rgba(249,115,22,0.2));
            border:1px solid rgba(248,113,113,0.45);color:#fecaca;font-weight:600;margin-bottom:12px;">
              DEGRADATION ALERT · Rule class <b>{html.escape(rule_class)}</b> · RF ensemble <b>{html.escape(rf_label)}</b> — escalate analyst review.
            </div>
            """,
            unsafe_allow_html=True,
        )


def _get_context(region: str, year: int, force_refresh: bool) -> AnalyticsContext:
    key = (region, year)
    if force_refresh or st.session_state.get("ctx_key") != key or "ctx" not in st.session_state:
        with st.status("Environmental intelligence pipeline", expanded=True) as status:
            status.write("Stage 1/5 · Indicator ingest & AO profile fusion")
            status.write("Stage 2/5 · FVI composite & temporal baseline extrapolation")
            status.write("Stage 3/5 · Random Forest + XGBoost training (stratified hold-out)")
            status.write("Stage 4/5 · Ecological clustering & manifold projection")
            status.write("Stage 5/5 · AO outlook adjustment & geospatial field compilation")
            ctx = run_analytics_pipeline(region, year)
            st.session_state.ctx = ctx
            st.session_state.ctx_key = key
            status.update(label="Pipeline complete", state="complete")
    return st.session_state.ctx  # type: ignore[return-value]


def _derived_metrics(ctx: AnalyticsContext) -> dict:
    monthly = ctx.monthly
    latest = ctx.latest
    future_ci = attach_forecast_confidence(monthly, ctx.future, ctx.profile)
    mean_fvi = float(monthly["fvi"].mean())
    mean_ndvi = float(monthly["ndvi"].mean())
    lst_n = float(latest["lst_normalized"])
    thermal_stress = float(np.clip(lst_n * 100.0, 0.0, 100.0))
    ndvi_std = float(monthly["ndvi"].astype(float).std() or 0.0)
    eco_stability = float(np.clip(100.0 * (1.0 - min(ndvi_std / max(float(ctx.profile.get("ndvi_variance", 0.03)) ** 0.5 * 2.5, 1e-6), 1.0)), 0.0, 100.0))
    band_width = float(np.mean((future_ci["fvi_upper"].astype(float) - future_ci["fvi_lower"].astype(float)).values))
    forecast_confidence = float(np.clip(100.0 * (1.0 - min(band_width / 0.38, 1.0)), 12.0, 99.0))
    zones = compute_graded_zone_statistics(ctx.region, mean_fvi, ctx.profile)
    return {
        "future_ci": future_ci,
        "mean_fvi": mean_fvi,
        "mean_ndvi": mean_ndvi,
        "thermal_stress": thermal_stress,
        "eco_stability": eco_stability,
        "forecast_confidence": forecast_confidence,
        "degradation_zones_pct": float(zones["degraded_share_pct"]),
        "lst_latest": float(latest["lst_c"]),
    }


def _cluster_archetype_names(profile: dict, n_clusters: int) -> list[str]:
    base = str(profile.get("narrative_profile", "ecological"))
    pool = [
        f"{base} · stable native canopy",
        f"{base} · thermally stressed corridor",
        f"{base} · moisture-sensitive fringe",
        f"{base} · spectral homogenization patch",
        f"{base} · transition / secondary succession",
        f"{base} · severe ecological scarring",
    ]
    return pool[:n_clusters]


def run_dashboard() -> None:
    st.set_page_config(
        page_title="FVI Nexus | Forest Vitality Intelligence",
        page_icon="🛰️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_css()

    if "bootstrapped" not in st.session_state:
        st.session_state.bootstrapped = True
        st.session_state.force_refresh = True

    st.sidebar.markdown("### Mission controls")
    region = st.sidebar.selectbox("Operational area (AO)", list(FOREST_REGIONS.keys()), index=0)
    year = st.sidebar.slider("Analysis year", 2018, 2026, 2024)
    if st.sidebar.button("Execute Environmental Analysis", type="primary", use_container_width=True):
        st.session_state.force_refresh = True

    st.sidebar.caption("Satellite ingestion: operational EO stack (theater-specific synthesis).")
    st.sidebar.caption("Model inference: RF + XGBoost ensemble on hold-out evaluation.")

    st.sidebar.markdown("### Navigation")
    nav = st.sidebar.radio("Modules", NAV_SECTIONS, key="nav_main", label_visibility="collapsed")

    force = bool(st.session_state.pop("force_refresh", False))
    ctx = _get_context(region, year, force_refresh=force)
    d = _derived_metrics(ctx)
    future_ci = d["future_ci"]
    fvi_now = float(ctx.latest["fvi"])
    rule = fvi_model.classify_fvi(fvi_now)
    narr = build_section_narratives(
        ctx.region,
        ctx.year,
        ctx.profile,
        d["mean_fvi"],
        d["mean_ndvi"],
        d["thermal_stress"],
        ctx.ml_label,
        ctx.ml_label_xgb,
        str(ctx.profile.get("forecast_behavior", "")),
        ctx.clusters.n_clusters,
    )

    region_stats = {
        "mean_fvi": d["mean_fvi"],
        "mean_ndvi": d["mean_ndvi"],
        "lst_latest": d["lst_latest"],
        "ml_label": ctx.ml_label,
        "ml_label_xgb": ctx.ml_label_xgb or "—",
    }

    _command_hero()
    _operational_status_strip(ctx)
    _threat_meter(d["thermal_stress"], d["degradation_zones_pct"])
    _degradation_alert_ribbon(rule, ctx.ml_label)

    components.html(
        kpi_strip_html_document(
            fvi_score=fvi_now * 100.0,
            thermal_stress=d["thermal_stress"],
            forecast_confidence=d["forecast_confidence"],
            eco_stability=d["eco_stability"],
            degradation_zones_pct=d["degradation_zones_pct"],
            active_regions=len(FOREST_REGIONS),
        ),
        height=168,
        scrolling=False,
    )

    if nav == "Forest Vitality Command Center":
        st.subheader("Executive intelligence overview")
        c1, c2, c3 = st.columns((1.05, 1.0, 1.05))
        with c1:
            st.plotly_chart(
                plotly_charts.fig_fvi_gauge(fvi_now, reference=d["mean_fvi"], title="Forest Vitality Score"),
                use_container_width=True,
            )
        with c2:
            st.plotly_chart(
                plotly_charts.fig_degradation_donut(ctx.aug["health_class"].tolist(), title="Degradation class distribution"),
                use_container_width=True,
            )
        with c3:
            st.plotly_chart(plotly_charts.fig_ecosystem_radar(ctx.latest, title="Ecosystem indicator radar"), use_container_width=True)
        st.markdown("#### Mission intelligence summary")
        st.markdown(narr["executive"])
        st.markdown("#### AO metadata")
        meta = get_region_meta(ctx.region)
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("AO designation", ctx.region)
        with m2:
            st.metric("Theater code", meta.get("code", "—"))
        with m3:
            eco = str(ctx.profile.get("ecosystem_type", "—"))
            disp = eco if len(eco) <= 32 else eco[:29] + "…"
            st.metric("Ecosystem class", disp)
        with m4:
            fb = str(ctx.profile.get("forecast_behavior", "—"))
            disp_f = fb if len(fb) <= 28 else fb[:25] + "…"
            st.metric("Forecast doctrine", disp_f)
        st.markdown("#### Forecast confidence & live signals")
        fc1, fc2 = st.columns(2)
        with fc1:
            st.metric("Forecast confidence index", f"{d['forecast_confidence']:.1f}%")
            st.caption("Derived from AO-adjusted outlook dispersion × theater volatility priors.")
        with fc2:
            st.metric("Ecological stability index", f"{d['eco_stability']:.1f}%")
            st.caption("Inverse NDVI volatility scaled by regional variance profile.")
        with st.expander("Ecosystem doctrine & analyst guidance", expanded=False):
            st.markdown(narr["system"])
            st.markdown(
                f"- **Degradation motif:** `{ctx.profile.get('degradation_pattern', '')}`\n"
                f"- **Narrative profile:** `{ctx.profile.get('narrative_profile', '')}`\n"
                f"- **Thermal severity (profile):** `{ctx.profile.get('thermal_severity', '')}` · **Moisture sensitivity:** `{ctx.profile.get('moisture_sensitivity', '')}`\n"
            )

    elif nav == "FVI & Environmental Drivers":
        st.subheader("Chapter 6 · FVI composition & environmental drivers")
        t1, t2, t3, t4 = st.tabs(["NDVI / LST", "NDVI vs FVI", "FVI thresholds", "Annual FVI signal"])
        with t1:
            st.plotly_chart(plotly_charts.fig_ndvi_lst_comparison(ctx.monthly), use_container_width=True)
        with t2:
            st.plotly_chart(plotly_charts.fig_ndvi_vs_fvi(ctx.monthly), use_container_width=True)
        with t3:
            st.plotly_chart(plotly_charts.fig_fvi_threshold_timeline(ctx.monthly), use_container_width=True)
        with t4:
            st.plotly_chart(plotly_charts.fig_fvi_monthly_observed(ctx.monthly), use_container_width=True)
        st.plotly_chart(plotly_charts.fig_forecast_fan_chart(ctx.monthly, future_ci), use_container_width=True)
        st.markdown(narr["vitality"])

    elif nav == "Classification Performance":
        st.subheader("Chapter 6 · Classification performance (RF + XGBoost)")
        rf_e, xb_e = ctx.rf_eval, ctx.xgb_eval
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("RF accuracy", f"{rf_e.accuracy * 100:.1f}%")
        with m2:
            st.metric("RF macro F1", f"{rf_e.f1_macro:.3f}")
        with m3:
            st.metric("RF macro AUC (OvR)", "—" if rf_e.roc_auc_ovr is None else f"{rf_e.roc_auc_ovr:.3f}")
        with m4:
            if xb_e:
                st.metric("XGB accuracy", f"{xb_e.accuracy * 100:.1f}%")
            else:
                st.metric("XGBoost", "not installed")
        st.plotly_chart(
            plotly_charts.fig_rf_xgb_metric_comparison(
                rf_e.accuracy, rf_e.f1_macro, xb_e.accuracy if xb_e else None, xb_e.f1_macro if xb_e else None
            ),
            use_container_width=True,
        )
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                plotly_charts.fig_confusion_matrix(rf_e.confusion_matrix, list(rf_e.classes), title="RF — confusion matrix"),
                use_container_width=True,
            )
            st.plotly_chart(
                plotly_charts.fig_roc_multiclass_ovr(rf_e.y_test, rf_e.y_proba, list(rf_e.classes), title="RF — ROC (OvR)"),
                use_container_width=True,
            )
        with c2:
            if xb_e:
                st.plotly_chart(
                    plotly_charts.fig_confusion_matrix(xb_e.confusion_matrix, list(xb_e.classes), title="XGBoost — confusion matrix"),
                    use_container_width=True,
                )
                st.plotly_chart(
                    plotly_charts.fig_roc_multiclass_ovr(xb_e.y_test, xb_e.y_proba, list(xb_e.classes), title="XGBoost — ROC (OvR)"),
                    use_container_width=True,
                )
            else:
                st.info("Install **xgboost** (`pip install xgboost`) to enable gradient boosting parity metrics.")
        st.markdown("#### Posterior probabilities (latest EO window)")
        pr_df = pd.DataFrame({"class": ctx.classes, "RF posterior": ctx.probs})
        if ctx.probs_xgb is not None and ctx.xgb_model is not None:
            le = ctx.label_encoder
            xgb_order: dict[str, float] = {}
            for code, p in zip(ctx.xgb_model.classes_, ctx.probs_xgb):
                lab = str(le.inverse_transform(np.array([int(code)], dtype=int))[0])
                xgb_order[lab] = float(p)
            pr_df["XGB posterior"] = [xgb_order.get(str(c), 0.0) for c in ctx.classes]
        st.dataframe(pr_df, use_container_width=True, hide_index=True)
        st.plotly_chart(plotly_charts.fig_rf_feature_importance(ctx.rf_model, title="Random Forest — feature importance"), use_container_width=True)
        st.markdown(narr["ml"])

    elif nav == "Ecological Clustering":
        st.subheader("Chapter 6 · Clustering analysis & ecological zone discovery")
        cr = ctx.clusters
        st.plotly_chart(
            plotly_charts.fig_ecological_clusters(cr.xy, cr.labels, title="Clustering map (PCA-2 embedding)"),
            use_container_width=True,
        )
        st.caption("Ecological archetypes (AO-specific naming)")
        names = _cluster_archetype_names(ctx.profile, cr.n_clusters)
        for k in range(cr.n_clusters):
            mask = cr.labels == k
            st.markdown(f"- **Cluster {k}** — {names[k]} · *n* = **{int(mask.sum())}** records")
        c1, c2 = st.columns(2)
        with c1:
            st.metric("PC1 explained variance", f"{cr.explained_variance_ratio[0]*100:.1f}%")
        with c2:
            st.metric("PC2 explained variance", f"{cr.explained_variance_ratio[1]*100:.1f}%")
        st.markdown(narr["cluster"])

    elif nav == "Temporal Forecasting":
        st.subheader("Chapter 6 · Temporal prediction & ecological risk projection")
        st.plotly_chart(plotly_charts.fig_forecast_fan_chart(ctx.monthly, future_ci), use_container_width=True)
        st.plotly_chart(
            plotly_charts.fig_forecast_baseline_comparison(ctx.monthly, ctx.future_baseline, ctx.future),
            use_container_width=True,
        )
        st.plotly_chart(plotly_charts.fig_forecast_ordinal_trajectory(future_ci), use_container_width=True)
        st.markdown(narr["forecast"])

    elif nav == "Spatial Intelligence":
        st.subheader("Chapter 6 · FVI spatial distribution & risk overlays")
        lat_c, lon_c, vit, _meta = build_smoothed_vitality_matrix(ctx.region, d["mean_fvi"])
        st.plotly_chart(
            plotly_charts.fig_vitality_surface_heatmap(
                lat_c, lon_c, vit, colorscale=list(ctx.profile.get("map_palette") or []), title="Figure 6.3 — FVI spatial distribution (interpolated)"
            ),
            use_container_width=True,
        )
        fmap = build_ecological_intelligence_map(ctx.region, ctx.year, region_stats)
        components.html(map_to_html(fmap), height=560, scrolling=False)
        st.markdown(narr["spatial"])

    else:
        st.subheader("System insights · transparency ledger")
        st.latex(
            r"\mathrm{FVI}="
            r"0.4\,\mathrm{NDVI}"
            r"+0.3\,(1-\mathrm{LST_{norm}})"
            r"+0.2\,\mathrm{Entropy}"
            r"+0.1\,\mathrm{Phenology}"
        )
        st.markdown("#### FVI sample table (monthly integration window)")
        show = ctx.monthly[
            ["month", "ndvi", "lst_c", "lst_normalized", "spectral_entropy", "phenology_score", "fvi"]
        ].copy()
        if "lst_anomaly" in ctx.raw.columns:
            show["lst_anomaly"] = ctx.raw["lst_anomaly"].values
        show["ecological_class"] = [fvi_model.classify_fvi(float(v)) for v in show["fvi"].values]
        st.dataframe(show, use_container_width=True, hide_index=True)
        st.markdown("#### Degradation summary")
        dist = ctx.aug["health_class"].value_counts().to_frame("training_records")
        st.dataframe(dist, use_container_width=True)


def main() -> None:
    run_dashboard()


if __name__ == "__main__":
    main()
