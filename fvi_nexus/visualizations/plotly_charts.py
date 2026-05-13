"""
Reusable Plotly figures: gauges, donuts, dual-axis series, radar, clustering, forecasts.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from fvi_nexus.ml import fvi_model


def fig_fvi_gauge(fvi: float, reference: float | None = None, title: str = "Forest Vitality Score") -> go.Figure:
    """Semi-circular gauge for composite FVI (0–1 → 0–100 display)."""
    val = float(np.clip(fvi, 0, 1)) * 100.0
    ref = float(reference) * 100.0 if reference is not None else 60.0
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=val,
            number={"suffix": " / 100", "font": {"size": 36, "color": "#e2e8f0"}},
            delta={"reference": ref, "position": "bottom"},
            title={"text": title, "font": {"size": 16, "color": "#86efac"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#64748b"},
                "bar": {"color": "#34d399"},
                "bgcolor": "#0f172a",
                "borderwidth": 1,
                "bordercolor": "#334155",
                "steps": [
                    {"range": [0, 42], "color": "rgba(185,28,28,0.35)"},
                    {"range": [42, 58], "color": "rgba(249,115,22,0.28)"},
                    {"range": [58, 72], "color": "rgba(234,179,8,0.22)"},
                    {"range": [72, 100], "color": "rgba(22,163,74,0.25)"},
                ],
                "threshold": {
                    "line": {"color": "#f8fafc", "width": 2},
                    "thickness": 0.8,
                    "value": val,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        height=320,
        margin=dict(l=24, r=24, t=48, b=24),
    )
    return fig


def fig_degradation_donut(labels: Sequence[str], title: str = "Degradation class distribution") -> go.Figure:
    """Donut chart for categorical counts (e.g., training panel health labels)."""
    series = pd.Series(list(labels)).value_counts()
    colors_map = {
        "Healthy": "#15803d",
        "Mildly Degraded": "#84cc16",
        "Moderately Degraded": "#f97316",
        "Severely Degraded": "#b91c1c",
    }
    cols = [colors_map.get(str(i), "#64748b") for i in series.index]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=series.index.astype(str),
                values=series.values,
                hole=0.58,
                marker=dict(colors=cols, line=dict(color="#0f172a", width=1.5)),
                textinfo="percent+label",
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=15, color="#e2e8f0")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        showlegend=False,
        height=360,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def fig_rf_feature_importance(model, title: str = "Random Forest — feature importance") -> go.Figure:
    names = ["NDVI", "LST (°C)", "Spectral entropy", "Phenology score"]
    imp = np.asarray(model.feature_importances_, dtype=float)
    order = np.argsort(imp)
    fig = go.Figure(
        go.Bar(
            x=imp[order],
            y=[names[i] for i in order],
            orientation="h",
            marker=dict(color=imp[order], colorscale="Viridis", showscale=False, line=dict(color="#0f172a", width=0.5)),
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#e2e8f0")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        xaxis=dict(gridcolor="rgba(148,163,184,0.2)", title="Importance"),
        yaxis=dict(showgrid=False),
        height=320,
        margin=dict(l=10, r=10, t=50, b=40),
    )
    return fig


def fig_forecast_fan_chart(
    monthly: pd.DataFrame,
    future: pd.DataFrame,
    title: str = "FVI outlook with confidence envelope",
    show_degradation_thresholds: bool = True,
) -> go.Figure:
    """Historical FVI plus forecast with upper/lower bands (requires fvi_upper / fvi_lower on future)."""
    hist_x = monthly["month"].astype(int)
    hist_y = monthly["fvi"].astype(float)
    fx = 12 + future["month_ahead"].astype(int)
    mid = future["fvi_forecast"].astype(float)
    upper = future.get("fvi_upper", mid)
    lower = future.get("fvi_lower", mid)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_x,
            y=hist_y,
            mode="lines+markers",
            name="Observed FVI",
            line=dict(color="#38bdf8", width=2.6),
            marker=dict(size=7),
        )
    )
    # Confidence band: draw upper boundary first, then lower with fill to previous trace.
    fig.add_trace(
        go.Scatter(
            x=fx,
            y=upper.astype(float),
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fx,
            y=lower.astype(float),
            mode="lines",
            line=dict(width=0),
            fillcolor="rgba(250,204,21,0.22)",
            fill="tonexty",
            name="90% confidence envelope",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fx,
            y=mid,
            mode="lines+markers",
            name="Outlook (6 horizons)",
            line=dict(color="#fbbf24", width=2.4),
            marker=dict(size=8, symbol="diamond"),
        )
    )
    fig.add_vline(x=12.5, line_width=1, line_dash="dash", line_color="#64748b")
    if show_degradation_thresholds:
        xs = np.array([1, 18], dtype=float)
        fig.add_trace(
            go.Scatter(x=xs, y=np.full_like(xs, 0.72), mode="lines", name="Healthy threshold", line=dict(color="#22c55e", dash="dot", width=1.2)))
        fig.add_trace(
            go.Scatter(x=xs, y=np.full_like(xs, 0.58), mode="lines", name="Mild / Moderate", line=dict(color="#eab308", dash="dot", width=1.2)))
        fig.add_trace(
            go.Scatter(x=xs, y=np.full_like(xs, 0.42), mode="lines", name="Moderate / Severe", line=dict(color="#f97316", dash="dot", width=1.2)))
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#e2e8f0")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        xaxis=dict(title="Month index (1–12 observed, 13–18 outlook)", gridcolor="rgba(148,163,184,0.15)"),
        yaxis=dict(title="FVI", gridcolor="rgba(148,163,184,0.15)", range=[0, 1]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=400,
        margin=dict(l=10, r=10, t=60, b=40),
    )
    return fig


def fig_ecological_clusters(xy: np.ndarray, labels: np.ndarray, title: str = "Ecological clusters (PCA-2)") -> go.Figure:
    fig = go.Figure()
    palette = ["#22c55e", "#38bdf8", "#f97316", "#a855f7", "#f43f5e", "#eab308"]
    for k in sorted(set(labels.tolist())):
        mask = labels == k
        fig.add_trace(
            go.Scatter(
                x=xy[mask, 0],
                y=xy[mask, 1],
                mode="markers",
                name=f"Cluster {k}",
                marker=dict(size=7, color=palette[k % len(palette)], opacity=0.75, line=dict(width=0.3, color="#0f172a")),
            )
        )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#e2e8f0")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        xaxis=dict(title="PCA-1", gridcolor="rgba(148,163,184,0.15)"),
        yaxis=dict(title="PCA-2", gridcolor="rgba(148,163,184,0.15)"),
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=60, b=40),
    )
    return fig


def fig_ndvi_lst_comparison(monthly: pd.DataFrame, title: str = "NDVI / LST comparison") -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=monthly["month"],
            y=monthly["ndvi"],
            name="NDVI",
            mode="lines+markers",
            line=dict(color="#4ade80", width=2.4),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=monthly["month"],
            y=monthly["lst_c"],
            name="LST (°C)",
            mode="lines+markers",
            line=dict(color="#fb7185", width=2.2),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#e2e8f0")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        height=380,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=60, b=40),
    )
    fig.update_yaxes(title_text="NDVI", secondary_y=False, gridcolor="rgba(148,163,184,0.15)")
    fig.update_yaxes(title_text="LST (°C)", secondary_y=True, gridcolor="rgba(148,163,184,0.15)")
    fig.update_xaxes(title_text="Month", gridcolor="rgba(148,163,184,0.15)")
    return fig


def fig_ecosystem_radar(latest: pd.Series, title: str = "Ecosystem indicator radar (latest EO window)") -> go.Figure:
    """Radar for NDVI, thermal resilience, entropy, phenology, FVI — scaled 0–100 for display."""
    ndvi = float(np.clip(latest["ndvi"], 0, 1)) * 100
    therm = float(np.clip(1.0 - float(latest["lst_normalized"]), 0, 1)) * 100
    ent = float(np.clip(latest["spectral_entropy"], 0, 1)) * 100
    pheno = float(np.clip(latest["phenology_score"], 0, 1)) * 100
    fvi = float(np.clip(latest["fvi"], 0, 1)) * 100
    cats = ["NDVI", "Thermal resilience", "Spectral entropy", "Phenology coherence", "Composite FVI"]
    vals = [ndvi, therm, ent, pheno, fvi]
    vals_closed = vals + [vals[0]]
    cats_closed = cats + [cats[0]]
    fig = go.Figure(
        go.Scatterpolar(
            r=vals_closed,
            theta=cats_closed,
            fill="toself",
            fillcolor="rgba(52,211,153,0.35)",
            line=dict(color="#34d399", width=2),
            name="Latest window",
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(15,23,42,0.35)",
            radialaxis=dict(range=[0, 100], gridcolor="rgba(148,163,184,0.25)", linecolor="rgba(148,163,184,0.35)"),
            angularaxis=dict(linecolor="rgba(148,163,184,0.35)", gridcolor="rgba(148,163,184,0.2)"),
        ),
        title=dict(text=title, font=dict(size=15, color="#e2e8f0")),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        showlegend=False,
        height=420,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig


def fig_ndvi_trend_motion(monthly: pd.DataFrame, title: str = "NDVI temporal dynamics") -> go.Figure:
    """Animated-style line (Plotly frames optional — rich hover + markers for clarity)."""
    fig = go.Figure(
        go.Scatter(
            x=monthly["month"],
            y=monthly["ndvi"],
            mode="lines+markers",
            line=dict(color="#86efac", width=3, shape="spline"),
            marker=dict(size=9, color="#bbf7d0", line=dict(color="#14532d", width=1)),
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#e2e8f0")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        xaxis=dict(title="Month", gridcolor="rgba(148,163,184,0.15)"),
        yaxis=dict(title="NDVI", gridcolor="rgba(148,163,184,0.15)"),
        height=360,
        margin=dict(l=10, r=10, t=50, b=40),
    )
    return fig


def fig_fvi_monthly_observed(monthly: pd.DataFrame, title: str = "Monthly FVI — observed window") -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=monthly["month"],
            y=monthly["fvi"].astype(float),
            mode="lines+markers",
            line=dict(color="#67e8f9", width=3, shape="spline"),
            marker=dict(size=9, color="#a5f3fc", line=dict(color="#0e7490", width=1)),
            name="FVI",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#e2e8f0")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        xaxis=dict(title="Month", gridcolor="rgba(148,163,184,0.15)"),
        yaxis=dict(title="FVI", gridcolor="rgba(148,163,184,0.15)", range=[0, 1]),
        height=360,
        margin=dict(l=10, r=10, t=50, b=40),
        showlegend=False,
    )
    return fig


def fig_forecast_ordinal_trajectory(future: pd.DataFrame, title: str = "Outlook — degradation trajectory") -> go.Figure:
    labels = [fvi_model.classify_fvi(float(v)) for v in future["fvi_forecast"].values]
    y_ord = np.array([fvi_model.class_to_score(lbl) for lbl in labels], dtype=float)
    fig = go.Figure(
        go.Scatter(
            x=future["step_label"].astype(str),
            y=y_ord,
            mode="lines+markers",
            line=dict(color="#fb7185", width=2.5, shape="spline"),
            marker=dict(size=10, symbol="diamond", color="#fda4af"),
        )
    )
    fig.update_yaxes(
        tickmode="array",
        tickvals=[0, 1, 2, 3],
        ticktext=fvi_model.CLASS_ORDER,
        gridcolor="rgba(148,163,184,0.15)",
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#e2e8f0")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        xaxis=dict(title="Horizon", gridcolor="rgba(148,163,184,0.15)"),
        yaxis=dict(title="Ecological class (ordinal)"),
        height=340,
        margin=dict(l=10, r=10, t=50, b=40),
    )
    return fig


def fig_confusion_matrix(cm: np.ndarray, class_names: list[str], title: str = "Confusion matrix (hold-out)") -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=class_names,
            y=class_names,
            colorscale="Viridis",
            colorbar=dict(title="Count"),
            hovertemplate="True %{y}<br>Pred %{x}<br>Count %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#e2e8f0")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        xaxis=dict(title="Predicted"),
        yaxis=dict(title="Observed", autorange="reversed"),
        height=420,
        margin=dict(l=60, r=20, t=60, b=120),
    )
    return fig


def fig_roc_multiclass_ovr(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    class_names: list[str],
    title: str = "ROC curves (one-vs-rest, macro view)",
) -> go.Figure:
    from sklearn.metrics import auc, roc_curve
    from sklearn.preprocessing import label_binarize

    classes = np.asarray(class_names)
    y_bin = label_binarize(y_true, classes=list(classes))
    fig = go.Figure()
    tprs: list[float] = []
    for i, cname in enumerate(classes):
        if y_bin.shape[1] <= i:
            continue
        if len(np.unique(y_bin[:, i])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        tprs.append(roc_auc)
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{cname} (AUC={roc_auc:.2f})",
                line=dict(width=2),
            )
        )
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(color="#64748b", dash="dash", width=1)))
    mean_auc = float(np.mean(tprs)) if tprs else 0.0
    fig.update_layout(
        title=dict(text=f"{title}<br><sup>Macro-mean AUC ≈ {mean_auc:.3f}</sup>", font=dict(size=15, color="#e2e8f0")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        xaxis=dict(title="False positive rate", gridcolor="rgba(148,163,184,0.15)", range=[0, 1]),
        yaxis=dict(title="True positive rate", gridcolor="rgba(148,163,184,0.15)", range=[0, 1]),
        height=420,
        legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02),
        margin=dict(l=50, r=160, t=70, b=50),
    )
    return fig


def fig_rf_xgb_metric_comparison(
    rf_acc: float,
    rf_f1: float,
    xgb_acc: float | None,
    xgb_f1: float | None,
    title: str = "Classifier performance — RF vs XGBoost",
) -> go.Figure:
    if xgb_acc is None:
        models = ["Random Forest"]
        acc = [rf_acc]
        f1 = [rf_f1]
    else:
        models = ["Random Forest", "XGBoost"]
        acc = [rf_acc, xgb_acc]
        f1 = [rf_f1, xgb_f1 or 0.0]
    fig = go.Figure(
        data=[
            go.Bar(name="Accuracy", x=models, y=acc, marker_color="#34d399"),
            go.Bar(name="Macro F1", x=models, y=f1, marker_color="#38bdf8"),
        ]
    )
    fig.update_layout(
        barmode="group",
        title=dict(text=title, font=dict(size=15, color="#e2e8f0")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        yaxis=dict(title="Score", range=[0, 1.05], gridcolor="rgba(148,163,184,0.15)"),
        height=360,
        margin=dict(l=50, r=20, t=60, b=50),
    )
    return fig


def fig_ndvi_vs_fvi(monthly: pd.DataFrame, title: str = "NDVI vs FVI — joint distribution") -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=monthly["ndvi"].astype(float),
            y=monthly["fvi"].astype(float),
            mode="markers+lines",
            marker=dict(size=12, color=monthly["month"], colorscale="Turbo", showscale=True, colorbar=dict(title="Month")),
            line=dict(color="rgba(148,163,184,0.35)", width=1),
            text=monthly["month"].astype(int),
            hovertemplate="Month %{text}<br>NDVI %{x:.3f}<br>FVI %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#e2e8f0")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        xaxis=dict(title="NDVI", gridcolor="rgba(148,163,184,0.15)"),
        yaxis=dict(title="FVI", gridcolor="rgba(148,163,184,0.15)", range=[0, 1]),
        height=400,
        margin=dict(l=50, r=30, t=60, b=50),
    )
    return fig


def fig_fvi_threshold_timeline(monthly: pd.DataFrame, title: str = "FVI with ecological degradation thresholds") -> go.Figure:
    m = monthly["month"].astype(int)
    fvi = monthly["fvi"].astype(float)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=m, y=fvi, mode="lines+markers", name="FVI", line=dict(color="#67e8f9", width=3), marker=dict(size=8)))
    for yv, lab, col in [(0.72, "Healthy floor", "#22c55e"), (0.58, "Mild / Moderate", "#eab308"), (0.42, "Moderate / Severe", "#f97316")]:
        fig.add_trace(
            go.Scatter(x=m, y=np.full(len(m), yv, dtype=float), mode="lines", name=lab, line=dict(color=col, dash="dash", width=1.5))
        )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#e2e8f0")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        xaxis=dict(title="Month", gridcolor="rgba(148,163,184,0.15)"),
        yaxis=dict(title="FVI", range=[0, 1], gridcolor="rgba(148,163,184,0.15)"),
        height=380,
        legend=dict(orientation="h", y=1.08),
        margin=dict(l=50, r=20, t=70, b=50),
    )
    return fig


def fig_vitality_surface_heatmap(
    lat_c: np.ndarray,
    lon_c: np.ndarray,
    vit: np.ndarray,
    colorscale: list[str] | None = None,
    title: str = "FVI spatial distribution (interpolated field)",
) -> go.Figure:
    cs = colorscale or ["#b91c1c", "#f97316", "#d9f99d", "#4ade80", "#15803d"]
    n = max(len(cs) - 1, 1)
    scale = [[j / n, cs[j]] for j in range(len(cs))]
    fig = go.Figure(
        data=go.Heatmap(
            z=vit,
            x=lon_c,
            y=lat_c,
            colorscale=scale,
            colorbar=dict(title="Vitality"),
            hovertemplate="Lon %{x:.2f}<br>Lat %{y:.2f}<br>Vitality %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#e2e8f0")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        xaxis=dict(title="Longitude"),
        yaxis=dict(title="Latitude", autorange="reversed"),
        height=440,
        margin=dict(l=60, r=30, t=60, b=50),
    )
    return fig


def fig_forecast_baseline_comparison(
    monthly: pd.DataFrame,
    future_baseline: pd.DataFrame,
    future_adjusted: pd.DataFrame,
    title: str = "Temporal prediction — baseline vs AO-adjusted outlook",
) -> go.Figure:
    m = monthly["month"].astype(int)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=m, y=monthly["fvi"].astype(float), mode="lines+markers", name="Observed FVI", line=dict(color="#38bdf8", width=2.5))
    )
    fx = 12 + future_baseline["month_ahead"].astype(int)
    fig.add_trace(
        go.Scatter(
            x=fx,
            y=future_baseline["fvi_forecast"].astype(float),
            mode="lines+markers",
            name="Analytical baseline",
            line=dict(color="#94a3b8", width=2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fx,
            y=future_adjusted["fvi_forecast"].astype(float),
            mode="lines+markers",
            name="AO-adjusted projection",
            line=dict(color="#fbbf24", width=2.8),
        )
    )
    fig.add_vline(x=12.5, line_dash="dash", line_color="#64748b")
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#e2e8f0")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        xaxis=dict(title="Month index"),
        yaxis=dict(title="FVI", range=[0, 1]),
        height=400,
        legend=dict(orientation="h", y=1.06),
        margin=dict(l=50, r=20, t=70, b=50),
    )
    return fig
